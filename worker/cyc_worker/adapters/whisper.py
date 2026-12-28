"""Any WhisperForConditionalGeneration checkpoint.

Confidence: derived from token logprobs. Word times: native (cross-attention DTW) when the
checkpoint ships alignment heads, otherwise none.
"""

from __future__ import annotations

import torch
from transformers import AutoProcessor, WhisperForConditionalGeneration

from ..base import AsrAdapter
from ..download import fetch
from ..protocol import WorkerError, stage
from ..torch_common import read_audio, setup, token_logprobs
from ..words import decode_words

RATE = 16000
WINDOW = 30 * RATE


def windows(audio):
    """Cut audio longer than 30 s at the quietest point in the last 5 s of each window."""
    start = 0
    while len(audio) - start > WINDOW:
        tail = audio[start + WINDOW - 5 * RATE : start + WINDOW]
        step = RATE // 10
        energy = [float((tail[i : i + step] ** 2).sum()) for i in range(0, len(tail), step)]
        cut = start + WINDOW - 5 * RATE + energy.index(min(energy)) * step + step // 2
        yield start / RATE, audio[start:cut]
        start = cut
    yield start / RATE, audio[start:]


class WhisperAdapter(AsrAdapter):
    name = "whisper"

    def load(self, request: dict) -> None:
        path = fetch(request["model"])
        self.device, self.dtype = setup(request, path)
        stage("loading", 0.0, "Loading model")
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=False)
        self.model = WhisperForConditionalGeneration.from_pretrained(
            path,
            dtype=self.dtype,
            attn_implementation="sdpa",
            trust_remote_code=False,
            use_safetensors=True,
        ).to(self.device)
        self.model.eval()
        config = self.model.generation_config
        tokens = getattr(config, "lang_to_id", None) or {}  # "<|de|>" -> id
        self.languages = {t[2:-2]: i for t, i in tokens.items()}
        self.multilingual = bool(getattr(config, "is_multilingual", False))
        self.has_times = bool(getattr(config, "alignment_heads", None))

    def transcribe(self, clip: dict, language: str | None) -> dict:
        if language and self.multilingual and language not in self.languages:
            raise WorkerError("unsupported", f"This model does not support language {language!r}.")
        audio = read_audio(clip["wav_16k"])
        texts, words, detected = [], [], None
        for offset, part in windows(audio):
            text, found, lang = self._window(part, language, offset, len(part) / RATE)
            texts.append(text)
            words += found
            detected = detected or lang
        return {"text": " ".join(t for t in texts if t), "language": detected, "words": words}

    @torch.inference_mode()
    def _window(self, audio, language, offset, duration):
        inputs = self.processor(
            audio, sampling_rate=RATE, return_tensors="pt", return_attention_mask=True
        ).to(self.device, self.dtype)
        kwargs: dict = {}
        detected = None
        if self.multilingual:
            if language is None:
                token = int(self.model.detect_language(inputs["input_features"])[0])
                detected = next((c for c, i in self.languages.items() if i == token), None)
            kwargs = {"language": language or detected, "task": "transcribe"}
        if self.has_times:
            kwargs["return_token_timestamps"] = True
            kwargs["num_frames"] = int(duration * 100)
        out = self.model.generate(
            **inputs,
            **kwargs,
            do_sample=False,
            num_beams=1,
            return_timestamps=False,
            output_scores=True,
            return_dict_in_generate=True,
        )
        sequence = out["sequences"][0].tolist()
        scores = out["scores"]
        ids = sequence[-len(scores) :]
        logprobs = token_logprobs(scores, ids)
        times = None
        if self.has_times:
            starts = out["token_timestamps"][0].tolist()[-len(ids) :]
            special = set(self.processor.tokenizer.all_special_ids)
            ends = [duration] * len(ids)
            following = duration
            for i in range(len(ids) - 1, -1, -1):
                ends[i] = following
                if ids[i] not in special:
                    following = starts[i]
            times = [
                (offset + min(s, duration), offset + min(max(s, e), duration))
                for s, e in zip(starts, ends, strict=True)
            ]
        text, words = decode_words(ids, logprobs, self.processor.tokenizer, times)
        return text, words, detected
