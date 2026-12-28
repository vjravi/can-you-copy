"""Qwen3-ASR in its native Transformers form (the "-hf" checkpoints).

Confidence: derived from token logprobs. No native word times. Reports the detected language.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForMultimodalLM, AutoProcessor

from ..base import AsrAdapter
from ..download import fetch
from ..protocol import WorkerError, stage
from ..torch_common import read_audio, setup, token_logprobs
from ..words import decode_words

LANGUAGES = {
    "ar": "Arabic", "zh": "Chinese", "yue": "Cantonese", "cs": "Czech", "da": "Danish",
    "nl": "Dutch", "en": "English", "fil": "Filipino", "fi": "Finnish", "fr": "French",
    "de": "German", "el": "Greek", "hi": "Hindi", "hu": "Hungarian", "id": "Indonesian",
    "it": "Italian", "ja": "Japanese", "ko": "Korean", "mk": "Macedonian", "ms": "Malay",
    "fa": "Persian", "pl": "Polish", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "es": "Spanish", "sv": "Swedish", "th": "Thai", "tr": "Turkish", "vi": "Vietnamese",
}  # fmt: skip
TAG = "<asr_text>"


class Qwen3AsrAdapter(AsrAdapter):
    name = "qwen3_asr"

    def load(self, request: dict) -> None:
        path = fetch(request["model"])
        self.device, dtype = setup(request, path)
        stage("loading", 0.0, "Loading model")
        self.processor = AutoProcessor.from_pretrained(path, trust_remote_code=False)
        self.model = AutoModelForMultimodalLM.from_pretrained(
            path, dtype=dtype, trust_remote_code=False, use_safetensors=True
        ).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def transcribe(self, clip: dict, language: str | None) -> dict:
        if language and language not in LANGUAGES:
            raise WorkerError("unsupported", f"This model does not support language {language!r}.")
        audio = read_audio(clip["wav_16k"])
        inputs = self.processor.apply_transcription_request(audio, language=language)
        inputs = inputs.to(self.device, self.model.dtype)
        prompt = inputs["input_ids"].shape[1]
        out = self.model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=448,
            output_scores=True,
            return_dict_in_generate=True,
        )
        ids = out.sequences[0, prompt:].tolist()
        logprobs = token_logprobs(out.scores, ids)
        tokenizer = self.processor.tokenizer
        detected = None
        tag = tokenizer.convert_tokens_to_ids(TAG)
        if language is None and tag in ids:  # "language German<asr_text>..."
            cut = ids.index(tag)
            head = tokenizer.decode(ids[:cut]).strip().removeprefix("language ").strip()
            detected = next((c for c, n in LANGUAGES.items() if n == head), None)
            ids, logprobs = ids[cut + 1 :], logprobs[cut + 1 :]
        keep = [i for i, t in enumerate(ids) if t != tag]
        text, words = decode_words([ids[i] for i in keep], [logprobs[i] for i in keep], tokenizer)
        return {"text": text, "language": detected, "words": words}
