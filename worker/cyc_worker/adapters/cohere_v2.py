"""Cohere Transcribe 2.0 (CohereAsrV2ForConditionalGeneration).

Confidence: derived from token logprobs. Word times: native, from the model's alignment heads.
The model does not report which language it detected.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

from ..base import AsrAdapter
from ..download import fetch
from ..protocol import WorkerError, stage
from ..torch_common import read_audio, setup, token_logprobs
from ..words import decode_words, match_times

LANGUAGES = {"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"}


def load_cohere(request: dict):
    path = fetch(request["model"])
    device, dtype = setup(request, path)
    stage("loading", 0.0, "Loading model")
    processor = AutoProcessor.from_pretrained(path, trust_remote_code=False)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(
        path, dtype=dtype, trust_remote_code=False, use_safetensors=True
    ).to(device)
    model.eval()
    if model.config.model_type != "cohere_asr_v2":
        raise WorkerError("unsupported", "This adapter needs a Cohere Transcribe 2 model.")
    return processor, model, device


class CohereV2Adapter(AsrAdapter):
    name = "cohere_v2"

    def load(self, request: dict) -> None:
        self.processor, self.model, self.device = load_cohere(request)

    @torch.inference_mode()
    def transcribe(self, clip: dict, language: str | None) -> dict:
        if language and language not in LANGUAGES:
            raise WorkerError("unsupported", f"This model does not support language {language!r}.")
        audio = read_audio(clip["wav_16k"])
        inputs = self.processor.apply_transcription_request(audio, language=language)
        chunks = inputs["audio_chunk_index"]
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        inputs.pop("audio_chunk_index")
        prompt = inputs["decoder_input_ids"].shape[1]
        out = self.model.generate(
            **inputs,
            do_sample=False,
            num_beams=1,
            max_new_tokens=448,
            output_scores=True,
            return_alignment_logits=True,  # also makes generate return a dict
        )
        texts, words = [], []
        for row in range(out.sequences.shape[0]):
            ids = out.sequences[row, prompt:].tolist()
            scores = tuple(step[row : row + 1] for step in out.scores)
            text, found = decode_words(ids, token_logprobs(scores, ids), self.processor.tokenizer)
            texts.append(text)
            words += found
        timed = self.processor.align_word_timestamps(
            texts,
            out.alignment_logits,
            inputs["attention_mask"],
            language=language,
            audio_chunk_index=chunks,
        )[0]
        spans = match_times([w["text"] for w in words], timed["chunks"])
        for word, time in zip(words, spans, strict=True):
            if time:
                word.update(time)
        return {"text": " ".join(t for t in texts if t), "language": None, "words": words}
