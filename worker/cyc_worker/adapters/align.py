"""Forced alignment of a known transcript with Cohere Transcribe 2.0 Nano.

Returns times only. The aligner's scores are never exposed as confidence.
"""

from __future__ import annotations

import torch

from ..base import AlignAdapter
from ..torch_common import read_audio
from ..words import match_times
from .cohere_v2 import LANGUAGES, load_cohere


class CohereAligner(AlignAdapter):
    name = "align"

    def load(self, request: dict) -> None:
        self.processor, self.model, self.device = load_cohere(request)

    @torch.inference_mode()
    def align(self, clip: dict, words: list[str], language: str | None) -> list[dict | None]:
        if not words:
            return []
        if language not in LANGUAGES:
            language = None
        audio = read_audio(clip["wav_16k"])
        inputs = self.processor.apply_transcription_request(audio, language=language or "en")
        chunks = inputs["audio_chunk_index"]
        inputs = inputs.to(self.device, dtype=self.model.dtype)
        mask = inputs["attention_mask"]
        encoded = self.model.model.encoder(
            inputs["input_features"], attention_mask=mask, output_hidden_states=True
        )
        logits = self.model.get_alignment_logits(encoded, inputs["input_features"], mask)
        timed = self.processor.align_word_timestamps(
            " ".join(words), logits, mask, language=language, audio_chunk_index=chunks
        )
        if isinstance(timed, list):
            timed = timed[0]
        return match_times(words, timed["chunks"])
