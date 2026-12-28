"""Base classes for adapters. Standard library only."""

from __future__ import annotations

from pathlib import Path


class Adapter:
    name: str

    def load(self, request: dict) -> None:
        """Download if needed and load the model described by the request."""
        raise NotImplementedError


class AsrAdapter(Adapter):
    def transcribe(self, clip: dict, language: str | None) -> dict:
        """Return {"text", "language", "words": [{text, start, end, confidence, tokens}]}."""
        raise NotImplementedError


class TtsAdapter(Adapter):
    def synthesize(self, reference: dict, text: str, language: str | None, out: Path) -> float:
        """Write a WAV that says `text` in the reference voice and return its length in seconds."""
        raise NotImplementedError


class AlignAdapter(Adapter):
    def align(self, clip: dict, words: list[str], language: str | None) -> list[dict | None]:
        """Return {"start", "end"} or None for each word."""
        raise NotImplementedError


class SimilarityAdapter(Adapter):
    def score(self, a: str, b: str) -> float:
        raise NotImplementedError
