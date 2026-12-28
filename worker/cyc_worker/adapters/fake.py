"""Deterministic stand-in for every task, for tests. Standard library only.

Model ids containing "noconf" or "qwen" give no confidence and no token logprobs.
Model ids containing "cohere" or "qwen" give no word times.
"""

from __future__ import annotations

import hashlib
import math
import random
import struct
import wave
from pathlib import Path

from ..base import AlignAdapter, AsrAdapter, SimilarityAdapter, TtsAdapter
from ..protocol import stage

UMLAUTS = str.maketrans({"ä": "a", "ö": "o", "ü": "u", "Ä": "A", "Ö": "O", "Ü": "U", "ß": "ss"})


def _rng(*parts: str) -> random.Random:
    return random.Random(hashlib.sha256("\0".join(parts).encode()).digest())


def _duration(path: str) -> float:
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / w.getframerate()
    except (OSError, EOFError, wave.Error):
        return 2.0


def _spread(words: list[str], duration: float) -> list[dict]:
    total = sum(len(w) + 1 for w in words) or 1
    times, at = [], 0.0
    for word in words:
        length = duration * (len(word) + 1) / total
        times.append({"start": round(at, 3), "end": round(at + length * 0.9, 3)})
        at += length
    return times


def _misspell(word: str) -> str:
    changed = word.translate(UMLAUTS)
    if changed != word:
        return changed
    return word + "e" if len(word) < 4 else word[:-2] + word[-1] + word[-2] + "n"


class _Fake:
    model_id = ""

    def load(self, request: dict) -> None:
        self.model_id = request["model"]["id"]
        stage("loading", 1.0, "Loading test model")


class FakeAsr(_Fake, AsrAdapter):
    name = "fake"

    def transcribe(self, clip: dict, language: str | None) -> dict:
        model = self.model_id.lower()
        rng = _rng(self.model_id, clip.get("transcript") or "")
        heard = [(w, False) for w in (clip.get("transcript") or "").split()]
        for _ in range(rng.randint(0, 2) if len(heard) > 1 else 0):
            i = rng.randrange(len(heard))
            kind = rng.choice(("sub", "sub", "del", "ins"))
            if kind == "sub":
                heard[i] = (_misspell(heard[i][0]), True)
            elif kind == "del" and len(heard) > 1:
                del heard[i]
            else:
                heard.insert(i, ("uh", True))
        texts = [w for w, _ in heard]
        times = _spread(texts, _duration(clip["wav_16k"]))
        words = []
        for (word, wrong), time in zip(heard, times, strict=True):
            confidence = tokens = None
            if "noconf" not in model and "qwen" not in model:
                mean = math.log(rng.uniform(0.25, 0.7) if wrong else rng.uniform(0.8, 0.999))
                cut = len(word) // 2 if len(word) > 5 else len(word)
                parts = [p for p in (" " + word[:cut], word[cut:]) if p]
                tokens = [{"text": p, "logprob": round(mean, 5)} for p in parts]
                confidence = round(math.exp(mean), 5)
            if "cohere" in model or "qwen" in model:
                time = {"start": None, "end": None}
            words.append({"text": word, **time, "confidence": confidence, "tokens": tokens})
        detected = None  # only a detecting run reports a language, like the real adapters
        if language is None:
            detected = "de" if set("äöüÄÖÜß") & set(clip.get("transcript") or "") else "en"
        return {"text": " ".join(texts), "language": detected, "words": words}


class FakeTts(_Fake, TtsAdapter):
    name = "fake"

    def synthesize(self, reference: dict, text: str, language: str | None, out: Path) -> float:
        rate = 16000
        rng = _rng(self.model_id)
        base = rng.uniform(110, 260)
        samples: list[int] = []
        for word in text.split()[:60] or ["a"]:
            pitch = base * (1 + (len(word) % 5) / 10)
            length = int(rate * min(0.08 + 0.03 * len(word), 0.5))
            for i in range(length):
                envelope = math.sin(math.pi * i / length)
                samples.append(int(9000 * envelope * math.sin(2 * math.pi * pitch * i / rate)))
            samples.extend([0] * int(rate * 0.06))
        with wave.open(str(out), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(rate)
            w.writeframes(struct.pack(f"<{len(samples)}h", *samples))
        return len(samples) / rate


class FakeAligner(_Fake, AlignAdapter):
    name = "fake"

    def align(self, clip: dict, words: list[str], language: str | None) -> list[dict | None]:
        times = _spread(words, _duration(clip["wav_16k"]))
        return [
            t if any(c.isalnum() for c in w) else None for w, t in zip(words, times, strict=True)
        ]


class FakeSimilarity(_Fake, SimilarityAdapter):
    name = "fake"

    def score(self, a: str, b: str) -> float:
        digest = hashlib.sha256(Path(a).read_bytes() + Path(b).read_bytes()).digest()
        return round(0.45 + digest[0] / 255 * 0.45, 4)
