"""Sentences to read aloud, and new ones for the cloned voices to say."""

import json
import secrets
from pathlib import Path

from cyc.scoring import normalize

PROMPTS = Path(__file__).parent / "data" / "prompts"


def load(language: str) -> dict:
    return json.loads((PROMPTS / f"{language}.json").read_text(encoding="utf-8"))


def clone_sentence(language: str, said: list[str], used: list[str]) -> str:
    """A random sentence the person has not recorded.

    `used` are the sentences of earlier tests, oldest first. They come back only when no other
    is left, starting with the one used longest ago.
    """
    spoken = {normalize(text) for text in said}
    fresh = [s for s in load(language)["clone_sentences"] if normalize(s) not in spoken]
    unused = [s for s in fresh if s not in used]
    if unused:
        return secrets.choice(unused)
    if not fresh:  # someone recorded every sentence we have
        return said[-1]
    return min(fresh, key=lambda s: len(used) - used[::-1].index(s))
