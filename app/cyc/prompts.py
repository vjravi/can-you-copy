"""Sentences to read aloud, and new ones for the cloned voices to say.

They live in plain text files, read on every request so that an edit shows at once.
"""

import secrets
from collections import Counter
from pathlib import Path

from cyc.scoring import normalize

COUNT = 5
MAX_LENGTH = 1000  # the longest transcript a clip can have


def _lines(path: Path) -> list[str]:
    """The sentences in a file, without comments, blank lines and repeats."""
    try:
        text = path.read_text(encoding="utf-8-sig", errors="replace")
    except OSError:
        return []
    lines = (line.strip() for line in text.splitlines())
    return list(dict.fromkeys(x for x in lines if x and x[0] != "#" and len(x) <= MAX_LENGTH))


def to_read(folder: Path, language: str) -> list[str]:
    return _lines(folder / f"{language}.txt")


def for_clones(folder: Path, language: str) -> list[str]:
    return _lines(folder / "clones" / f"{language}.txt")


def pick(sentences: list[str], said: list[str], count: int = COUNT) -> list[str]:
    """Random sentences, starting with those this person has recorded least often."""
    times = Counter(normalize(text) for text in said)
    shuffled = secrets.SystemRandom().sample(sentences, len(sentences))
    return sorted(shuffled, key=lambda s: times[normalize(s)])[:count]


def clone_sentence(sentences: list[str], said: list[str], used: list[str]) -> str:
    """A random sentence the person has not recorded.

    `used` are the sentences of earlier tests, oldest first. They come back only when no other
    is left, starting with the one used longest ago.
    """
    spoken = {normalize(text) for text in said}
    fresh = [s for s in sentences if normalize(s) not in spoken]
    unused = [s for s in fresh if s not in used]
    if unused:
        return secrets.choice(unused)
    if not fresh:  # someone recorded every sentence we have
        return said[-1]
    return min(fresh, key=lambda s: len(used) - used[::-1].index(s))
