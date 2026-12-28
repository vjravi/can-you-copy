"""Windows for long audio and Whisper token times. Standard library only."""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

RATE = 16000
WINDOW = 30 * RATE
FRAME = RATE // 100  # 10 ms
PAUSE = 30  # frames: 0.3 s of quiet is a pause, not part of a word


def windows(audio) -> Iterator[tuple[float, Sequence[float]]]:
    """Cut audio longer than 30 s at the quietest point in the last 5 s of each window.

    Yields (offset in seconds, samples).
    """
    start = 0
    step = RATE // 10
    while len(audio) - start > WINDOW:
        first = start + WINDOW - 5 * RATE
        energy = _energy(audio[first : start + WINDOW], step)
        cut = first + energy.index(min(energy)) * step + step // 2
        yield start / RATE, audio[start:cut]
        start = cut
    yield start / RATE, audio[start:]


def pauses(audio) -> list[tuple[float, float]]:
    """Quiet stretches of at least 0.3 s, as (start, end) seconds."""
    levels = [math.sqrt(e / FRAME) for e in _energy(audio, FRAME)]
    if not levels:
        return []
    threshold = 0.05 * sorted(levels)[int(0.95 * (len(levels) - 1))]
    found, first = [], None
    for i, level in enumerate([*levels, math.inf]):
        if level <= threshold:
            first = i if first is None else first
        elif first is not None:
            if i - first >= PAUSE:
                found.append((first * FRAME / RATE, min(i * FRAME, len(audio)) / RATE))
            first = None
    return found


def token_times(
    onsets: Sequence[float],
    special: Sequence[bool],
    quiet: Sequence[tuple[float, float]],
    offset: float,
    duration: float,
) -> list[tuple[float, float | None]]:
    """(start, end) of each token of one window, on the time line of the whole clip.

    Whisper gives onsets only. A token ends where the next one starts, unless a pause lies
    in between or nothing follows: then the model gave no end, and it is None.
    """
    times: list[tuple[float, float | None]] = [(0.0, None)] * len(onsets)
    following = None
    for i in range(len(onsets) - 1, -1, -1):
        start = min(onsets[i], duration)
        end = following
        # A pause that only covers the beginning of the token is leading silence.
        if end is not None and any(
            a < end and b > start and (a > start or b >= end) for a, b in quiet
        ):
            end = None
        times[i] = (offset + start, None if end is None else offset + end)
        if not special[i]:
            following = start
    return times


def _energy(audio, size: int) -> list[float]:
    """Sum of squares of each run of `size` samples."""
    samples = audio.tolist() if hasattr(audio, "tolist") else audio
    return [sum(x * x for x in samples[i : i + size]) for i in range(0, len(samples), size)]
