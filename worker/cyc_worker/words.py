"""Group decoder tokens into words with confidences. Standard library only."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Callable, Sequence

REPLACEMENT = "\ufffd"


def token_pieces(
    ids: Sequence[int], decode: Callable[[list[int]], str]
) -> list[tuple[str, list[int]]]:
    """Split the decoded text into pieces, each with the indices of the tokens that produced it.

    Decoding growing prefixes works for byte-level BPE and SentencePiece alike. A character
    split over several tokens (umlauts, ß in byte-level vocabularies) stays one piece.
    """
    pieces: list[tuple[str, list[int]]] = []
    done = ""
    pending: list[int] = []
    for i in range(len(ids)):
        pending.append(i)
        text = decode(list(ids[: i + 1]))
        if text.endswith(REPLACEMENT) and i + 1 < len(ids):
            continue
        if len(text) > len(done):
            pieces.append((text[len(done) :], pending))
            pending = []
            done = text
    if pending and pieces:
        pieces[-1][1].extend(pending)
    return pieces


def decode_words(
    ids: Sequence[int],
    logprobs: Sequence[float],
    tokenizer,
    times: Sequence[tuple[float, float | None]] | None = None,
) -> tuple[str, list[dict]]:
    """Text and words for generated token ids. Special tokens are dropped, with their scores."""
    special = set(tokenizer.all_special_ids)
    keep = [i for i, token in enumerate(ids) if token not in special]
    pieces = token_pieces(
        [ids[i] for i in keep],
        lambda t: tokenizer.decode(
            t, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ),
    )
    words = group_words(
        pieces,
        [logprobs[i] for i in keep],
        None if times is None else [times[i] for i in keep],
    )
    return "".join(p for p, _ in pieces).strip(), words


def group_words(
    pieces: list[tuple[str, list[int]]],
    logprobs: Sequence[float],
    times: Sequence[tuple[float, float | None]] | None = None,
) -> list[dict]:
    """Whitespace separated words, so punctuation stays with the word it is written against.

    `confidence` is exp(mean token logprob) over every token that contributed to the word.
    With per-token `times`, a word spans its tokens, not counting punctuation.
    """
    text = "".join(p for p, _ in pieces)
    owner = [n for n, (p, _) in enumerate(pieces) for _ in p]
    words: list[dict] = []
    start = None
    leading: list[int] = []  # whitespace-only pieces belong to the word that follows
    for pos, char in enumerate(text + " "):
        if not char.isspace():
            if start is None:
                start = pos
        elif start is not None:
            used = list(dict.fromkeys(leading + owner[start:pos]))
            tokens = []
            for n in used:
                piece, indices = pieces[n]
                # A piece built from several tokens keeps its text on the first one only.
                for j, i in enumerate(indices):
                    tokens.append({"text": "" if j else piece, "logprob": _round(logprobs[i])})
            values = [logprobs[i] for n in used for i in pieces[n][1]]
            begin = end = None
            if times is not None:
                spoken = [n for n in used if any(c.isalnum() for c in pieces[n][0])] or used
                indices = [i for n in spoken for i in pieces[n][1]]
                begin = round(min(times[i][0] for i in indices), 3)
                last = times[indices[-1]][1]
                # The next token can start at the same moment; then there is no usable end.
                end = None if last is None or round(last, 3) <= begin else round(last, 3)
            words.append(
                {
                    "text": text[start:pos],
                    "start": begin,
                    "end": end,
                    "confidence": _round(math.exp(sum(values) / len(values))),
                    "tokens": tokens,
                }
            )
            start = None
            leading = []
        if pos < len(text) and char.isspace() and not pieces[owner[pos]][0].strip():
            leading.append(owner[pos])
    return words


def plain_words(text: str) -> list[dict]:
    """Words for a model that gives text only."""
    return [
        {"text": w, "start": None, "end": None, "confidence": None, "tokens": None}
        for w in text.split()
    ]


def match_times(words: Sequence[str], chunks: Sequence[dict]) -> list[dict | None]:
    """Give each word the times of the aligner chunks that spell it, or None.

    Chunks are {"text", "timestamp": (start, end)} in order. Words the aligner left out
    have no chunk; words written without spaces arrive as several chunks.
    """

    def letters(text: str) -> str:
        return "".join(c for c in unicodedata.normalize("NFKC", text).casefold() if c.isalnum())

    heard = [(letters(c["text"]), c["timestamp"]) for c in chunks]
    heard = [(t, ts) for t, ts in heard if t]
    result: list[dict | None] = []
    at = 0
    for word in words:
        wanted = letters(word)
        found = None
        for first in range(at, min(at + 8, len(heard))):
            got, last = "", first
            while last < len(heard) and len(got) < len(wanted):
                got += heard[last][0]
                last += 1
            if wanted and got == wanted:
                found = {
                    "start": round(float(heard[first][1][0]), 3),
                    "end": round(float(heard[last - 1][1][1]), 3),
                }
                at = last
                break
        result.append(found)
    return result


def _round(value: float) -> float:
    return round(float(value), 5)
