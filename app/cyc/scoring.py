"""Word and character error rates. Pure Python."""

import math
import random
import unicodedata

_APOSTROPHES = str.maketrans({c: "'" for c in "\u2019\u2018\u02bc\u00b4`"})
_HYPHENS = "-\u2010\u2011"
BOOTSTRAP_SAMPLES = 2000
SEED = 1234
Z = 1.96


def normalize(text: str) -> str:
    """NFKC, lower case, no punctuation except apostrophes and hyphens inside words."""
    # Apostrophes first: NFKC would turn an acute accent into a space and a combining mark.
    text = unicodedata.normalize("NFKC", text.translate(_APOSTROPHES)).lower()
    chars = []
    for ch in text:
        if ch == "'" or ch in _HYPHENS:
            chars.append("'" if ch == "'" else "-")
        elif unicodedata.category(ch) == "Pd":
            chars.append(" ")  # dashes separate words
        elif not unicodedata.category(ch).startswith("P"):
            chars.append(ch)
    text = "".join(chars)
    out = []
    for i, ch in enumerate(text):
        if ch in "'-":
            if not (0 < i < len(text) - 1 and text[i - 1].isalnum() and text[i + 1].isalnum()):
                continue
        out.append(ch)
    return " ".join("".join(out).split())


def edit_ops(ref: list, hyp: list) -> list[tuple[str, int | None, int | None]]:
    """Levenshtein alignment as (op, ref_index, hyp_index); op is ok, sub, del or ins.

    Among the alignments with the fewest errors, the one with the most matches is chosen.
    """
    n, m = len(ref), len(hyp)
    error = n + m + 1  # one error outweighs any number of matches
    d = [[(i + j) * error if not (i and j) else 0 for j in range(m + 1)] for i in range(n + 1)]
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            step = -1 if ref[i - 1] == hyp[j - 1] else error
            d[i][j] = min(d[i - 1][j - 1] + step, d[i - 1][j] + error, d[i][j - 1] + error)
    ops = []
    i, j = n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (-1 if ref[i - 1] == hyp[j - 1] else error):
            i, j = i - 1, j - 1
            ops.append(("ok" if ref[i] == hyp[j] else "sub", i, j))
        elif i and d[i][j] == d[i - 1][j] + error:
            i -= 1
            ops.append(("del", i, None))
        else:
            j -= 1
            ops.append(("ins", None, j))
    return ops[::-1]


def _strip_punctuation(word: str) -> str:
    start, end = 0, len(word)
    while start < end and unicodedata.category(word[start]).startswith("P"):
        start += 1
    while end > start and unicodedata.category(word[end - 1]).startswith("P"):
        end -= 1
    return word[start:end]


def ref_tokens(text: str) -> list[tuple[str, str]]:
    """(display word, normalized word) pairs of a reference transcript."""
    tokens = []
    for raw in text.split():
        parts = normalize(raw).split()
        for part in parts:
            tokens.append((_strip_punctuation(raw) if len(parts) == 1 else part, part))
    return tokens


def _span(start, end) -> dict | None:
    """A word's time from the model. The end may be unknown when the start is not."""
    return None if start is None else {"start": start, "end": end}


def score_clip(reference: str, text: str, words: list[dict] | None) -> dict:
    """Score one clip. `words` are worker words; without them the text is split."""
    hyp = []
    for w in words or [{"text": t} for t in text.split()]:
        parts = normalize(w.get("text", "")).split()
        for part in parts:
            hyp.append(
                {
                    "text": w["text"].strip() if len(parts) == 1 else part,
                    "norm": part,
                    "confidence": w.get("confidence"),
                    "tokens": w.get("tokens"),
                    "native": _span(w.get("start"), w.get("end")),
                    "aligned": None,
                    "op": "ok",
                    "ref": None,
                }
            )
    ref = ref_tokens(reference)
    errors = {"sub": 0, "del": 0, "ins": 0}
    missed = []
    last = -1
    for op, i, j in edit_ops([norm for _, norm in ref], [w["norm"] for w in hyp]):
        if op != "ok":
            errors[op] += 1
        if op == "del":
            missed.append({"ref": ref[i][0], "ref_index": i, "after_word": last})
            continue
        last = j
        hyp[j]["op"] = op
        hyp[j]["ref"] = None if i is None else ref[i][0]

    ref_chars = " ".join(norm for _, norm in ref)
    hyp_chars = " ".join(w["norm"] for w in hyp)
    char_errors = sum(op != "ok" for op, _, _ in edit_ops(list(ref_chars), list(hyp_chars)))
    total = sum(errors.values())
    return {
        "wer": total / len(ref) if ref else None,
        "cer": char_errors / len(ref_chars) if ref_chars else None,
        "errors": errors,
        "ref_words": len(ref),
        "char_errors": char_errors,
        "ref_chars": len(ref_chars),
        "words": hyp,
        "missed": missed,
    }


def error_count(reference: str, text: str) -> int:
    return sum(score_clip(reference, text, None)["errors"].values())


def wer_interval(clips: list[tuple[int, int]]) -> tuple[float, float] | None:
    """95% range for pooled WER from (errors, reference words) per clip."""
    words = sum(n for _, n in clips)
    errors = sum(e for e, _ in clips)
    # With more errors than words (many insertions) a proportion range means nothing.
    if not words or errors > words:
        return None
    # When every clip has the same rate, resampling cannot show any spread.
    if len(clips) >= 5 and len({e / n for e, n in clips if n}) > 1:
        rng = random.Random(SEED)
        rates = []
        for _ in range(BOOTSTRAP_SAMPLES):
            sample = rng.choices(clips, k=len(clips))
            n = sum(n for _, n in sample)
            if n:
                rates.append(sum(e for e, _ in sample) / n)
        rates.sort()
        return rates[int(0.025 * (len(rates) - 1))], rates[math.ceil(0.975 * (len(rates) - 1))]
    p = errors / words
    d = 1 + Z * Z / words
    centre = (p + Z * Z / (2 * words)) / d
    half = Z * math.sqrt(p * (1 - p) / words + Z * Z / (4 * words * words)) / d
    return max(0.0, centre - half), min(1.0, centre + half)


def pooled(clips: list[dict]) -> dict:
    """Pooled WER, CER, range and error counts over scored clips."""
    errors = {k: sum(c["errors"][k] for c in clips) for k in ("sub", "del", "ins")}
    errors["total"] = sum(errors.values())
    words = sum(c["ref_words"] for c in clips)
    chars = sum(c["ref_chars"] for c in clips)
    interval = wer_interval([(sum(c["errors"].values()), c["ref_words"]) for c in clips])
    return {
        "wer": errors["total"] / words if words else None,
        "wer_low": interval[0] if interval else None,
        "wer_high": interval[1] if interval else None,
        "cer": sum(c["char_errors"] for c in clips) / chars if chars else None,
        "errors": errors,
        "ref_words": words,
    }
