import pytest

from cyc import scoring


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Straße, Größe: ÄÖÜ!", "straße größe äöü"),
        ("Das „E-Mail“-Postfach…", "das e-mail-postfach"),
        ("It’s the 'best' — really - yes", "it's the best really yes"),
        ("  ﬁne\tＡＢ  ", "fine ab"),
        ("Geschwindigkeitsbegrenzung.", "geschwindigkeitsbegrenzung"),
        ("?!", ""),
    ],
)
def test_normalize(raw, expected):
    assert scoring.normalize(raw) == expected


def test_alignment_operations():
    ops = scoring.edit_ops("a b c d".split(), "a x c d e".split())
    assert [o[0] for o in ops] == ["ok", "sub", "ok", "ok", "ins"]


def test_score_clip_marks_words_and_missed():
    heard = {"confidence": 0.9, "start": 0.0, "end": 0.1}
    words = [{"text": t, **heard} for t in "uh Die Regal gilt".split()]
    score = scoring.score_clip("Die Regel gilt erst.", "uh Die Regal gilt", words)
    assert score["errors"] == {"sub": 1, "del": 1, "ins": 1}
    assert score["wer"] == 3 / 4
    assert [w["op"] for w in score["words"]] == ["ins", "ok", "sub", "ok"]
    assert score["words"][2]["ref"] == "Regel"
    assert score["missed"] == [{"ref": "erst", "ref_index": 3, "after_word": 3}]
    assert score["words"][1]["native"] == {"start": 0.0, "end": 0.1}


def test_missed_before_first_word_and_no_timestamps():
    score = scoring.score_clip("Guten Morgen", "Morgen", None)
    assert score["missed"] == [{"ref": "Guten", "ref_index": 0, "after_word": -1}]
    assert score["words"][0]["native"] is None
    assert score["words"][0]["confidence"] is None


def test_word_with_a_start_but_no_end_keeps_the_start():
    words = [{"text": "Morgen", "confidence": 0.9, "start": 1.2, "end": None}]
    score = scoring.score_clip("Morgen", "Morgen", words)
    assert score["words"][0]["native"] == {"start": 1.2, "end": None}


def test_compound_split_counts_as_two_errors():
    score = scoring.score_clip("am Donnerstagnachmittag", "am Donnerstag Nachmittag", None)
    assert score["errors"] == {"sub": 1, "del": 0, "ins": 1}
    assert score["cer"] == pytest.approx(1 / len("am donnerstagnachmittag"))


def test_pooled_wer_uses_all_words():
    clips = [
        scoring.score_clip("eins", "zwei", None),
        scoring.score_clip("a b c d e f g h i", "a b c d e f g h i", None),
    ]
    assert scoring.pooled(clips)["wer"] == pytest.approx(0.1)
    assert scoring.pooled(clips)["errors"] == {"sub": 1, "del": 0, "ins": 0, "total": 1}


def test_empty_reference_is_unknown_not_zero():
    pooled = scoring.pooled([scoring.score_clip("...", "hallo", None)])
    assert pooled["wer"] is None and pooled["cer"] is None and pooled["wer_low"] is None


def test_wilson_interval_for_few_clips():
    low, high = scoring.wer_interval([(0, 10), (1, 10)])
    assert low == pytest.approx(0.0089, abs=1e-3)
    assert high == pytest.approx(0.2361, abs=1e-3)


def test_bootstrap_is_deterministic_and_brackets_the_rate():
    clips = [(0, 8), (1, 8), (2, 8), (0, 8), (4, 8)]
    first = scoring.wer_interval(clips)
    assert first == scoring.wer_interval(clips)
    assert first[0] <= 7 / 40 <= first[1]
    assert first[0] < first[1]


def test_a_perfect_score_still_has_a_range():
    low, high = scoring.wer_interval([(0, 10)] * 5)
    assert low == 0
    assert high == pytest.approx(0.0713, abs=1e-3)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("geht´s", "geht's"), ("geht`s", "geht's"), ("l’eau", "l'eau"), ("don't", "don't")],
)
def test_every_apostrophe_is_the_same(raw, expected):
    assert scoring.normalize(raw) == expected


def test_no_range_when_errors_exceed_the_reference():
    assert scoring.wer_interval([(3, 1)]) is None
    assert scoring.wer_interval([(3, 1)] * 5) is None
    pooled = scoring.pooled([scoring.score_clip("ja", "nein nein nein", None)])
    assert pooled["wer"] == 3 and pooled["wer_low"] is None and pooled["wer_high"] is None
