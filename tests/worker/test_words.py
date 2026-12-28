import math

import pytest

from cyc_worker.words import decode_words, group_words, match_times, plain_words, token_pieces


class ByteTokenizer:
    """Byte-level BPE stand-in: tokens are byte strings, ids may split a character."""

    def __init__(self, *tokens: bytes) -> None:
        self.tokens = [*tokens, b""]
        self.all_special_ids = [len(tokens)]

    def decode(self, ids, **_):
        return b"".join(self.tokens[i] for i in ids).decode("utf-8", errors="replace")


def test_character_split_over_tokens_stays_whole():
    tokenizer = ByteTokenizer(b" Stra", b"\xc3", b"\x9f", b"e", b".")
    pieces = token_pieces([0, 1, 2, 3, 4], tokenizer.decode)
    assert pieces == [(" Stra", [0]), ("ß", [1, 2]), ("e", [3]), (".", [4])]


def test_words_keep_punctuation_and_umlauts():
    tokenizer = ByteTokenizer(b" Die", b" Stra", b"\xc3", b"\x9f", b"e", b",", b" fr\xc3\xbch")
    text, words = decode_words([0, 1, 2, 3, 4, 5, 6, 7], [-0.1] * 7 + [-9.0], tokenizer)
    assert text == "Die Straße, früh"
    assert [w["text"] for w in words] == ["Die", "Straße,", "früh"]
    assert [t["text"] for t in words[1]["tokens"]] == [" Stra", "ß", "", "e", ","]
    assert words[2]["confidence"] == pytest.approx(math.exp(-0.1), abs=1e-5)  # special dropped


def test_confidence_is_exp_of_mean_logprob():
    pieces = [(" Gesch", [0]), ("wind", [1]), ("igkeit", [2])]
    [word] = group_words(pieces, [-0.3, -0.6, -0.9])
    assert word["confidence"] == pytest.approx(math.exp(-0.6), abs=1e-5)


def test_lone_space_token_belongs_to_next_word():
    words = group_words([("um", [0]), (" ", [1]), ("9", [2])], [-0.1, -0.5, -0.3])
    assert [len(w["tokens"]) for w in words] == [1, 2]
    assert words[1]["confidence"] == pytest.approx(math.exp(-0.4), abs=1e-5)


def test_token_spanning_two_words_counts_for_both():
    words = group_words([("a", [0]), (". B", [1])], [-0.1, -0.2])
    assert [w["text"] for w in words] == ["a.", "B"]
    assert [len(w["tokens"]) for w in words] == [2, 1]


def test_word_times_ignore_punctuation():
    pieces = [(" ja", [0]), (".", [1])]
    [word] = group_words(pieces, [-0.1, -0.1], [(0.5, 0.8), (0.8, 2.0)])
    assert (word["start"], word["end"]) == (0.5, 0.8)


def test_word_without_length_has_no_end():
    [word] = group_words([(" ja", [0]), (".", [1])], [-0.1, -0.1], [(3.44, 3.44), (3.44, None)])
    assert (word["start"], word["end"]) == (3.44, None)


def test_match_times_skips_unaligned_and_joins_pieces():
    chunks = [
        {"text": "Die", "timestamp": (0.0, 0.2)},
        {"text": "Straße,", "timestamp": (0.2, 0.7)},
        {"text": "今", "timestamp": (0.8, 0.9)},
        {"text": "日", "timestamp": (0.9, 1.0)},
    ]
    assert match_times(["Die", "–", "Straße,", "今日", "nie"], chunks) == [
        {"start": 0.0, "end": 0.2},
        None,
        {"start": 0.2, "end": 0.7},
        {"start": 0.8, "end": 1.0},
        None,
    ]


def test_plain_words_have_no_numbers():
    assert plain_words("ja nein")[1] == {
        "text": "nein",
        "start": None,
        "end": None,
        "confidence": None,
        "tokens": None,
    }


def test_german_umlauts_and_sharp_s_split_into_bytes():
    pieces = [b" \xc3", b"\x9c", b"ber", b" gro\xc3", b"\x9f", b"e", b" \xc3\xa4", b"\xc3"]
    tokenizer = ByteTokenizer(*pieces, b"\xb6")
    ids = list(range(9))
    text, words = decode_words(ids, [-0.1 * i for i in ids], tokenizer)
    assert text == "Über große äö"
    assert [w["text"] for w in words] == ["Über", "große", "äö"]
    assert [len(w["tokens"]) for w in words] == [3, 3, 3]
    assert words[1]["confidence"] == pytest.approx(math.exp(-0.4), abs=1e-5)
