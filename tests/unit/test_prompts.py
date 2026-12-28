import pytest

from cyc import prompts
from cyc.config import LANGUAGES
from cyc.scoring import normalize


@pytest.mark.parametrize("language", LANGUAGES)
def test_clone_sentences_are_new_and_have_no_digits(language):
    data = prompts.load(language)
    assert len(set(data["clone_sentences"])) >= 5
    assert not set(map(normalize, data["clone_sentences"])) & set(map(normalize, data["sentences"]))
    assert not any(c.isdigit() for s in data["clone_sentences"] for c in s)


def test_a_clone_never_says_a_recorded_sentence():
    every = prompts.load("de")["clone_sentences"]
    said = [s.lower().rstrip(".") for s in every[1:]]
    assert prompts.clone_sentence("de", said, []) == every[0]


def test_sentences_come_back_only_when_all_were_used():
    every = prompts.load("en")["clone_sentences"]
    assert prompts.clone_sentence("en", ["x"], every[1:]) == every[0]
    assert prompts.clone_sentence("en", ["x"], [*every, every[0]]) == every[1]
