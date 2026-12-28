import pytest

from cyc import prompts
from cyc.config import LANGUAGES, REPO
from cyc.scoring import normalize

FOLDER = REPO / "sentences"


@pytest.mark.parametrize("language", LANGUAGES)
def test_sentence_files_are_usable(language):
    read, clones = prompts.to_read(FOLDER, language), prompts.for_clones(FOLDER, language)
    every = [normalize(s) for s in read + clones]
    assert len(read) >= 30 and len(clones) >= 5
    assert len(set(every)) == len(every)
    assert not any(c.isdigit() for s in read + clones for c in s)
    assert all(5 <= len(s.split()) <= 20 for s in read + clones)


def test_picks_are_random_and_least_recorded_first():
    every = prompts.to_read(FOLDER, "de")
    picks = [prompts.pick(every, []) for _ in range(20)]
    assert all(len(set(p)) == 5 for p in picks) and len({tuple(p) for p in picks}) > 1
    said = [s.lower().rstrip(".") for s in every[3:]]
    assert {*every[:3]} < {*prompts.pick(every, said)}
    assert prompts.pick(every[:2], every * 2) in (every[:2], every[1::-1])


def test_a_clone_never_says_a_recorded_sentence():
    every = prompts.for_clones(FOLDER, "de")
    said = [s.lower().rstrip(".") for s in every[1:]]
    assert prompts.clone_sentence(every, said, []) == every[0]
    assert prompts.clone_sentence([], ["Hallo"], []) == "Hallo"


def test_sentences_come_back_only_when_all_were_used():
    every = prompts.for_clones(FOLDER, "en")
    assert prompts.clone_sentence(every, ["x"], every[1:]) == every[0]
    assert prompts.clone_sentence(every, ["x"], [*every, every[0]]) == every[1]
