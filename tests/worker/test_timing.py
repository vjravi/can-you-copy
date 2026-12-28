from cyc_worker.timing import RATE, WINDOW, pauses, token_times, windows
from cyc_worker.words import group_words


def tone(seconds: float) -> list[float]:
    return [0.5, -0.5] * int(seconds * RATE / 2)


def hush(seconds: float) -> list[float]:
    return [0.0] * int(seconds * RATE)


def test_long_audio_is_cut_in_the_quietest_100_ms():
    audio = tone(27.0) + hush(0.1) + tone(12.9)
    parts = list(windows(audio))
    cut = int(27.0 * RATE) + RATE // 20
    assert [offset for offset, _ in parts] == [0.0, cut / RATE]
    assert [len(part) for _, part in parts] == [cut, len(audio) - cut]


def test_audio_of_one_window_is_not_cut():
    [(offset, part)] = windows([0.1] * WINDOW)
    assert (offset, len(part)) == (0.0, WINDOW)


def test_pauses_need_300_ms_of_quiet():
    audio = tone(1.0) + hush(0.29) + tone(1.0) + hush(0.5) + tone(1.0) + hush(2.0)
    assert pauses(audio) == [(2.29, 2.79), (3.79, 5.79)]


def test_token_ends_at_the_next_onset():
    times = token_times([0.5, 0.9, 1.4], [False] * 3, [], offset=30.0, duration=2.0)
    assert times == [(30.5, 30.9), (30.9, 31.4), (31.4, None)]


def test_special_tokens_give_no_end():
    times = token_times([0.5, 0.9, 2.0], [False, False, True], [], offset=0.0, duration=2.0)
    assert times[:2] == [(0.5, 0.9), (0.9, None)]


def test_no_end_across_a_pause():
    onsets, flags = [1.0, 3.2, 8.96, 9.1], [False] * 4
    times = token_times(onsets, flags, [(3.7, 8.95)], offset=0.0, duration=12.0)
    assert [end for _, end in times] == [3.2, None, 9.1, None]


def test_no_end_for_a_token_placed_in_the_silence():
    times = token_times([12.86, 17.02], [False] * 2, [(12.8, 17.04)], offset=0.0, duration=17.04)
    assert times[0] == (12.86, None)


def test_leading_silence_does_not_cost_the_first_word_its_end():
    times = token_times([0.0, 0.9], [False] * 2, [(0.0, 0.5)], offset=0.0, duration=2.0)
    assert times[0] == (0.0, 0.9)


def test_word_without_a_model_end_has_none():
    pieces = [(" the", [0]), (" end", [1])]
    words = group_words(pieces, [-0.1, -0.1], [(0.5, 0.8), (0.8, None)])
    assert [(w["start"], w["end"]) for w in words] == [(0.5, 0.8), (0.8, None)]
