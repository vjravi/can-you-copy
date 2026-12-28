"""Needs torch and numpy: run with a Python that has worker/envs/main.txt."""

import math

import pytest

torch = pytest.importorskip("torch")

from cyc_worker.torch_common import token_logprobs  # noqa: E402


def test_each_token_is_scored_at_its_own_step():
    probabilities = [[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]]
    scores = tuple(torch.tensor([p]).log() for p in probabilities)
    assert token_logprobs(scores, [0, 1, 2]) == pytest.approx(
        [math.log(0.7), math.log(0.6), math.log(0.5)]
    )
    with pytest.raises(ValueError):
        token_logprobs(scores, [0, 1])
