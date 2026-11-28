import math
import random

import pytest

from b469.models import CHANCE, NGram


def test_untrained_model_is_random_guessing():
    bits, n = NGram(6).bits(["0123456789"])
    assert bits / n == pytest.approx(math.log2(10))
    assert CHANCE == pytest.approx(math.log2(10), abs=1e-4)


@pytest.mark.parametrize("order", [0, 1, 3, 8])
def test_probabilities_sum_to_one(order):
    model = NGram(order).fit(["1184211842118421", "90909090"])
    for history in ["", "1", "1184", "9090", "5555555"]:
        assert sum(model.probs(history).values()) == pytest.approx(1)


def test_training_makes_repeated_text_cheap():
    text = "1184231" * 30
    bits, n = NGram(4).fit([text]).bits([text])
    assert bits / n < 0.5


def test_sampling_is_deterministic():
    model = NGram(4).fit(["1184231" * 10, "90901234"])
    assert model.sample(random.Random(1), 50) == model.sample(random.Random(1), 50)
