import math

import fairbench as fb
import pytest


@pytest.mark.parametrize(
    "predictions, expected",
    [([1, 1, 1, 1], 0.0), ([1, 1, 1, 0], math.sqrt(0.5))],
)
def test_gmi_uses_true_positive_and_true_negative_rates(predictions, expected):
    value = fb.measures.gmi(predictions=predictions, labels=[1, 0, 1, 0])

    assert float(value) == pytest.approx(expected)
