import numpy as np
import pytest

from src.metrics import concordance_index


def test_concordance_index_prefers_better_rankings():
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([1, 1, 1])
    good_risk = np.array([3.0, 2.0, 1.0])
    bad_risk = np.array([1.0, 2.0, 3.0])

    assert concordance_index(time, event, good_risk) == 1.0
    assert concordance_index(time, event, bad_risk) == 0.0


def test_concordance_index_counts_tied_risk_as_half_credit():
    time = np.array([1.0, 2.0])
    event = np.array([1, 1])
    risk = np.array([2.0, 2.0])

    assert concordance_index(time, event, risk) == 0.5


def test_concordance_index_returns_zero_without_comparable_pairs():
    time = np.array([1.0, 1.0])
    event = np.array([0, 0])
    risk = np.array([1.0, 2.0])

    assert concordance_index(time, event, risk) == 0.0


def test_concordance_index_rejects_mismatched_lengths():
    with pytest.raises(ValueError, match="same length"):
        concordance_index(np.array([1.0]), np.array([1]), np.array([1.0, 2.0]))
