import numpy as np

from src.metrics import concordance_index


def test_concordance_index_prefers_better_rankings():
    time = np.array([1.0, 2.0, 3.0])
    event = np.array([1, 1, 1])
    good_risk = np.array([3.0, 2.0, 1.0])
    bad_risk = np.array([1.0, 2.0, 3.0])

    assert concordance_index(time, event, good_risk) == 1.0
    assert concordance_index(time, event, bad_risk) == 0.0
