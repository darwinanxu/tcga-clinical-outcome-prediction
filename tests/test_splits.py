import numpy as np
import pytest

from src.splits import train_val_test_split


def test_split_covers_all_indices_without_overlap():
    splits = train_val_test_split(20, seed=3)
    merged = np.concatenate([splits["train"], splits["val"], splits["test"]])
    assert len(np.unique(merged)) == 20
    assert sorted(merged.tolist()) == list(range(20))


def test_split_rejects_nonpositive_sample_count():
    with pytest.raises(ValueError, match="positive"):
        train_val_test_split(0)


def test_split_rejects_invalid_split_sizes():
    with pytest.raises(ValueError, match="between"):
        train_val_test_split(10, train_size=1.2, val_size=-0.1, test_size=-0.1)
