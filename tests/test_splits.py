import numpy as np

from src.splits import train_val_test_split


def test_split_covers_all_indices_without_overlap():
    splits = train_val_test_split(20, seed=3)
    merged = np.concatenate([splits["train"], splits["val"], splits["test"]])
    assert len(np.unique(merged)) == 20
    assert sorted(merged.tolist()) == list(range(20))
