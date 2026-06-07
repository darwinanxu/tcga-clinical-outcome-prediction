from __future__ import annotations

import numpy as np


def train_val_test_split(
    n_samples: int,
    train_size: float = 0.7,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    if n_samples <= 0:
        raise ValueError("n_samples must be positive.")
    if any(size < 0.0 or size > 1.0 for size in (train_size, val_size, test_size)):
        raise ValueError("Split sizes must be between 0.0 and 1.0.")
    if not np.isclose(train_size + val_size + test_size, 1.0):
        raise ValueError("Split sizes must sum to 1.0.")

    rng = np.random.default_rng(seed)
    indices = rng.permutation(n_samples)
    train_end = int(n_samples * train_size)
    val_end = train_end + int(n_samples * val_size)

    return {
        "train": indices[:train_end],
        "val": indices[train_end:val_end],
        "test": indices[val_end:],
    }
