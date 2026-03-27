from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class StandardScaler:
    mean_: np.ndarray | None = None
    scale_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "StandardScaler":
        self.mean_ = x.mean(axis=0)
        scale = x.std(axis=0)
        scale[scale == 0.0] = 1.0
        self.scale_ = scale
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise ValueError("Scaler must be fit before transform.")
        return (x - self.mean_) / self.scale_

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)


def select_top_variance_features(x: np.ndarray, top_k: int | None) -> tuple[np.ndarray, np.ndarray]:
    if top_k is None or top_k <= 0 or top_k >= x.shape[1]:
        return x, np.arange(x.shape[1])
    indices = np.argsort(np.var(x, axis=0))[::-1][:top_k]
    indices = np.sort(indices)
    return x[:, indices], indices
