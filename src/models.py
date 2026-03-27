from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class LinearCoxModel:
    n_features: int
    seed: int = 7

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        self.weights = rng.normal(0.0, 0.01, size=self.n_features)
        self.bias = 0.0

    def forward(self, x: np.ndarray) -> np.ndarray:
        safe_x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        safe_weights = np.nan_to_num(self.weights, nan=0.0, posinf=5.0, neginf=-5.0)
        safe_bias = float(np.nan_to_num(self.bias, nan=0.0, posinf=5.0, neginf=-5.0))
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            output = safe_x @ safe_weights + safe_bias
        return np.nan_to_num(output, nan=0.0, posinf=1e6, neginf=-1e6)

    def predict_risk(self, x: np.ndarray) -> np.ndarray:
        return self.forward(x)

    def state_dict(self) -> dict[str, np.ndarray | float]:
        return {"weights": self.weights.copy(), "bias": float(self.bias)}

    def load_state_dict(self, state_dict: dict[str, np.ndarray | float]) -> None:
        self.weights = np.asarray(state_dict["weights"], dtype=float)
        self.bias = float(state_dict["bias"])


def build_model(model_config: dict, n_features: int, seed: int = 7) -> LinearCoxModel:
    model_type = model_config.get("type", "linear")
    if model_type != "linear":
        raise ValueError(f"Unsupported model type: {model_type}")
    return LinearCoxModel(n_features=n_features, seed=seed)
