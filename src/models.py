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
    if model_type == "mlp":
        try:
            import torch
            import torch.nn as nn
        except ImportError as exc:
            raise ImportError("Install torch to use model.type=mlp") from exc
        class MLPCoxModel(nn.Module):
            def __init__(self):
                super().__init__(); torch.manual_seed(seed)
                hidden = int(model_config.get("hidden_dim", 64))
                self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Dropout(float(model_config.get("dropout", 0.1))), nn.Linear(hidden, 1))
            def forward(self, x): return self.net(x).squeeze(-1)
            def predict_risk(self, x):
                with torch.no_grad(): return self(torch.as_tensor(x, dtype=torch.float32)).cpu().numpy()
        return MLPCoxModel()
    if model_type != "linear":
        raise ValueError(f"Unsupported model type: {model_type}")
    return LinearCoxModel(n_features=n_features, seed=seed)
