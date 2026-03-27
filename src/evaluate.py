from __future__ import annotations

from .dataset import SurvivalDataset
from .metrics import summarize_split_metrics
from .models import LinearCoxModel


def evaluate_model(model: LinearCoxModel, dataset: SurvivalDataset) -> dict[str, float]:
    risk = model.predict_risk(dataset.x)
    return summarize_split_metrics(dataset.time, dataset.event, risk)
