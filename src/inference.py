from __future__ import annotations

import numpy as np

from .dataset import SurvivalDataset
from .models import LinearCoxModel


def predict_risk_scores(model: LinearCoxModel, dataset: SurvivalDataset) -> np.ndarray:
    return model.predict_risk(dataset.x)
