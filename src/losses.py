from __future__ import annotations

import numpy as np


def cox_partial_log_likelihood(log_risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    order = np.argsort(-time)
    sorted_risk = log_risk[order]
    sorted_event = event[order]
    log_cumsum = np.log(np.cumsum(np.exp(sorted_risk)))
    observed = sorted_event.astype(bool)
    if not np.any(observed):
        return 0.0
    return float(-np.mean(sorted_risk[observed] - log_cumsum[observed]))
