from __future__ import annotations

import numpy as np


def concordance_index(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> float:
    concordant = 0.0
    comparable = 0.0

    for i in range(len(time)):
        for j in range(i + 1, len(time)):
            if time[i] == time[j] and event[i] == event[j]:
                continue
            if event[i] == 1 and time[i] < time[j]:
                comparable += 1
                concordant += 1 if risk[i] > risk[j] else 0.5 if risk[i] == risk[j] else 0.0
            elif event[j] == 1 and time[j] < time[i]:
                comparable += 1
                concordant += 1 if risk[j] > risk[i] else 0.5 if risk[i] == risk[j] else 0.0

    if comparable == 0:
        return 0.0
    return float(concordant / comparable)


def summarize_split_metrics(time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> dict[str, float]:
    return {"c_index": concordance_index(time, event, risk)}
