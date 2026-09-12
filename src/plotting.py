from __future__ import annotations

from pathlib import Path

import pandas as pd
import numpy as np


def save_history_csv(history: list[dict[str, float]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(path, index=False)
    return path

def save_kaplan_meier_plot(time, event, risk, path, title="Test-set survival by risk group") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    time, event, risk = [np.asarray(v, dtype=float) for v in (time, event, risk)]
    fig, ax = plt.subplots(figsize=(7, 5)); cutoff = np.median(risk)
    for label, mask in (("Low risk", risk <= cutoff), ("High risk", risk > cutoff)):
        t, e = time[mask], event[mask]; order = np.argsort(t); t, e = t[order], e[order]
        surv, xs, ys = 1.0, [0.0], [1.0]
        for value in np.unique(t):
            at_risk = (t >= value).sum(); deaths = ((t == value) & (e == 1)).sum()
            if at_risk: surv *= 1 - deaths / at_risk
            xs += [value, value]; ys += [ys[-1], surv]
        ax.step(xs, ys, where="post", label=f"{label} (n={mask.sum()})")
    ax.set(xlabel="Time", ylabel="Survival probability", ylim=(0, 1.05), title=title); ax.legend(); fig.tight_layout()
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); fig.savefig(path, dpi=150); plt.close(fig); return path
