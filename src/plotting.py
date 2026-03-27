from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_history_csv(history: list[dict[str, float]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(path, index=False)
    return path
