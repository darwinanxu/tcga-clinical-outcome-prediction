from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

from .constants import (
    DEFAULT_CHECKPOINT_DIR,
    DEFAULT_DATA_PATH,
    DEFAULT_LOG_DIR,
    DEFAULT_TABLE_DIR,
    PROJECT_ROOT,
)
from .io_utils import ensure_dir, load_yaml


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def resolve_project_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_config(path: str | Path | None = None) -> Dict[str, Any]:
    config = {
        "seed": 7,
        "data": {"path": str(DEFAULT_DATA_PATH)},
        "preprocessing": {"variance_top_k": 512, "standardize": True},
        "split": {"train_size": 0.7, "val_size": 0.15, "test_size": 0.15},
        "model": {"type": "linear"},
        "train": {"learning_rate": 0.05, "epochs": 150, "l2": 1e-4, "verbose": True},
        "output": {
            "checkpoint_dir": str(DEFAULT_CHECKPOINT_DIR),
            "log_dir": str(DEFAULT_LOG_DIR),
            "table_dir": str(DEFAULT_TABLE_DIR),
        },
    }
    if path:
        config = deep_update(config, load_yaml(path))
    config["data"]["path"] = str(resolve_project_path(config["data"]["path"]))
    for key in ("checkpoint_dir", "log_dir", "table_dir", "figure_dir"):
        config["output"][key] = str(resolve_project_path(config["output"][key]))
    return config


def prepare_output_dirs(config: Dict[str, Any]) -> Dict[str, Path]:
    output = config["output"]
    return {
        "checkpoint_dir": ensure_dir(Path(output["checkpoint_dir"])),
        "log_dir": ensure_dir(Path(output["log_dir"])),
        "table_dir": ensure_dir(Path(output["table_dir"])),
        "figure_dir": ensure_dir(Path(output.get("figure_dir", PROJECT_ROOT / "results/figures"))),
    }
