from pathlib import Path

from src.constants import PROJECT_ROOT
from src.utils import deep_update, load_config, resolve_project_path


def test_deep_update_preserves_nested_defaults():
    base = {"train": {"epochs": 100, "learning_rate": 0.05}, "seed": 7}
    override = {"train": {"epochs": 25}}

    merged = deep_update(base, override)

    assert merged["seed"] == 7
    assert merged["train"] == {"epochs": 25, "learning_rate": 0.05}


def test_resolve_project_path_keeps_absolute_paths():
    absolute_path = Path("/tmp/example.csv")

    assert resolve_project_path(absolute_path) == absolute_path


def test_load_config_resolves_relative_project_paths():
    config = load_config("configs/base.yaml")

    assert config["data"]["path"] == str(PROJECT_ROOT / "data/processed/tcga_stad_survival_dataset.csv")
    assert config["output"]["checkpoint_dir"] == str(PROJECT_ROOT / "results/checkpoints")
    assert config["output"]["log_dir"] == str(PROJECT_ROOT / "results/logs")
    assert config["output"]["table_dir"] == str(PROJECT_ROOT / "results/tables")
