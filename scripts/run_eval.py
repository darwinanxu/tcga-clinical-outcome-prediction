from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import DEFAULT_CONFIG_PATH
from src.evaluate import evaluate_model
from src.models import LinearCoxModel
from src.train import prepare_datasets
from src.utils import load_config


if __name__ == "__main__":
    config = load_config(DEFAULT_CONFIG_PATH)
    datasets, _ = prepare_datasets(config)
    state = np.load(Path(config["output"]["checkpoint_dir"]) / "linear_cox_model.npz")
    model = LinearCoxModel(n_features=datasets["test"].n_features, seed=config["seed"])
    model.load_state_dict({"weights": state["weights"], "bias": float(state["bias"])})
    print(evaluate_model(model, datasets["test"]))
