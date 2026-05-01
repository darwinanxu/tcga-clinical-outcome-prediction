from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import DEFAULT_CONFIG_PATH
from src.train import prepare_datasets
from src.utils import load_config


if __name__ == "__main__":
    for top_k in [128, 256, 512]:
        config = load_config(DEFAULT_CONFIG_PATH)
        config["preprocessing"]["variance_top_k"] = top_k
        datasets, _ = prepare_datasets(config)
        print({"top_k": top_k, "n_features": datasets["train"].n_features})
