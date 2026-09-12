"""Run repeated train/validation/test splits as a lightweight cross-validation report."""
from pathlib import Path
import sys, json
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.train import prepare_datasets, fit_model, fit_mlp_model
from src.models import build_model
from src.evaluate import evaluate_model
from src.utils import load_config
from src.seed import set_seed

if __name__ == "__main__":
    config = load_config(sys.argv[1] if len(sys.argv) > 1 else None)
    folds = int(config.get("cv", {}).get("folds", 5)); rows = []
    base_seed = config["seed"]
    for fold, seed in enumerate(range(base_seed, base_seed + folds), 1):
        config["seed"] = seed; set_seed(seed)
        data, _ = prepare_datasets(config); model = build_model(config["model"], data["train"].n_features, seed)
        (fit_mlp_model if config["model"].get("type") == "mlp" else fit_model)(model, data["train"], data["val"], **config["train"])
        rows.append({"fold": fold, **evaluate_model(model, data["test"])})
    out = Path(config["output"]["table_dir"]) / "cross_validation.json"; out.write_text(json.dumps(rows, indent=2)); print(rows)
