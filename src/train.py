from __future__ import annotations

from pathlib import Path

import numpy as np

from .dataset import SurvivalDataset, load_survival_dataset
from .evaluate import evaluate_model
from .io_utils import save_json
from .losses import cox_partial_log_likelihood
from .models import LinearCoxModel, build_model
from .plotting import save_history_csv
from .preprocessing import StandardScaler, select_top_variance_features
from .seed import set_seed
from .splits import train_val_test_split
from .utils import load_config, prepare_output_dirs


def _cox_gradient(x: np.ndarray, time: np.ndarray, event: np.ndarray, risk: np.ndarray) -> tuple[np.ndarray, float]:
    order = np.argsort(-time)
    x = x[order]
    event = event[order].astype(float)
    risk = risk[order]

    exp_risk = np.exp(np.clip(risk, -50, 50))
    cum_exp = np.cumsum(exp_risk)
    weighted_x = np.cumsum(exp_risk[:, None] * x, axis=0)
    expected_x = weighted_x / cum_exp[:, None]
    diff = event[:, None] * (x - expected_x)
    n_events = max(event.sum(), 1.0)
    grad_w = -diff.sum(axis=0) / n_events
    grad_w = np.clip(grad_w, -10.0, 10.0)
    grad_b = -float((event * (1.0 - 1.0)).sum()) / n_events
    return grad_w, grad_b


def fit_model(
    model: LinearCoxModel,
    train_data: SurvivalDataset,
    val_data: SurvivalDataset,
    learning_rate: float = 0.05,
    epochs: int = 150,
    l2: float = 1e-4,
    verbose: bool = True,
    patience: int = 20,
    min_delta: float = 1e-4,
) -> list[dict[str, float]]:
    history = []
    best_score, best_state, stale = -np.inf, model.state_dict(), 0
    for epoch in range(1, epochs + 1):
        train_risk = np.clip(model.forward(train_data.x), -50.0, 50.0)
        grad_w, _ = _cox_gradient(train_data.x, train_data.time, train_data.event, train_risk)
        grad_w = np.nan_to_num(grad_w, nan=0.0, posinf=10.0, neginf=-10.0)
        model.weights -= learning_rate * (grad_w + l2 * model.weights)
        model.weights = np.nan_to_num(model.weights, nan=0.0, posinf=5.0, neginf=-5.0)
        model.weights = np.clip(model.weights, -5.0, 5.0)

        train_loss = cox_partial_log_likelihood(train_risk, train_data.time, train_data.event)
        val_metrics = evaluate_model(model, val_data)
        history.append(
            {
                "epoch": float(epoch),
                "train_loss": float(train_loss),
                "val_c_index": float(val_metrics["c_index"]),
            }
        )
        score = val_metrics["c_index"]
        if score > best_score + min_delta:
            best_score, best_state, stale = score, model.state_dict(), 0
        else:
            stale += 1
        if patience > 0 and stale >= patience:
            if verbose: print(f"early stopping at epoch={epoch:03d}; best_val_c_index={best_score:.4f}")
            break
        if verbose and (epoch == 1 or epoch == epochs or epoch % 10 == 0):
            print(
                f"epoch={epoch:03d} train_loss={train_loss:.4f} "
                f"val_c_index={val_metrics['c_index']:.4f}"
            )
    model.load_state_dict(best_state)
    return history

def fit_mlp_model(model, train_data, val_data, learning_rate=0.001, epochs=100, l2=1e-4, verbose=True, patience=20, min_delta=1e-4):
    import torch
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=l2)
    history, best, best_state, stale = [], -np.inf, None, 0
    x = torch.as_tensor(train_data.x, dtype=torch.float32); t = torch.as_tensor(train_data.time, dtype=torch.float32); e = torch.as_tensor(train_data.event, dtype=torch.float32)
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(); risk = model(x); order = torch.argsort(t, descending=True); sr, se = risk[order], e[order]
        loss = -(sr[se > 0] - torch.logcumsumexp(sr, dim=0)[se > 0]).mean() if torch.any(se > 0) else risk.sum() * 0
        loss.backward(); optimizer.step(); score = evaluate_model(model, val_data)["c_index"]
        history.append({"epoch": float(epoch), "train_loss": float(loss.detach()), "val_c_index": float(score)})
        if score > best + min_delta: best, best_state, stale = score, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
        else: stale += 1
        if patience > 0 and stale >= patience: break
    if best_state: model.load_state_dict(best_state)
    return history


def prepare_datasets(config: dict) -> tuple[dict[str, SurvivalDataset], dict]:
    dataset = load_survival_dataset(config["data"]["path"])
    split_cfg = config["split"]
    split_indices = train_val_test_split(
        n_samples=dataset.n_samples,
        train_size=split_cfg["train_size"],
        val_size=split_cfg["val_size"],
        test_size=split_cfg["test_size"],
        seed=config["seed"],
    )
    datasets = {name: dataset.subset(indices) for name, indices in split_indices.items()}

    top_k = config["preprocessing"].get("variance_top_k")
    x_train, feature_indices = select_top_variance_features(datasets["train"].x, top_k)
    scaler = StandardScaler()
    if config["preprocessing"].get("standardize", True):
        x_train = scaler.fit_transform(x_train)
    else:
        scaler.fit(x_train)

    selected_features = [datasets["train"].feature_names[i] for i in feature_indices]
    for split_name, split_dataset in datasets.items():
        split_x = split_dataset.x[:, feature_indices]
        if config["preprocessing"].get("standardize", True):
            split_x = scaler.transform(split_x)
        datasets[split_name] = SurvivalDataset(
            patient_ids=split_dataset.patient_ids,
            feature_names=selected_features,
            x=split_x,
            time=split_dataset.time,
            event=split_dataset.event,
        )

    artifacts = {
        "feature_indices": feature_indices.tolist(),
        "feature_names": selected_features,
        "scaler_mean": scaler.mean_.tolist() if scaler.mean_ is not None else [],
        "scaler_scale": scaler.scale_.tolist() if scaler.scale_ is not None else [],
    }
    return datasets, artifacts


def train_pipeline(config_path: str | Path | None = None) -> dict:
    config = load_config(config_path)
    set_seed(config["seed"])
    output_dirs = prepare_output_dirs(config)
    datasets, preprocessing_artifacts = prepare_datasets(config)
    model = build_model(config["model"], n_features=datasets["train"].n_features, seed=config["seed"])

    fitter = fit_mlp_model if config["model"].get("type") == "mlp" else fit_model
    history = fitter(model, datasets["train"], datasets["val"], **config["train"])
    metrics = {split: evaluate_model(model, data) for split, data in datasets.items()}

    checkpoint_path = output_dirs["checkpoint_dir"] / f"{config['model'].get('type', 'linear')}_cox_model.npz"
    if config["model"].get("type") == "mlp":
        import torch
        torch.save(model.state_dict(), checkpoint_path.with_suffix(".pt"))
        checkpoint_path = checkpoint_path.with_suffix(".pt")
    else:
        np.savez(checkpoint_path, **model.state_dict())
    save_history_csv(history, output_dirs["log_dir"] / "train_history.csv")
    from .plotting import save_kaplan_meier_plot
    save_kaplan_meier_plot(datasets["test"].time, datasets["test"].event, model.predict_risk(datasets["test"].x), output_dirs["figure_dir"] / "test_kaplan_meier.png")
    summary = {
        "config": config,
        "metrics": metrics,
        "preprocessing": preprocessing_artifacts,
        "checkpoint_path": str(checkpoint_path),
    }
    save_json(summary, output_dirs["table_dir"] / "metrics_summary.json")
    return summary
