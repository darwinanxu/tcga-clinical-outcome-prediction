# TCGA Clinical Outcome Prediction

This repository contains a lightweight survival modeling pipeline for TCGA stomach adenocarcinoma (`TCGA-STAD`) data. The current version prepares a clinical outcome dataset from raw TCGA files and trains a minimal Cox-style linear risk model using `numpy`, `pandas`, and `PyYAML`.

The project is intentionally small and runnable in a plain Python environment. It does not currently depend on PyTorch.

## Current Scope

The repo currently supports:

- Preparing a merged survival dataset from TCGA expression and clinical tables
- Loading and cleaning the processed dataset
- Splitting patients into train/validation/test sets
- Selecting the top-variance expression features
- Standardizing features using training-set statistics
- Training a linear Cox risk model with a simple gradient-based optimizer
- Evaluating performance with concordance index (`c-index`)
- Saving checkpoints, training history, and metric summaries

The repo does not yet include:

- Deep learning models
- Hyperparameter search orchestration
- Kaplan-Meier plotting
- Cross-validation
- Production-ready experiment tracking

## Repository Layout

```text
tcga-clinical-outcome-prediction/
├── configs/
│   ├── base.yaml
│   ├── sweep_small.yaml
│   └── tcga_example.yaml
├── data/
│   ├── raw/stad_tcga/
│   └── processed/tcga_stad_survival_dataset.csv
├── notebooks/
│   └── 00_data_check.ipynb
├── results/
│   ├── checkpoints/
│   ├── figures/
│   ├── logs/
│   └── tables/
├── scripts/
│   ├── prepare_data.py
│   ├── run_ablation.py
│   ├── run_eval.py
│   └── run_train.py
├── src/
│   ├── dataset.py
│   ├── evaluate.py
│   ├── losses.py
│   ├── metrics.py
│   ├── models.py
│   ├── preprocessing.py
│   ├── splits.py
│   ├── train.py
│   └── utils.py
└── tests/
```

## Data Flow

The current pipeline follows this sequence:

1. Raw TCGA expression data and clinical data are read from `data/raw/stad_tcga/`.
2. `scripts/prepare_data.py` builds a tabular survival dataset.
3. The processed CSV is loaded and cleaned.
4. `PATIENT_ID`, `time`, and `event` are treated as labels/meta columns.
5. The remaining columns are treated as numeric gene-expression features.
6. Missing or invalid feature values are coerced and filled with `0.0`.
7. The training split is used to choose the top-variance genes.
8. Features are standardized using training-set mean and standard deviation.
9. A linear Cox risk model is trained and evaluated.

## Survival Labels

The processed dataset uses:

- `time`: overall survival time from `OS_MONTHS`
- `event`: `1` if `OS_STATUS` contains `DECEASED`, otherwise `0`

These labels are created in [`scripts/prepare_data.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/scripts/prepare_data.py).

## Requirements

The current codebase expects:

- Python 3.9+
- `numpy`
- `pandas`
- `PyYAML`
- `pytest` for tests

If you want to create an environment manually, a minimal install looks like:

```bash
python3 -m pip install numpy pandas pyyaml pytest
```

## Quick Start

### 1. Prepare the dataset

If the processed CSV does not exist yet, build it from the raw TCGA files:

```bash
python3 scripts/prepare_data.py
```

This writes:

```text
data/processed/tcga_stad_survival_dataset.csv
```

### 2. Train the baseline model

```bash
python3 scripts/run_train.py
```

This uses [`configs/base.yaml`](/Users/darwin/projects/tcga-clinical-outcome-prediction/configs/base.yaml) and writes:

- `results/checkpoints/linear_cox_model.npz`
- `results/logs/train_history.csv`
- `results/tables/metrics_summary.json`

### 3. Evaluate the saved checkpoint

```bash
python3 scripts/run_eval.py
```

This reloads the saved checkpoint and reports the test-set `c-index`.

### 4. Inspect a small feature-count ablation

```bash
python3 scripts/run_ablation.py
```

This currently prints how many features are retained for a few `top_k` settings.

## Configuration

The main config file is [`configs/base.yaml`](/Users/darwin/projects/tcga-clinical-outcome-prediction/configs/base.yaml).

Current configurable sections:

- `seed`: random seed used for dataset splitting and model initialization
- `data.path`: path to the processed CSV
- `preprocessing.variance_top_k`: number of highest-variance features to keep
- `preprocessing.standardize`: whether to z-score features
- `split.train_size`, `split.val_size`, `split.test_size`: dataset split proportions
- `model.type`: currently only `linear` is supported
- `train.learning_rate`: optimizer step size
- `train.epochs`: number of training epochs
- `train.l2`: weight decay term
- `train.verbose`: whether to print progress during training
- `output.*`: output directories for checkpoints, logs, and summary tables

## Core Modules

- [`src/dataset.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/dataset.py): loading, cleaning, and structuring the processed survival dataset
- [`src/preprocessing.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/preprocessing.py): standardization and top-variance feature selection
- [`src/splits.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/splits.py): train/validation/test splitting
- [`src/models.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/models.py): linear Cox-style risk model
- [`src/losses.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/losses.py): Cox partial log-likelihood
- [`src/metrics.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/metrics.py): concordance index
- [`src/train.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/train.py): end-to-end training pipeline
- [`src/evaluate.py`](/Users/darwin/projects/tcga-clinical-outcome-prediction/src/evaluate.py): model evaluation helpers

## Tests

Run the test suite with:

```bash
python3 -m pytest
```

The current tests cover:

- split correctness
- concordance index behavior
- model forward-pass output shape

## Notes And Limitations

- The current model is a baseline, not a state-of-the-art survival model.
- The optimization loop is intentionally simple and meant as a scaffold for future work.
- Some raw clinical rows contain non-numeric survival values; these are coerced and dropped during dataset loading.
- Features that cannot be interpreted numerically are converted and filled with `0.0`.
- The current evaluation is a single random split, not repeated cross-validation.
- The current repo structure is ready for expansion to PyTorch or richer experiment management later.

## Suggested Next Steps

Good next upgrades for this repository would be:

- replace the linear model with a PyTorch MLP-based Cox model
- add early stopping on validation `c-index`
- add k-fold cross-validation
- add risk-group survival plots
- add richer experiment logging and reproducible config-driven runs
