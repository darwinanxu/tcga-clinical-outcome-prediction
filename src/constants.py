from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs/base.yaml"
DEFAULT_DATA_PATH = PROJECT_ROOT / "data/processed/tcga_stad_survival_dataset.csv"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_CHECKPOINT_DIR = DEFAULT_RESULTS_DIR / "checkpoints"
DEFAULT_LOG_DIR = DEFAULT_RESULTS_DIR / "logs"
DEFAULT_TABLE_DIR = DEFAULT_RESULTS_DIR / "tables"

ID_COLUMN = "PATIENT_ID"
TIME_COLUMN = "time"
EVENT_COLUMN = "event"
TARGET_COLUMNS = [ID_COLUMN, TIME_COLUMN, EVENT_COLUMN]
