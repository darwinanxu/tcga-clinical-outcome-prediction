from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import DEFAULT_CONFIG_PATH
from src.train import train_pipeline


if __name__ == "__main__":
    summary = train_pipeline(DEFAULT_CONFIG_PATH)
    print(summary["metrics"])
