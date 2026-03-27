from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .constants import DEFAULT_DATA_PATH, EVENT_COLUMN, ID_COLUMN, TARGET_COLUMNS, TIME_COLUMN


@dataclass
class SurvivalDataset:
    patient_ids: np.ndarray
    feature_names: list[str]
    x: np.ndarray
    time: np.ndarray
    event: np.ndarray

    def subset(self, indices: np.ndarray) -> "SurvivalDataset":
        return SurvivalDataset(
            patient_ids=self.patient_ids[indices],
            feature_names=self.feature_names,
            x=self.x[indices],
            time=self.time[indices],
            event=self.event[indices],
        )

    @property
    def n_samples(self) -> int:
        return int(self.x.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.x.shape[1])


def load_survival_dataframe(path: str | Path | None = None) -> pd.DataFrame:
    data_path = Path(path) if path else DEFAULT_DATA_PATH
    df = pd.read_csv(data_path, low_memory=False)
    df[TIME_COLUMN] = pd.to_numeric(df[TIME_COLUMN], errors="coerce")
    df[EVENT_COLUMN] = pd.to_numeric(df[EVENT_COLUMN], errors="coerce")
    df = df.dropna(subset=[TIME_COLUMN, EVENT_COLUMN, ID_COLUMN]).copy()
    df[EVENT_COLUMN] = df[EVENT_COLUMN].astype(int)

    feature_columns = [column for column in df.columns if column not in TARGET_COLUMNS]
    df[feature_columns] = df[feature_columns].apply(pd.to_numeric, errors="coerce")
    df[feature_columns] = df[feature_columns].replace([np.inf, -np.inf], np.nan)
    df = df.dropna(axis=1, how="all")

    feature_columns = [column for column in df.columns if column not in TARGET_COLUMNS]
    df[feature_columns] = df[feature_columns].fillna(0.0)
    return df


def dataframe_to_dataset(df: pd.DataFrame) -> SurvivalDataset:
    feature_names = [column for column in df.columns if column not in TARGET_COLUMNS]
    return SurvivalDataset(
        patient_ids=df[ID_COLUMN].astype(str).to_numpy(),
        feature_names=feature_names,
        x=df[feature_names].to_numpy(dtype=float),
        time=df[TIME_COLUMN].to_numpy(dtype=float),
        event=df[EVENT_COLUMN].to_numpy(dtype=int),
    )


def load_survival_dataset(path: str | Path | None = None) -> SurvivalDataset:
    return dataframe_to_dataset(load_survival_dataframe(path))
