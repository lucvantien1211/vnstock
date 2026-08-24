from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset


TARGET_COLUMN = "return_T1_to_T2"


def _time_features(dates: pd.Series) -> np.ndarray:
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    return np.column_stack((dates.month, dates.dayofweek, dates.day)).astype(np.int64)


def create_sequences(
    frame: pd.DataFrame,
    feature_columns: list[str],
    seq_len: int,
    target_column: str = TARGET_COLUMN,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create chronological windows without crossing the supplied split."""
    if seq_len < 1:
        raise ValueError("seq_len must be at least 1")
    if len(frame) < seq_len:
        return (
            np.empty((0, seq_len, len(feature_columns)), dtype=np.float32),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, seq_len, 3), dtype=np.int64),
        )

    ordered = frame.sort_values("time").reset_index(drop=True)
    features = ordered[feature_columns].to_numpy(dtype=np.float32)
    targets = ordered[target_column].to_numpy(dtype=np.float32)
    time_marks = _time_features(ordered["time"])

    values, labels, marks = [], [], []
    for end in range(seq_len - 1, len(ordered)):
        start = end - seq_len + 1
        values.append(features[start : end + 1])
        labels.append([targets[end]])
        marks.append(time_marks[start : end + 1])

    return np.asarray(values), np.asarray(labels), np.asarray(marks)


class AmaData(Dataset):
    """Return tensors in the layout expected by the unchanged model."""

    def __init__(
        self,
        values: np.ndarray,
        labels: np.ndarray,
        time_marks: np.ndarray,
        x_scaler: MinMaxScaler,
        y_scaler: MinMaxScaler,
    ) -> None:
        n_samples, seq_len, n_features = values.shape
        scaled_x = x_scaler.transform(values.reshape(-1, n_features)).reshape(
            n_samples, seq_len, n_features
        )
        scaled_y = y_scaler.transform(labels)

        self.values = torch.as_tensor(scaled_x, dtype=torch.float32).permute(0, 2, 1)
        self.labels = torch.as_tensor(scaled_y, dtype=torch.float32).unsqueeze(-1)
        self.time_marks = torch.as_tensor(time_marks, dtype=torch.long).permute(0, 2, 1)

    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, idx: int):
        # The current TransformerModel keeps this four-argument interface even
        # though its encoder implementation only consumes x directly.
        return self.values[idx], self.labels[idx], self.time_marks[idx], self.time_marks[idx]


def build_datasets(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_columns: list[str],
    seq_len: int,
    target_column: str = TARGET_COLUMN,
):
    """Fit scalers on train only and build all three chronological splits."""
    x_scaler = MinMaxScaler()
    y_scaler = MinMaxScaler()
    x_scaler.fit(train_frame[feature_columns].to_numpy(dtype=np.float32))
    y_scaler.fit(train_frame[[target_column]].to_numpy(dtype=np.float32))

    datasets = []
    for frame in (train_frame, val_frame, test_frame):
        values, labels, marks = create_sequences(
            frame, feature_columns, seq_len, target_column
        )
        datasets.append(AmaData(values, labels, marks, x_scaler, y_scaler))

    return (*datasets, x_scaler, y_scaler)
