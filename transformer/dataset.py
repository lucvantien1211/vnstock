from __future__ import annotations

import numpy as np
import pandas as pd
import torch
# from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset

def _time_features(dates: pd.Series) -> np.ndarray:
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    return np.column_stack((dates.month, dates.dayofweek, dates.day)).astype(np.int64)


def create_sequences(
    frame: pd.DataFrame,
    feature_columns: list[str],
    seq_len: int,
    target_column: str = "label",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:


    if len(frame) < seq_len:
        return (
            np.empty((0, seq_len, len(feature_columns)),dtype=np.float32,),
            np.empty((0, 1), dtype=np.float32),
            np.empty((0, seq_len, 3), dtype=np.int64),
        )

    ordered = frame.sort_values("time").reset_index(drop=True)
    features = ordered[feature_columns].to_numpy(dtype=np.float32)
    targets = ordered[target_column].to_numpy(dtype=np.float32)
    time_marks = _time_features(ordered["time"])

    values = []
    labels = []
    marks = []

    for end in range(seq_len - 1,len(ordered)):
        start = end - seq_len + 1
        values.append(features[start:end + 1])
        labels.append([targets[end]])
        marks.append(time_marks[start:end + 1])

    return (
        np.asarray(values, dtype=np.float32),
        np.asarray(labels, dtype=np.float32),
        np.asarray(marks, dtype=np.int64),
    )


class AmaData(Dataset):
    def __init__(self, values: np.ndarray, labels: np.ndarray,time_marks: np.ndarray,) -> None:

        self.values = torch.as_tensor(values,dtype=torch.float32,).permute(0, 2, 1)
        self.labels = torch.as_tensor(labels,dtype=torch.float32,).unsqueeze(-1)
        self.time_marks = torch.as_tensor(time_marks,dtype=torch.long,).permute(0, 2, 1)
    def __len__(self) -> int:
        return len(self.values)

    def __getitem__(self, idx: int):
        return (self.values[idx],self.labels[idx],self.time_marks[idx],self.time_marks[idx])


def build_datasets(
    train_frame: pd.DataFrame,
    val_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    feature_columns: list[str],
    seq_len: int,
    target_column: str = "close",
):

    datasets = []

    for frame in (train_frame,val_frame,test_frame,):
        values, labels, marks = create_sequences(frame=frame,feature_columns=feature_columns,seq_len=seq_len,target_column=target_column)
        datasets.append(AmaData(values,labels,marks))

    train_dataset, val_dataset, test_dataset = datasets

    return train_dataset, val_dataset, test_dataset