"""Training loop for the existing TransformerModel architecture."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from dataset import TARGET_COLUMN, build_datasets
from model import TransformerModel


def TransformerTrain(
    train_data,
    val_data,
    test_data,
    feature_columns,
    s_len=5,
    batch_size=64,
    lr=5e-5,
    epochs=100,
    target_column=TARGET_COLUMN,
    device=None,
):
    """Train on the LightGBM-aligned splits and evaluate on the test split."""
    train_set, val_set, test_set, x_scaler, y_scaler = build_datasets(
        train_data, val_data, test_data, feature_columns, s_len, target_column
    )
    if min(len(train_set), len(val_set), len(test_set)) == 0:
        raise ValueError(f"Each split needs at least {s_len} rows to form a sequence")

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

    # Keep the original Transformer architecture and its architecture settings.
    model = TransformerModel(
        num_features=len(feature_columns),
        seq_len=s_len,
        d_model=64,
        nhead=4,
        num_layers=2,
        output_size=1,
    ).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    def evaluate(loader, collect=False):
        model.eval()
        total_loss = 0.0
        predictions, actual = [], []
        with torch.no_grad():
            for x, y, xt, yt in loader:
                x, y, xt, yt = (tensor.to(device) for tensor in (x, y, xt, yt))
                logits = model(x, xt, y, yt)
                loss = criterion(logits, y)
                total_loss += loss.item() * len(x)
                if collect:
                    predictions.append(logits.cpu().numpy().reshape(-1, 1))
                    actual.append(y.cpu().numpy().reshape(-1, 1))
        mean_loss = total_loss / len(loader.dataset)
        if not collect:
            return mean_loss
        pred = y_scaler.inverse_transform(np.concatenate(predictions))
        truth = y_scaler.inverse_transform(np.concatenate(actual))
        return mean_loss, pred, truth

    best_loss = float("inf")
    best_state = None
    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        for x, y, xt, yt in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False):
            x, y, xt, yt = (tensor.to(device) for tensor in (x, y, xt, yt))
            optimizer.zero_grad()
            logits = model(x, xt, y, yt)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(x)

        train_loss = total_loss / len(train_loader.dataset)
        val_loss = evaluate(val_loader)
        print(f"Epoch {epoch + 1:3d} | Train MSE {train_loss:.6f} | Val MSE {val_loss:.6f}")
        if val_loss < best_loss:
            best_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    _, predictions, actual = evaluate(test_loader, collect=True)
    return model, predictions, actual, best_loss, x_scaler, y_scaler
