import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.run_alpha_experiment import (
    PARAMS,
    RETURN_COLS,
    calculate_alpha_features,
    load_sentiment_data,
    select_features,
    split_dataset,
)
from training import TransformerTrain

DATA_PATH = PROJECT_ROOT / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
RESULT_PATH = PROJECT_ROOT / "experiment" / "transformer" / "transformer_metrics.csv"
TICKER_RESULT_DIR = PROJECT_ROOT / "experiment" / "transformer" / "ticker_metrics"
LOSS_PLOT_DIR = PROJECT_ROOT / "experiment" / "transformer" / "loss_plots"


def prepare_transformer_data(ticker: str, scenario: str):
    frame = pd.read_parquet(DATA_PATH)
    frame = frame[frame["ticker"] == ticker].copy()
    frame["time"] = pd.to_datetime(frame["time"])
    frame = frame.sort_values("time")
    next_close = frame["close"].shift(-1)
    frame["label"] = next_close - frame["close"]
    frame = frame.dropna(subset=["label"])
    sentiment = load_sentiment_data(ticker)
    frame = calculate_alpha_features(frame, sentiment, ticker)
    train, val, test = split_dataset(frame, purpose="train_val_test")
    features = select_features(
        train,
        base_cols=PARAMS["base_columns"],
        return_cols=RETURN_COLS,
        fs_params=PARAMS["feature_selection_params"]["T2"],
        iv_filter=False,
        use_sentiment=scenario != "baseline",
        use_alpha=scenario == "sentiment_with_alpha",
    )

    train = train.copy().replace([np.inf, -np.inf], np.nan)
    val = val.copy().replace([np.inf, -np.inf], np.nan)
    test = test.copy().replace([np.inf, -np.inf], np.nan)
    numeric_features = [c for c in features if pd.api.types.is_numeric_dtype(train[c])]
    medians = train[numeric_features].median().fillna(0.0)
    for split in (train, val, test):
        split[numeric_features] = split[numeric_features].fillna(medians).clip(-1e10, 1e10)
        split.dropna(subset=["label"], inplace=True)
    return train, val, test, numeric_features


def calculate_metrics(pred, curr_close: np.ndarray, y_close_change: np.ndarray) -> dict[str, float]:
    pred = np.asarray(pred, dtype=float).reshape(-1)
    curr_close = np.asarray(curr_close, dtype=float).reshape(-1)
    y_close_change = np.asarray(y_close_change, dtype=float).reshape(-1)
    actual_close = curr_close + y_close_change
    pred_close = curr_close + pred
    mse = mean_squared_error(actual_close, pred_close)
    smape_denominator = np.abs(pred_close) + np.abs(actual_close)
    return {
        "mae": mean_absolute_error(actual_close, pred_close),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": r2_score(actual_close, pred_close),
        "mape": mean_absolute_percentage_error(actual_close, pred_close),
        "smape": np.mean(np.divide(2 * np.abs(pred_close - actual_close),smape_denominator,out=np.zeros_like(smape_denominator),where=smape_denominator != 0)),}


def save_loss_plot(loss_history: dict[str, list[float]], out_path: Path, title: str) -> None:
    epochs = np.arange(1, len(loss_history["train_loss"]) + 1)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(epochs, loss_history["train_loss"], label="Train loss")
    ax.plot(epochs, loss_history["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def main():
    ticker_list = [
        "ABB","TCB", "EIB", "SGB","SHB",
        "VCB", "ACB", "BID", "CTG","HDB", 
        "MBB", "SSB", "LPB", "BAB", "VPB",
        "NAB", "TPB", "BVB", "STB", "PGB", 
        "NCB", "VIB", "KLB", "OCB", "MSB", "VBB",
    ]
    scenario = "sentiment_with_alpha"
    seq_len = 5
    epochs = 100
    batch_size = 64

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TICKER_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    LOSS_PLOT_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []

    for ticker in ticker_list:
        print(f"\n[INFO] Training Transformer for {ticker} ({scenario})")
        try:
            train, val, test, features = prepare_transformer_data(ticker, scenario)
            _, predictions, actual, best_loss, loss_history = TransformerTrain(
                train,
                val,
                test,
                feature_columns=features,
                s_len=seq_len,
                epochs=epochs,
                batch_size=batch_size,
                target_column="label",
                return_loss_history=True,
            )
            loss_plot_path = LOSS_PLOT_DIR / f"{ticker}_{scenario}_train_val_loss.png"
            save_loss_plot(
                loss_history,
                loss_plot_path,
                f"{ticker} - {scenario} Train vs Validation Loss",
            )
            curr_close = test.sort_values("time")["close"].iloc[seq_len - 1 :].to_numpy()
            metrics = calculate_metrics(predictions, curr_close, actual)
            ticker_result = {
                "ticker": ticker,
                "scenario": scenario,
                "target": "close_change",
                "predictions": predictions,
                "n_features": len(features),
                "n_train": len(train),
                "n_val": len(val),
                "n_test": len(test),
                "seq_len": seq_len,
                "best_val_loss": best_loss,
                "loss_plot": str(loss_plot_path),
                **metrics,
            }
            print(
                f"[INFO] {ticker}: RMSE={metrics['rmse']:.6f}, "
                f"MAE={metrics['mae']:.6f}, R2={metrics['r2']:.6f}"
            )
            print(f"[INFO] Loss plot saved to: {loss_plot_path}")
        except Exception as exc:
            print(f"[ERROR] {ticker}: {exc}")
            ticker_result = {
                "ticker": ticker,
                "scenario": scenario,
                "predictions": None,
            }

        all_results.append(ticker_result)

        ticker_result_path = TICKER_RESULT_DIR / f"{ticker}_transformer_metrics.csv"
        pd.DataFrame([ticker_result]).to_csv(ticker_result_path, index=False)
        pd.DataFrame(all_results).to_csv(RESULT_PATH, index=False)
        print(f"[INFO] Ticker metrics saved to: {ticker_result_path}")

    results_df = pd.DataFrame(all_results)
    print(f"\n[INFO] Metrics for all tickers saved to: {RESULT_PATH}")
    return results_df


if __name__ == "__main__":
    main()
