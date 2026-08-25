from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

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


def prepare_transformer_data(ticker: str, scenario: str):
    frame = pd.read_parquet(DATA_PATH)
    frame = frame[frame["ticker"] == ticker].copy()
    sentiment = load_sentiment_data(ticker)
    frame = calculate_alpha_features(frame, sentiment, ticker)
    frame = frame.dropna(subset=["return_T1_to_T2"]).copy()
    frame["label"] = (frame["return_T1_to_T2"] >= 0.01).astype(int)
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
    target = {"return_T1_to_T2", "label"}
    numeric_features = [
        c for c in features
        if c not in target and pd.api.types.is_numeric_dtype(train[c])
    ]

    medians = train[numeric_features].median().fillna(0.0)
    for split in (train, val, test):
        split[numeric_features] = split[numeric_features].fillna(medians).clip(-1e10, 1e10)
        split.dropna(subset=["label"], inplace=True)
    return train, val, test, numeric_features


def calculate_metrics(actual: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    actual = np.asarray(actual).reshape(-1)
    probabilities = np.asarray(probabilities).reshape(-1)
    pred = (probabilities >= 0.5).astype(np.int64)
    # print("Actual:", np.unique(actual, return_counts=True))
    # print("Predicted:", np.unique(pred, return_counts=True))
    # print("Probability range:", pred.min(), pred.max())
    auc = roc_auc_score(actual, probabilities) if np.unique(actual).size == 2 else np.nan
    metric = {
        "auc": auc,
        "accuracy": accuracy_score(actual, pred),
        "precision": precision_score(actual, pred, zero_division=0),
        "recall": recall_score(actual, pred, zero_division=0),
        "f1": f1_score(actual, pred, zero_division=0),
    }
    return metric


def main():
    ticker_list = [
        "ABB", 
        "TCB", 
        "EIB", 
        "SGB", 
        "SHB", 
        "VCB", 
        "ACB", 
        "BID", 
        "CTG",
        "HDB", 
        "MBB", 
        "SSB", 
        "LPB", 
        "BAB", 
        "VPB", 
        "NAB", 
        "TPB", 
        "BVB",
        "STB",     
        "PGB", 
        # "NCB", #no label
        "VIB", 
        "KLB", 
        "OCB", 
        "MSB", 
        "VBB",
    ]
    scenario = "sentiment_with_alpha"
    seq_len = 5
    epochs = 100
    batch_size = 64

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    TICKER_RESULT_DIR.mkdir(parents=True, exist_ok=True)
    if RESULT_PATH.exists():
        all_results = pd.read_csv(RESULT_PATH).to_dict("records")
    else:
        all_results = []

    for ticker in ticker_list:
        print(f"\n[INFO] Training Transformer for {ticker} ({scenario})")
        try:
            train, val, test, features = prepare_transformer_data(ticker, scenario)
            _, predictions, actual, best_loss, _, _ = TransformerTrain(
                train,
                val,
                test,
                feature_columns=features,
                s_len=seq_len,
                epochs=epochs,
                batch_size=batch_size,
                target_column="label",
            )
            metrics = calculate_metrics(actual, predictions)
            ticker_result = {
                "ticker": ticker,
                "scenario": scenario,
                "target": "label",
                "n_features": len(features),
                "n_train": len(train),
                "n_val": len(val),
                "n_test": len(test),
                "seq_len": seq_len,
                # "best_val_loss_scaled": best_loss,
                **metrics,
                # "status": "success",
                # "error": "",
            }
            print(
                f"[INFO] {ticker}: AUC={metrics['auc']:.6f}, "
                f"accuracy={metrics['accuracy']:.6f}, F1={metrics['f1']:.6f}"
            )
        except Exception as exc:
            print(f"[ERROR] {ticker}: {exc}")
            ticker_result = {
                "ticker": ticker,
                "scenario": scenario,
                "target": "label",
                # "status": "failed",
                # "error": str(exc),
            }

        all_results.append(ticker_result)

        # Save one metrics CSV per ticker and refresh the combined CSV. This
        # also preserves completed results if a later training run is stopped.
        ticker_result_path = TICKER_RESULT_DIR / f"{ticker}_transformer_metrics.csv"
        pd.DataFrame([ticker_result]).to_csv(ticker_result_path, index=False)
        pd.DataFrame(all_results).to_csv(RESULT_PATH, index=False)
        print(f"[INFO] Ticker metrics saved to: {ticker_result_path}")

    results_df = pd.DataFrame(all_results)
    print(f"\n[INFO] Metrics for all tickers saved to: {RESULT_PATH}")
    return results_df


if __name__ == "__main__":
    main()
