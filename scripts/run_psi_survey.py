import os
import sys
import re
import argparse
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)

from matplotlib import ticker
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import PredefinedSplit

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from modules.apply_alphas import apply_alphas_company
from modules.utils import load_yaml

SENTIMENT_DATA_DIR = Path(PROJECT_ROOT) / "stock_data" / "processed" / "sentiment_data"
DEFAULT_OUTPUT_DIR = Path(PROJECT_ROOT) / "experiment" / "LLM_generated_alphas" / "psi_results"
DEFAULT_DATA_PATH = Path(PROJECT_ROOT) / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
SENTIMENT_FEATURES = [
    "content_sent_pos",
    "content_sent_neg",
    "title_sent_pos",
    "title_sent_neg",
    "content_sent_pos_disc",
    "content_sent_neg_disc",
    "title_sent_pos_disc",
    "title_sent_neg_disc"
]
PARAMS = load_yaml(Path(PROJECT_ROOT) / "config" / "params.yaml")
periods_start_end = (
    (0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (2, 9), (2, 15), (2, 30), (2, 90)
)
RETURN_COLS = [f"return_T{start}_to_T{end}" for start, end in periods_start_end]
TICKER_LIST = [
        "ABB", "TCB", "EIB", "SGB", "SHB", "VCB",
        "ACB", "BID", "CTG", "HDB", "MBB", "SSB",
        "LPB", "BAB", "VPB", "NAB", "TPB", "BVB",
        "STB", "PGB", "NCB", "VIB",
        "KLB", "OCB", "MSB", "VBB",
]


def parse_args():
    parser = argparse.ArgumentParser(description="PSI survey train vs validation theo ticker")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.25,
        help="Ngưỡng PSI để đếm feature vượt threshold, ví dụ 0.2",
    )
    parser.add_argument(
        "--bins",
        type=int,
        default=10,
        help="Số bins để tính PSI (default: 10)",
    )
    
    return parser.parse_args()


def load_sentiment_data(ticker):
    sentiment_file = SENTIMENT_DATA_DIR / f"{ticker}_sentiment_features.csv"
    if not sentiment_file.exists():
        print(f"Sentiment file for {ticker} not found.")
        return None
    else:
        sentiment_df =  pd.read_csv(sentiment_file)
        sentiment_df["time"] = pd.to_datetime(sentiment_df["time"])
        
        sentiment_df = sentiment_df[["time"] + SENTIMENT_FEATURES]
        
        return sentiment_df
    
    
def calculate_alpha_features(og_df, sentiment_df, ticker):
    final_df = pd.merge(og_df, sentiment_df, on="time", how="left")
    final_df = apply_alphas_company(final_df, ticker)
    return final_df


def has_window_gt_30(feature_name):
    # The number in alpha_31 is an identifier, not a rolling-window length.
    if str(feature_name).lower().startswith("alpha_"):
        return False

    # ---- Quarter (Q) ----
    # 1Q ≈ 63 days
    for q in re.findall(r'(\d+)Q', feature_name):
        if int(q) * 63 > 30:
            return True

    # ---- Day-based windows ----
    # 60D, 30D, ...
    for d in re.findall(r'(\d+)D', feature_name):
        if int(d) > 30:
            return True

    # ---- Pure numeric rolling (ewm, std, ratio, ...)
    # Tránh bắt nhầm số trong tên cổ phiếu bằng cách
    # chỉ bắt số đứng sau "_" hoặc "-"
    for n in re.findall(r'[_-](\d+)', feature_name):
        if int(n) > 30:
            return True

    return False


def split_dataset(df):
    test_split_date = pd.to_datetime("2025-07-01")
    df["time"] = pd.to_datetime(df["time"])
    train_val_df = df[df["time"] < test_split_date]
    test_df = df[df["time"] >= test_split_date]

    total_samples = len(df)
    n_train_val = len(train_val_df)
    n_test = len(test_df)
    assert n_test == total_samples - n_train_val
    print(f"Number of samples for Train + Valid: {n_train_val} (~{n_train_val/total_samples:.2f})")
    print(f"Number of samples for Test: {n_test} (~{n_test/total_samples:.2f})")

    last_date = train_val_df["time"].max()
    '''val_period_days = 30
    validation_split_date = estimate_next_day(last_date, -val_period_days)[0]
    validation_split_date = pd.to_datetime(validation_split_date)'''
    validation_split_date = pd.to_datetime("2025-02-01")
    validation_end = pd.to_datetime("2025-06-01")
    train_start = pd.to_datetime("2022-05-01")
    train_end = pd.to_datetime("2024-12-31")

    train_df = train_val_df[train_val_df["time"] < validation_split_date]
    val_df = train_val_df[train_val_df["time"] >= validation_split_date]

    if train_start is not None:
        train_df = train_df[train_df["time"] >= train_start]
        
    if train_end is not None:
        train_df = train_df[train_df["time"] <= train_end]

    if validation_end is not None:
        val_df = val_df[val_df["time"] <= validation_end]


    print(f"Train data from {train_df['time'].min()} to {train_df['time'].max()}, total samples: {len(train_df)}")
    print(f"Validation data from {val_df['time'].min()} to {val_df['time'].max()}, total samples: {len(val_df)}")
    print(f"Test data from {test_df['time'].min()} to {test_df['time'].max()}, total samples: {len(test_df)}")
    
    return train_df, val_df, test_df


def calculate_psi(expected, actual, bins=10):

    expected = np.array(expected)
    actual = np.array(actual)

    # Remove nan
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    # Define bins using quantiles from expected (train)
    quantiles = np.linspace(0, 1, bins + 1)
    bin_edges = np.quantile(expected, quantiles)

    # Avoid duplicate bin edges
    bin_edges = np.unique(bin_edges)

    # Histogram counts
    expected_counts, _ = np.histogram(expected, bins=bin_edges)
    actual_counts, _ = np.histogram(actual, bins=bin_edges)

    # Convert to proportions
    expected_perc = expected_counts / len(expected)
    actual_perc = actual_counts / len(actual)

    # Avoid division by zero
    expected_perc = np.where(expected_perc == 0, 1e-6, expected_perc)
    actual_perc = np.where(actual_perc == 0, 1e-6, actual_perc)

    # PSI calculation
    psi = np.sum((expected_perc - actual_perc) * np.log(expected_perc / actual_perc))

    return psi


def calculate_psi_dataframe(train_df, other_df, bins=10):

    psi_dict = {}

    for col in train_df.columns:

        psi_value = calculate_psi(
            train_df[col],
            other_df[col],
            bins=bins
        )

        psi_dict[col] = psi_value

    psi_df = pd.DataFrame.from_dict(
        psi_dict,
        orient="index",
        columns=["PSI"]
    ).sort_values("PSI", ascending=False)

    return psi_df


def get_feature_columns(df):
    base_cols = PARAMS["base_columns"]
    all_features = [f for f in df.columns.to_list() if f not in RETURN_COLS]
    gt_30_features = [f for f in all_features if has_window_gt_30(f)]
    cols_to_drop = [
        base_cols['ticker_col'],
        base_cols['date_col'],
        base_cols['label_col'],
    ] + RETURN_COLS + base_cols.get('other_base_cols', []) \
        + gt_30_features
    feature_cols = [f for f in df.columns if f not in cols_to_drop]
    sentiment_features = [f for f in feature_cols if f in SENTIMENT_FEATURES]
    alpha_features = [f for f in feature_cols if f.startswith("alpha_") or "alpha" in f.lower()]
    print(f"Total features: {len(feature_cols)}")
    print(f"Sentiment features: {len(sentiment_features)}")
    print(f"Alpha features: {len(alpha_features)}")

    return feature_cols


def summarize_threshold(psi_df, threshold):
    total = len(psi_df)
    over_df = psi_df[psi_df["PSI"] > threshold].copy()
    over_features = over_df.index.to_list()
    over_sentiment_features = [f for f in over_features if f in SENTIMENT_FEATURES]
    over_alpha_features = [f for f in over_features if f.startswith("alpha_") or "alpha" in f.lower()]
    n_over = len(over_df)
    
    stats = {
        "total_features": total,
        "over_threshold": n_over,
        "pct_over_total": n_over / total * 100,
        "over_sentiment_features": over_sentiment_features,
        "over_alpha_features": over_alpha_features,
    }

    return stats


def format_ticker_report(ticker, stats, psi_df, threshold):
    lines = []
    lines.append("=" * 100)
    lines.append(f"TICKER: {ticker}")
    lines.append(f"Threshold: {threshold}")
    lines.append(f"Total features evaluated: {stats['total_features']}")
    lines.append(
        f"Features PSI > threshold: {stats['over_threshold']} ~ ({stats['pct_over_total']:.2f}%)"
    )
    lines.append(
        f"Sentiment features over threshold: {len(stats['over_sentiment_features'])} - {stats['over_sentiment_features']}"
    )
    lines.append(
        f"Alpha features over threshold: {len(stats['over_alpha_features'])} - {stats['over_alpha_features']}"
    )
    
    return lines


def run_psi_survey(tickers, output_dir, threshold=0.25, bins=10):
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    if not DEFAULT_DATA_PATH.exists():
        print(f"Original data file not found at {DEFAULT_DATA_PATH}. Please check the path.")
        return None
    og_df = pd.read_parquet(DEFAULT_DATA_PATH)
    
    all_lines = []
    all_lines.append("PSI TRAIN VS VALIDATION REPORT")
    all_lines.append(f"Generated at: {datetime.now().isoformat()}")
    all_lines.append(f"Original Data path: {DEFAULT_DATA_PATH}")
    all_lines.append(f"Threshold: {threshold}")
    all_lines.append(f"Bins: {bins}")
    all_lines.append(f"Tickers: {', '.join(tickers)}")
    all_lines.append("")
    
    n_success_tickers = 0
    
    for ticker in tickers:
        print(f"\n[INFO] Running PSI survey for {ticker}")
        sentiment_df = load_sentiment_data(ticker)
        if sentiment_df is None:
            print(f"\n[WARN] Skipping ticker {ticker} due to missing sentiment data.")
            continue

        df_ticker = og_df[og_df["ticker"] == ticker].copy()
        if df_ticker.empty:
            msg = f"\n[WARN] No labeled rows for {ticker}, skip."
            print(msg)
            all_lines.append(msg)
            continue

        try:
            df_feat = calculate_alpha_features(df_ticker, sentiment_df, ticker)
            train_df, val_df, _ = split_dataset(df_feat)

            if train_df.empty or val_df.empty:
                msg = f"[WARN] Empty train or validation split for {ticker}, skip."
                print(msg)
                all_lines.append(msg)
                continue

            feature_cols = get_feature_columns(df_feat)

            train_features = train_df[feature_cols].copy()
            val_features = val_df[feature_cols].copy()

            psi_df = calculate_psi_dataframe(train_features, val_features, bins=bins)
            stats = summarize_threshold(psi_df, threshold)

            report_lines = format_ticker_report(
                ticker=ticker,
                stats=stats,
                psi_df=psi_df,
                threshold=threshold
            )

            for line in report_lines:
                print(line)

            all_lines.extend(report_lines)
            all_lines.append("")
            n_success_tickers += 1

        except Exception as e:
            msg = f"[ERROR] Failed ticker {ticker}: {e}"
            print(msg)
            all_lines.append(msg)
            
    all_lines.append("")
    all_lines.append(f"Total tickers processed successfully: {n_success_tickers}/{len(tickers)}")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    threshold_str = str(threshold).replace(".", "p")
    out_txt = output_dir / f"psi_train_vs_val_threshold_{threshold_str}_{ts}.txt"

    with open(out_txt, "w", encoding="utf-8") as f:
        f.write("\n".join(all_lines))

    print("\n[INFO] Done.")
    print(f"\n[INFO] TXT report saved at: {out_txt}")
    
    
if __name__ == "__main__":
    args = parse_args()
    run_psi_survey(
        tickers=TICKER_LIST,
        output_dir=DEFAULT_OUTPUT_DIR,
        threshold=args.threshold,
        bins=args.bins
    )
