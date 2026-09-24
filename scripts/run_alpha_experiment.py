import os
import sys
import re
from pathlib import Path
from datetime import datetime
import traceback
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")
import lightgbm as lgb

from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score, mean_absolute_percentage_error
)
# from sktime.performance_metrics.forecasting import mean_absolute_percentage_error
from sklearn.preprocessing import QuantileTransformer, StandardScaler, MinMaxScaler
from sklearn.compose import ColumnTransformer
from statsmodels.tsa.stattools import adfuller


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from modules.apply_alphas_v1 import apply_alphas_company
from modules.utils import load_yaml
from modules.filter_relevant_features import calc_iv_return_rel_features


SENTIMENT_DATA_DIR = Path(PROJECT_ROOT) / "stock_data" / "processed" / "sentiment_gen_merge_v1"
DEFAULT_OUTPUT_DIR = Path(PROJECT_ROOT) / "experiment" / "LLM_generated_alphas" / "results_v48_polarity_score"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ALPHA_USE = Path(PROJECT_ROOT) / "experiment" / "LLM_generated_alphas" / "results_v48_polarity_score" / "alphas_importance.csv"
# from generate_alphas import fundamental_cols, classify_feature
TICKER = [
    "ACB", "BID", "CTG", "HDB", "MBB", "SSB", "VCB", "TCB",
    "EIB", "SHB", "ABB", "SGB", "LPB", "BAB", "VPB", "NAB", "NCB",
    "TPB", "BVB", "STB", "PGB", "VIB", "KLB", "OCB", "MSB", "VBB",
]

SENTIMENT_METRICS = [
    # "title_sent_pos",
    # "title_sent_neg",
    # "content_sent_pos",
    # "content_sent_neg",
    "polarity_score",
]

SENTIMENT_FEATURES = [
    f"{metric}_{bank}"
    for bank in TICKER
    for metric in SENTIMENT_METRICS
]
PARAMS = load_yaml(Path(PROJECT_ROOT) / "config" / "params.yaml")
periods_start_end = (
    (0, 1), (1, 2), (2, 3), (2, 4), (2, 5), (2, 9), (2, 15), (2, 30), (2, 90)
)
RETURN_COLS = [f"return_T{start}_to_T{end}" for start, end in periods_start_end]

fundamental_cols = {
    "Debt/Equity",
    "Fixed Asset-To-Equity",
    "Owners' Equity/Charter Capital",
    "Net Profit Margin (%)",
    "ROE (%)",
    "ROA (%)",
    "Financial Leverage",
    "Market Capital (Bn. VND)",
    "Outstanding Share (Mil. Shares)",
    "P/E",
    "P/B",
    "P/S",
    "P/Cash Flow",
    "EPS (VND)",
    "BVPS (VND)",
}
def classify_feature(col):
    if col == "label":
        return "label"
    if col.startswith("return_T"):
        return "future_return"
    if col in ["time", "ticker"]:
        return "identifier"
    if col.startswith("vn30_"):
        if "_ewm_" in col:
            return "market_vn30_ewm"
        if "_pct_" in col:
            return "market_vn30_momentum"
        if "rsi_" in col or "ovn_price_pct_change" in col:
            return "market_vn30_technical"
        return "market_vn30_raw"
    if col.startswith("gold_"):
        if "_pct_" in col:
            return "macro_gold_momentum"
        return "macro_gold_raw"
    if col.endswith(("_pct_1Q", "_pct_2Q", "_pct_4Q")):
        return "fundamental_momentum"
    if col in fundamental_cols:
        return "fundamental_level"
    if "calendar" in col:
        return "calendar"
    if "rsi_" in col or "ovn_price_pct_change" in col:
        return "technical_indicator"
    if col.startswith("close_"):
        if "_mean_ratio_" in col or "_std_ratio_" in col:
            return "price_statistical_ratio"
        if "_mean_" in col or "_std_" in col:
            return "price_statistics"
    if col.startswith("volume_"):
        if "_mean_ratio_" in col or "_std_ratio_" in col:
            return "volume_statistical_ratio"
        if "_mean_" in col or "_std_" in col:
            return "volume_statistics"
    if col.startswith("avg_price_"):
        if "_mean_ratio_" in col or "_std_ratio_" in col:
            return "avg_price_statistical_ratio"
        if "_mean_" in col or "_std_" in col:
            return "avg_price_statistics"
    if "_ewm_" in col:
        return "stock_ewm"
    if "_pct_" in col:
        return "stock_momentum"
    if col in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "avg_price",
    ]:
        return "raw_stock"
    
    return "other"

def load_sentiment_data(ticker):
    sentiment_file = SENTIMENT_DATA_DIR/f"polarity_score.csv"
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
def calculate_alpha_features_no_sent(og_df, sentiment_df, ticker):
    final_df = pd.merge(og_df, sentiment_df, on="time", how="left")
    final_df = apply_alphas_company(final_df, ticker)

    drop_cols = [col for col in sentiment_df.columns if col != "time"]
    final_df.drop(columns=drop_cols, errors="ignore", inplace=True)

    return final_df

def has_window_gt_30(feature_name):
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


def split_dataset(df, purpose="train_val_test"):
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
    
    if purpose == "train_val_test":
        validation_split_date = pd.to_datetime("2025-02-01")
        validation_end = pd.to_datetime("2025-06-01")
        train_start = pd.to_datetime("2022-05-01")
        train_end = pd.to_datetime("2024-12-31")
    
    elif purpose == "psi":
        validation_split_date = pd.to_datetime("2023-12-01")
        validation_end = pd.to_datetime("2025-06-01")
        train_start = pd.to_datetime("2022-05-01")
        train_end = pd.to_datetime("2023-10-31")
        
    else:
        raise ValueError(f"Unknown purpose: {purpose}")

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
    # Convert boolean helpers such as any_pos/any_neg to 0/1 and coerce
    # any unsupported values to NaN before calculating PSI.
    expected = pd.to_numeric(pd.Series(expected), errors="coerce").to_numpy(float)
    actual = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(float)
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if len(expected) == 0 or len(actual) == 0:
        return np.nan

    # Midpoint bins correctly separate boolean and other low-cardinality
    # features; ordinary quantile edges would put both 0 and 1 in one bin.
    unique_expected = np.unique(expected)
    if len(unique_expected) == 1:
        value = unique_expected[0]
        epsilon = max(abs(value) * 1e-9, 1e-9)
        bin_edges = np.array([-np.inf, value - epsilon, value + epsilon, np.inf])
    elif len(unique_expected) <= bins:
        midpoints = (unique_expected[:-1] + unique_expected[1:]) / 2
        bin_edges = np.concatenate(([-np.inf], midpoints, [np.inf]))
    else:
        quantiles = np.linspace(0, 1, bins + 1)[1:-1]
        internal_edges = np.unique(np.quantile(expected, quantiles))
        bin_edges = np.concatenate(([-np.inf], internal_edges, [np.inf]))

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


def calculate_model_output_psi(model, X_train, X_val, bins=10):
    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)
    return calculate_psi(train_predictions, val_predictions, bins=bins)


def select_features(
    df, base_cols, return_cols, fs_params,
    iv_filter=True, use_sentiment=True, use_alpha=True
):
    all_features = [f for f in df.columns.to_list() if f not in return_cols]
    raw_cols = [f for f in df.columns if classify_feature(f) in ["raw_stock", "fundamental_level", "market_vn30_raw", "macro_gold_raw"]]
    gt_30_features = [f for f in all_features if has_window_gt_30(f)]
    selected_cols = raw_cols.copy()
    # cols_to_drop = [
    #     base_cols['ticker_col'],
    #     base_cols['date_col'],
    #     base_cols['label_col'],
    #     "next_close",
    # ] + base_cols.get('other_base_cols', []) \
    #     + gt_30_features
    
    if use_sentiment:
        sentiment_cols = [c for c in df.columns if c in SENTIMENT_FEATURES]
        selected_cols += sentiment_cols
    if use_alpha:
        alpha_cols = [c for c in df.columns if c.startswith("alpha_")]
        selected_cols += alpha_cols
    # if not use_alpha:
    #     alpha_cols = [c for c in df.columns if c.startswith("alpha_") or "alpha" in c.lower()]
    #     cols_to_drop += alpha_cols
        
    # if not use_sentiment:
    #     sentiment_cols = [c for c in df.columns if c in SENTIMENT_FEATURES]
    #     cols_to_drop += sentiment_cols

    selected_cols = list(dict.fromkeys(selected_cols))
    
    # print(f"Dropping columns: {cols_to_drop}")
    # X_train_iv = df.drop(columns=list(dict.fromkeys(cols_to_drop + return_cols)), errors="ignore")
    print(f"Number of original features: {len(selected_cols)}")
    y_train_iv = df["label"]

    iv_threshold = fs_params['iv_threshold']
    if iv_filter:
        print(f"Calculating IV and filtering features with IV > {iv_threshold}...")
        iv_df, t2_rel_features = calc_iv_return_rel_features(df, selected_cols, y_train_iv.name, iv_threshold)
        print(f"Number of Selected features with IV > {iv_threshold}: {len(t2_rel_features)}")
    else:
        t2_rel_features = selected_cols.copy()
        print(f"IV filtering skipped. Using all {len(t2_rel_features)} features.")
    sent_cols = [c for c in t2_rel_features if c in SENTIMENT_FEATURES]
    alpha_cols = [c for c in t2_rel_features if c.startswith("alpha_") or "alpha" in c.lower()]
    
    print(f"Sentiment features: {sent_cols}")
    print(f"Alpha features: {alpha_cols}")
    return t2_rel_features


def psi_filter_features(train_df, other_df, features, threshold=0.25, bins=10):
    train_df= train_df.copy()
    other_df=other_df.copy()
    psi_df = calculate_psi_dataframe(train_df[features], other_df[features], bins=bins)
    selected_features = psi_df[psi_df["PSI"] <= threshold].index.tolist()
    kept_features = [
        "Owners' Equity/Charter Capital",
        "BVPS (VND)",
        "EPS (VND)",
        "Market Capital (Bn. VND)"
    ]
    filter_feature = [f for f in kept_features if f not in selected_features and f in train_df.columns and f in other_df.columns]
    if not filter_feature:
        return train_df, other_df

    qt = QuantileTransformer(
        output_distribution="uniform",
        random_state=42
    )
    train_df.loc[:, filter_feature] = qt.fit_transform(train_df[filter_feature])
    other_df.loc[:, filter_feature] = qt.transform(other_df[filter_feature])
    # train_df[filter_feature] = qt.fit_transform(train_df[filter_feature])   
    # other_df[filter_feature] = qt.transform(other_df[filter_feature])     
    # psi_df = calculate_psi_dataframe(train_df[features], other_df[features], bins=bins)
    # selected_features = psi_df[psi_df["PSI"] <= threshold].index.tolist()
    # selected_features = selected_features + [
    #     f for f in kept_features if f not in selected_features
    #     and f in train_df.columns
    # ]
    # train_df = train_df[selected_features]
    # other_df = other_df[selected_features]
    return train_df, other_df


def get_search_spaces(model_params):
    search_spaces = {}
    for param, details in model_params['search_spaces'].items():
        space_type = details['type']
        args = details.get('args', [])
        kwargs = details.get('kwargs', {})
        if space_type == 'Real':
            search_spaces[param] = Real(*args, **kwargs)
        elif space_type == 'Integer':
            search_spaces[param] = Integer(*args, **kwargs)
        elif space_type == 'Categorical':
            search_spaces[param] = Categorical(*args, **kwargs)

    return search_spaces


def hyperparameter_tuning(hyper_tuning_params, model_params, X_train, y_train, X_val, y_val):
    fit_params = {
        "eval_metric": "mse",
        "callbacks": [
            #lgb.early_stopping(hyper_tuning_params.get("early_stopping_rounds", 20)),
            #lgb.log_evaluation(period=0),
        ]
    }
    lgbm_estimator = lgb.LGBMRegressor(**model_params['base_model_args'])
    
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    cv = PredefinedSplit(test_fold=test_fold)

    search_spaces = get_search_spaces(model_params)
    bayes_search = BayesSearchCV(
        estimator=lgbm_estimator,
        search_spaces=search_spaces,
        n_iter=hyper_tuning_params['n_iter_bayes'],
        cv=cv,
        n_jobs=-1,
        verbose=0,
        scoring="neg_mean_squared_error",
        random_state=model_params['base_model_args'].get('random_state', 42)
    )

    bayes_search.fit(X_train_val, y_train_val, **fit_params)
    best_params = bayes_search.best_params_

    return best_params


def train_final_model(model_params, best_params, X_train, y_train, X_val, y_val):
    model = lgb.LGBMRegressor(**model_params["base_model_args"],**best_params,)
    # model =  lgb.LGBMRegressor()
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_names=["train", "val"],
        eval_metric="mse",
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
    )
    return model


def evaluate_model(model, X, actual_close, curr_close):
    pred = np.asarray(model.predict(X), dtype=float).reshape(-1)
    curr_close = np.asarray(curr_close, dtype=float).reshape(-1)
    actual_close = np.asarray(actual_close, dtype=float).reshape(-1)
    pred_close = curr_close + pred
    mse = mean_squared_error(actual_close, pred_close)
    smape_denominator = np.abs(pred_close) + np.abs(actual_close)
    metrics = {
        "mae": mean_absolute_error(actual_close, pred_close),
        "mse": mse,
        "rmse": np.sqrt(mse),
        "r2": r2_score(actual_close, pred_close),
        "mape": mean_absolute_percentage_error(actual_close, pred_close),
        "smape": np.mean(np.divide(2 * np.abs(pred_close - actual_close),smape_denominator,out=np.zeros_like(smape_denominator),where=smape_denominator != 0,)),
    }
    return metrics, pred_close, actual_close


def save_regression_plot(actual_close, pred_close, out_path: Path, title: str):
    plot_min = min(float(np.min(actual_close)), float(np.min(pred_close)))
    plot_max = max(float(np.max(actual_close)), float(np.max(pred_close)))
    plt.figure(figsize=(8, 6))
    plt.scatter(actual_close, pred_close, alpha=0.5)
    plt.plot([plot_min, plot_max], [plot_min, plot_max], linestyle="--", color="red")
    plt.xlabel("Actual next-session close")
    plt.ylabel("Predicted next-session close")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def save_feature_importance_plot(model, out_path: Path, title: str, top_n: int = 30):
    booster = model.booster_
    importances = booster.feature_importance(importance_type="gain")
    features = booster.feature_name()

    fi_df = (
        pd.DataFrame({"feature": features, "importance_gain": importances})
        .sort_values("importance_gain", ascending=False)
        .head(top_n)
    )

    plt.figure(figsize=(10, max(6, int(top_n * 0.35))))
    plt.barh(fi_df["feature"][::-1], fi_df["importance_gain"][::-1])
    plt.title(title)
    plt.xlabel("Importance (gain)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    

def clean_df(df, continuous_cols):
    # replace inf -> nan
    df = df.replace([np.inf, -np.inf], np.nan)

    # clip giá trị quá lớn (tránh overflow)
    df[continuous_cols] = df[continuous_cols].clip(-1e10, 1e10)

    return df


def scale_feature(X_train, X_val, X_test):
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()
    
    discrete_cols = [col for col in X_train.columns if "_disc" in col]
    continuous_cols = [col for col in X_train.columns if col not in discrete_cols]
    
    X_train = clean_df(X_train, continuous_cols)
    X_val = clean_df(X_val, continuous_cols)
    X_test = clean_df(X_test, continuous_cols)
    
    train_mean = X_train[continuous_cols].mean()

    X_train[continuous_cols] = X_train[continuous_cols].fillna(train_mean)
    # print(len(X_train.columns))
    X_val[continuous_cols] = X_val[continuous_cols].fillna(train_mean)
    # print(len(X_val.columns))
    X_test[continuous_cols] = X_test[continuous_cols].fillna(train_mean)
    # print(len(X_test.columns))

    preprocessor = ColumnTransformer(
        transformers=[
            ("scaler", StandardScaler(), continuous_cols),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False
    ).set_output(transform="pandas")

    X_train_scaled = preprocessor.fit_transform(X_train)
    # print(X_train_scaled.columns)
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)

    return X_train_scaled, X_val_scaled, X_test_scaled

def alphas_using(model, ticker, scenario_name, output_path=ALPHA_USE, top_n: int = 30):
    if top_n < 1:
        raise ValueError("top_n must be positive")
    booster = model.booster_
    importances = booster.feature_importance(importance_type="gain")
    features = booster.feature_name()
    top_features = (
        pd.DataFrame({"feature": features, "importance_gain": importances})
        .sort_values("importance_gain", ascending=False)
        .head(top_n)
    )
    alpha_names = [f for f in top_features["feature"] if "alpha" in f.lower()]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    row = pd.DataFrame([{
        "ticker": ticker,
        "scenario": scenario_name,
        "alphas": ",".join(alpha_names),
    }])
    if output_path.exists() and output_path.stat().st_size:
        previous = pd.read_csv(output_path, keep_default_na=False)
        if "scenario" not in previous.columns:
            previous["scenario"] = ""
        same_run = (previous["ticker"] == ticker) & (previous["scenario"] == scenario_name)
        row = pd.concat([previous.loc[~same_run], row], ignore_index=True)
    row.to_csv(output_path, index=False)
    return alpha_names

def dis_shift(df_ticker, ticker):
    train_df, val_df, test_df = split_dataset(df_ticker,purpose="train_val_test")

    results = []

    for name, data in [
        ("train", train_df),
        ("val", val_df),
        ("test", test_df)
    ]:
        # data = data.copy()

        # data["close_change_T1"] = data["close"].shift(-1) - data["close"]
        # delta = data["close_change_T1"].dropna()
        # results.append({
        #     "ticker": ticker,
        #     "split": name,
        #     "min": delta.min(),
        #     "max": delta.max(),
        #     "mean": delta.mean(),
        #     "variance": delta.var(),
        #     "std": delta.std(),
        # })
        results.append({
            "ticker": ticker,
            "split": name,
            "min": data["return_T1_to_T2"].min(),
            "max": data["return_T1_to_T2"].max(),
            "mean": data["return_T1_to_T2"].mean(),
            "variance": data["return_T1_to_T2"].var(),
            "std": data["return_T1_to_T2"].std(),
        })
    return pd.DataFrame(results)

def adf_test(series, name):
    series = pd.to_numeric(series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()

    result = adfuller(series, autolag="AIC")

    return {
        "series": name,
        "adf_stat": result[0],
        "p_value": result[1],
        "n_lags": result[2],
        "n_obs": result[3],
        "stationary_5pct": result[1] < 0.05
    }

def run_single_scenario(
    df_ticker, scenario_name, iv_filter, use_sentiment, use_alpha, psi_filter, scale_features, params, output_dir, ticker
):
    base_cols = params["base_columns"]
    fs_params = params["feature_selection_params"]["T2"]
    hyper_tuning_params = params["hyper_tuning"]
    model_params = params["model"]["lightgbm"]

    # Split data
    train_df, val_df, test_df = split_dataset(df_ticker, purpose="train_val_test")
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(f"[{ticker}-{scenario_name}] Empty split encountered.")
    selected_features = select_features(
        train_df,
        base_cols=base_cols,
        return_cols=RETURN_COLS,
        fs_params=fs_params,
        iv_filter=iv_filter,
        use_sentiment=use_sentiment,
        use_alpha=use_alpha,
    )
    X_train, y_train = train_df[selected_features], train_df["label"]
    X_val, y_val = val_df[selected_features], val_df["label"]
    X_test, y_test = test_df[selected_features], test_df["label"]

    if scale_features:
        print(f"Scaling features for {ticker} - {scenario_name}...")
        X_train, X_val, X_test = scale_feature(X_train, X_val, X_test)

    if psi_filter:
        # selected_features = psi_filter_features(X_train, X_val, selected_features, threshold=0.25, bins=10)
        # print(f"Selected features after PSI filtering: {len(selected_features)}")
        X_train, X_val = psi_filter_features(X_train, X_val, selected_features, threshold=0.25, bins=10)
    
    if len(selected_features) == 0:
        raise ValueError(f"[{ticker}-{scenario_name}] No selected features after IV filtering.")
    
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(f"[{ticker}-{scenario_name}] Empty split encountered.")
    
    best_params = hyperparameter_tuning(hyper_tuning_params, model_params, X_train, y_train, X_val, y_val)
    final_model = train_final_model(model_params, best_params, X_train, y_train, X_val, y_val)
    metrics, y_pred, y_test_close = evaluate_model(final_model, X_test, test_df["next_close"], test_df["close"])
    metrics_train, _, _ = evaluate_model(final_model, X_train, train_df["next_close"], train_df["close"])
    metrics_val, _, _ = evaluate_model(final_model, X_val, val_df["next_close"], val_df["close"])

    # Save plots
    ticker_output_dir = output_dir / ticker
    ticker_output_dir.mkdir(parents=True, exist_ok=True)
    regression_plot_path = ticker_output_dir / f"{ticker}_{scenario_name}_actual_vs_predicted.png"
    fi_path = ticker_output_dir / f"{ticker}_{scenario_name}_feature_importance.png"
    save_regression_plot(
        y_test_close,
        y_pred,
        regression_plot_path,
        f"{ticker} - {scenario_name} Actual vs Predicted",
    )
    save_feature_importance_plot(final_model, fi_path, f"{ticker} - {scenario_name} Feature Importance")
    if scenario_name == "sentiment_with_alpha":
        alphas_using(final_model, ticker, scenario_name, output_path=output_dir / ALPHA_USE.name, top_n=30)

    result = {
        "ticker": ticker,
        "scenario": scenario_name,
        "target": "next_day_close_change",
        "metric_target": "next_day_close",
        "prediction_type": "next_day_close",
        "prediction": y_pred,
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_features": len(selected_features),
        "mae": metrics["mae"],
        "mse": metrics["mse"],
        "rmse": metrics["rmse"],
        "r2": metrics["r2"],
        "mape": metrics["mape"],
        "smape": metrics["smape"],
        "best_params": best_params,
        "regression_plot": str(regression_plot_path),
        "feature_importance_plot": str(fi_path),
        "mae_train": metrics_train["mae"],
        "mse_train": metrics_train["mse"],
        "rmse_train": metrics_train["rmse"],
        "r2_train": metrics_train["r2"],
        "mape_train": metrics_train["mape"],
        "smape_train": metrics_train["smape"],
        "mae_val": metrics_val["mae"],
        "mse_val": metrics_val["mse"],
        "rmse_val": metrics_val["rmse"],
        "r2_val": metrics_val["r2"],
        "mape_val": metrics_val["mape"],
        "smape_val": metrics_val["smape"],
    }
    return result


def save_text_report(all_results: list[dict], output_dir: Path):
    report_path = output_dir / "alpha_experiment_report.txt"
    lines = []
    lines.append("ALPHA EXPERIMENT REPORT")
    lines.append(f"Generated at: {datetime.now().isoformat()}")
    lines.append("=" * 80)

    # tổng quan theo ticker
    tickers = sorted(list({r["ticker"] for r in all_results}))
    for ticker in tickers:
        lines.append("")
        lines.append(f"TICKER: {ticker}")
        lines.append("-" * 80)
        ticker_rows = [r for r in all_results if r["ticker"] == ticker]

        for r in ticker_rows:
            lines.append(f"Scenario: {r['scenario']}")
            lines.append(f"  Samples(train/val/test): {r['n_train']}/{r['n_val']}/{r['n_test']}")
            lines.append(f"  Features: {r['n_features']}")
            #lines.append(f"  Output PSI (train vs val): {r['output_psi_train_val']:.4f}")
            lines.append(f"  MAE: {r['mae']:.6f}")
            lines.append(f"  MSE: {r['mse']:.6f}")
            lines.append(f"  RMSE: {r['rmse']:.6f}")
            lines.append(f"  R2: {r['r2']:.4f}")
            lines.append(f"  SMAPE: {r['smape']:.6f}")
            lines.append(f"  Regression plot: {r['regression_plot']}")
            lines.append(f"  FI plot: {r['feature_importance_plot']}")
            lines.append(f"  Best params: {r['best_params']}")
            lines.append("")

        baseline = next((x for x in ticker_rows if x["scenario"] == "baseline"), None)
        no_alpha = next((x for x in ticker_rows if x["scenario"] == "sentiment_no_alpha"), None)
        with_alpha = next((x for x in ticker_rows if x["scenario"] == "sentiment_with_alpha"), None)
        
        if baseline and with_alpha:
            lines.append("Comparison (sentiment_with_alpha vs baseline):")
            append_regression_deltas(lines, with_alpha, baseline)
            #lines.append("-" * 80)
            
        if no_alpha and baseline:
            lines.append("Comparison (sentiment_no_alpha vs baseline):")
            append_regression_deltas(lines, no_alpha, baseline)
            #lines.append("-" * 80)
        
        if no_alpha and with_alpha:
            lines.append("Comparison (sentiment_with_alpha - sentiment_no_alpha):")
            append_regression_deltas(lines, with_alpha, no_alpha)
            #lines.append("-" * 80)
            
        lines.append("-" * 80)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report_path


def append_regression_deltas(lines, candidate, reference):
    for metric in ("mae", "mse", "rmse", "r2"):
        delta = candidate[metric] - reference[metric]
        lines.append(f"  Delta {metric.upper()}: {delta:+.6f}")


def run_experiment_for_tickers(tickers: list[str], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(PROJECT_ROOT) / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
    og_df = pd.read_parquet(data_path)
    og_df["time"] = pd.to_datetime(og_df["time"])
    og_df = og_df.sort_values(["ticker", "time"])
    og_df["next_close"] = og_df.groupby("ticker")["close"].shift(-1)
    og_df["label"] = og_df["next_close"] - og_df["close"]
    og_df = og_df.dropna(subset=["label", "close", "next_close"])

    all_results = []
    for ticker in tickers:
        print(f"\n[INFO] Running ticker: {ticker}")
        df_ticker = og_df[og_df["ticker"] == ticker].copy()
        if df_ticker.empty:
            print(f"[WARN] No label data for {ticker}, skip.")
            continue

        sentiment_data = load_sentiment_data(ticker)
        if sentiment_data is None:
            print(f"[WARN] Missing sentiment data for {ticker}, skip.")
            continue
        
        # baseline (no sentiment, no alpha)
        try:
            df_baseline = df_ticker.copy()
            res_baseline = run_single_scenario(
                df_baseline,
                scenario_name="baseline",
                iv_filter=False,
                use_sentiment=False,
                use_alpha=False,
                psi_filter=True,
                scale_features=False,
                params=PARAMS,
                output_dir=output_dir,
                ticker=ticker,
            )
            all_results.append(res_baseline)
            print(f"[INFO] Done baseline for {ticker}: MSE={res_baseline['mse']:.6f}")
        except Exception as e:
            print(f"[ERROR] baseline failed for {ticker}: {e}")


        # # with alpha
        # try:
        #     df_with_alpha = calculate_alpha_features(df_ticker, sentiment_data, ticker)
        #     res_with_alpha = run_single_scenario(
        #         df_with_alpha,
        #         scenario_name="sentiment_with_alpha",
        #         iv_filter=False,
        #         use_sentiment=True,
        #         use_alpha=True,
        #         psi_filter=True,
        #         scale_features=True,
        #         params=PARAMS,
        #         output_dir=output_dir,
        #         ticker=ticker,
        #     )
        #     all_results.append(res_with_alpha)
            
        #     print(f"[INFO] Done with_alpha for {ticker}: MSE={res_with_alpha['mse']:.6f}")
        # except Exception:
        #     traceback.print_exc()
            
        # no alpha (vẫn merge sentiment để fair)
        try:
            df_no_alpha = pd.merge(df_ticker, sentiment_data, on="time", how="left")
            res_no_alpha = run_single_scenario(
                df_no_alpha,
                scenario_name="sentiment_no_alpha",
                iv_filter=False,
                use_sentiment=True,
                use_alpha=False,
                psi_filter=True,
                scale_features=True,
                params=PARAMS,
                output_dir=output_dir,
                ticker=ticker,
            )
            all_results.append(res_no_alpha)
            print(f"[INFO] Done no_alpha for {ticker}: MSE={res_no_alpha['mse']:.6f}")
        except Exception as e:
            print(f"[ERROR] no_alpha failed for {ticker}: {e}")
            
        # # with alpha no sentiment 
        # try:
        #     df_no_sent = calculate_alpha_features_no_sent(df_ticker, sentiment_data, ticker)
        #     res_no_sent = run_single_scenario(
        #         df_no_sent,
        #         scenario_name="no_sentiment_with_alpha",
        #         iv_filter=False,
        #         use_sentiment=False,
        #         use_alpha=True,
        #         psi_filter=False,
        #         scale_features=False,
        #         params=PARAMS,
        #         output_dir=output_dir,
        #         ticker=ticker,
        #     )
        #     all_results.append(res_no_sent)
        #     print(f"[INFO] Done no_sent for {ticker}: RMSE={res_no_sent['rmse']:.6f}")
        # except Exception as e:                        
        #     print(f"[ERROR] no_sent failed for {ticker}: {e}")

    if len(all_results) == 0:
        print("[WARN] No successful run.")
        return

    # Save csv
    summary_df = pd.DataFrame(all_results)
    summary_csv = output_dir / "alpha_experiment_summary_v47.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Save txt
    report_path = save_text_report(all_results, output_dir)

    print("\n[INFO] Finished.")
    print(f"[INFO] Summary CSV: {summary_csv}")
    print(f"[INFO] TXT report : {report_path}")


if __name__ == "__main__":
    ticker_list = [
        "ABB", "TCB", "EIB", "SGB", 
        "SHB","VCB",
        "ACB", "BID", "CTG", "HDB", "MBB", "SSB",
        "LPB", "BAB", "VPB", "NAB", "TPB", "BVB",
        "STB", 
        "PGB", 
        "NCB",
        "VIB",
        "KLB","OCB", "MSB", "VBB",
    ]

    run_experiment_for_tickers(
        tickers=ticker_list,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
    # data_path = Path(PROJECT_ROOT) / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
    # og_df = pd.read_parquet(data_path, columns=["ticker", "time", "close"])
    # og_df["time"] = pd.to_datetime(og_df["time"])
    # og_df = og_df.sort_values(["ticker", "time"])
    # results = []
    # for ticker in ticker_list:
    #     ticker_close = og_df.loc[og_df["ticker"] == ticker, "close"]
    #     ticker_close = np.log(ticker_close.where(ticker_close > 0))
    #     ticker_result = adf_test(ticker_close, "log_close")
    #     results.append({"ticker": ticker, **ticker_result})
    # adf_df = pd.DataFrame(results)
    # output_path = Path(PROJECT_ROOT) / "adf_test_log_close.csv"
    # adf_df.to_csv(output_path, index=False)
