import os
import sys
import re
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import lightgbm as lgb
import xgboost as xgb

from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.model_selection import PredefinedSplit
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
)
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import StackingClassifier, VotingClassifier


PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, PROJECT_ROOT)

from modules.apply_alphas_v1 import apply_alphas_company
from modules.utils import load_yaml
from modules.filter_relevant_features import calc_iv_return_rel_features


SENTIMENT_DATA_DIR = Path(PROJECT_ROOT) / "stock_data" / "processed" / "sentiment_chunk_org"
DEFAULT_OUTPUT_DIR = Path(PROJECT_ROOT) / "experiment" / "LLM_generated_alphas" / "results_stacking_chunking_org"
DEFAULT_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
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


def select_features(
    df, base_cols, return_cols, fs_params,
    iv_filter=True, use_sentiment=True, use_alpha=True
):
    all_features = [f for f in df.columns.to_list() if f not in return_cols]
    gt_30_features = [f for f in all_features if has_window_gt_30(f)]
    cols_to_drop = [
        base_cols['ticker_col'],
        base_cols['date_col'],
        base_cols['label_col'],
    ] + return_cols + base_cols.get('other_base_cols', []) \
        + gt_30_features
    
    # Nếu chạy baseline không alpha, loại luôn các cột alpha_*
    if not use_alpha:
        alpha_cols = [c for c in df.columns if c.startswith("alpha_") or "alpha" in c.lower()]
        cols_to_drop += alpha_cols
        
    if not use_sentiment:
        sentiment_cols = [c for c in df.columns if c in SENTIMENT_FEATURES]
        cols_to_drop += sentiment_cols
    
    # print(f"Dropping columns: {cols_to_drop}")
    X_train_iv = df.drop(columns=cols_to_drop)
    print(f"Number of original features: {len(X_train_iv.columns)}")
    y_train_iv = df["label"]

    iv_threshold = fs_params['iv_threshold']
    if iv_filter:
        print(f"Calculating IV and filtering features with IV > {iv_threshold}...")
        iv_df, t2_rel_features = calc_iv_return_rel_features(df, X_train_iv.columns, y_train_iv.name, iv_threshold)
        print(f"Number of Selected features with IV > {iv_threshold}: {len(t2_rel_features)}")
    else:
        t2_rel_features = X_train_iv.columns.tolist()
        print(f"IV filtering skipped. Using all {len(t2_rel_features)} features.")
    sent_cols = [c for c in t2_rel_features if c in SENTIMENT_FEATURES]
    alpha_cols = [c for c in t2_rel_features if c.startswith("alpha_") or "alpha" in c.lower()]
    
    print(f"Sentiment features: {sent_cols}")
    print(f"Alpha features: {alpha_cols}")
    return t2_rel_features


def psi_filter_features(train_df, other_df, features, threshold=0.25, bins=10):
    psi_df = calculate_psi_dataframe(train_df[features], other_df[features], bins=bins)
    selected_features = psi_df[psi_df["PSI"] <= threshold].index.tolist()
    kept_features = [
        "Owners' Equity/Charter Capital",
        "BVPS (VND)",
        "EPS (VND)",
        "Market Capital (Bn. VND)"
    ]
    selected_features = selected_features + [
        f for f in kept_features if f not in selected_features
        and f in train_df.columns
    ]
    
    return selected_features

def build_search_spaces(search_space_config):
    search_spaces = {}
    for param, details in search_space_config.items():
        space_type = details["type"]
        args = details.get("args", [])
        kwargs = details.get("kwargs", {})
        if space_type == "Real":
            search_spaces[param] = Real(*args, **kwargs)
        elif space_type == "Integer":
            search_spaces[param] = Integer(*args, **kwargs)
        elif space_type == "Categorical":
            search_spaces[param] = Categorical(*args, **kwargs)
        else:
            raise ValueError(f"Unknown search space type: {space_type}")
    return search_spaces

def get_search_spaces(model_params, y_train):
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

    negative_count = np.sum(y_train == 0)
    positive_count = np.sum(y_train == 1)

    if positive_count == 0:
        raise ValueError(
            "Cannot calculate scale_pos_weight because y_train has no positive samples."
        )

    scale_pos_weight = negative_count / positive_count
    search_spaces["scale_pos_weight"] = Categorical([scale_pos_weight])
    return search_spaces


def hyperparameter_tuning_lgb(hyper_tuning_params, model_params, X_train, y_train, X_val, y_val):
    fit_params = {
        "eval_metric": hyper_tuning_params.get("eval_metric", "auc"),
        "callbacks": [
            #lgb.early_stopping(hyper_tuning_params.get("early_stopping_rounds", 20)),
            #lgb.log_evaluation(period=0),
        ]
    }
    lgbm_estimator = lgb.LGBMClassifier(**model_params['base_model_args'])
    
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    cv = PredefinedSplit(test_fold=test_fold)

    search_spaces = get_search_spaces(model_params, y_train)
    bayes_search = BayesSearchCV(
        estimator=lgbm_estimator,
        search_spaces=search_spaces,
        n_iter=hyper_tuning_params['n_iter_bayes'],
        cv=cv,
        n_jobs=-1,
        verbose=0,
        scoring=hyper_tuning_params['scoring_metric'],
        random_state=model_params['base_model_args'].get('random_state', 42)
    )

    bayes_search.fit(X_train_val, y_train_val, **fit_params)
    best_params = bayes_search.best_params_

    return best_params

def hyperparameter_tuning_xgb(hyper_tuning_params, model_params, X_train, y_train, X_val, y_val):
    xgb_estimator = xgb.XGBClassifier(**model_params['base_model_args'])

    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_val = X_val.replace([np.inf, -np.inf], np.nan)

    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    cv = PredefinedSplit(test_fold=test_fold)

    search_spaces = get_search_spaces(model_params, y_train)
    bayes_search = BayesSearchCV(
        estimator=xgb_estimator,
        search_spaces=search_spaces,
        n_iter=hyper_tuning_params['n_iter_bayes'],
        cv=cv,
        n_jobs=-1,
        verbose=0,
        scoring=hyper_tuning_params['scoring_metric'],
        random_state=model_params['base_model_args'].get('random_state', 42)
    )

    bayes_search.fit(X_train_val, y_train_val)
    best_params = bayes_search.best_params_

    return best_params

def train_lgb_model(model_params, best_params, X_train, y_train, X_val, y_val):
    model = lgb.LGBMClassifier(
        **model_params["base_model_args"],
        **best_params,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_names=["train", "val"],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(50), lgb.log_evaluation(0)],
        verbose=False
    )
    return model

def train_xgb_model(model_params, best_params, X_train, y_train, X_val, y_val):
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_val = X_val.replace([np.inf, -np.inf], np.nan)
    model = xgb.XGBClassifier(**model_params["base_model_args"], **best_params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        eval_names=["train", "val"],
        eval_metric="auc",
        callbacks=[xgb.callback.EarlyStopping(rounds=50, save_best=True)],
        verbose=False
    )
    return model
def tune_stacking_base_models(stacking_params, hyper_tuning_params, X_train, y_train, X_val, y_val):
    search_spaces_config = stacking_params.get("base_model_search_spaces", {})
    tuned_params = {}

    if not search_spaces_config:
        return tuned_params
    X_train_val = pd.concat([X_train, X_val])
    y_train_val = pd.concat([y_train, y_val])
    test_fold = [-1] * len(X_train) + [0] * len(X_val)
    cv = PredefinedSplit(test_fold=test_fold)

    for base_model_name, search_space_config in search_spaces_config.items():
        if base_model_name not in stacking_params["base_models"]:
            raise ValueError(f"Missing base model config for tuning: {base_model_name}")

        base_model_params = stacking_params["base_models"][base_model_name].copy()
        if base_model_name == "lgbm":
            estimator = lgb.LGBMClassifier(**base_model_params)
        elif base_model_name == "xgb":
            X_train = X_train.replace([np.inf, -np.inf], np.nan)
            X_val = X_val.replace([np.inf, -np.inf], np.nan)
            negative_count = np.sum(y_train == 0)
            positive_count = np.sum(y_train == 1)
            if positive_count > 0:
                base_model_params.setdefault("scale_pos_weight", negative_count / positive_count)
            estimator = xgb.XGBClassifier(**base_model_params)
        else:
            raise ValueError(f"Unknown base model for tuning: {base_model_name}")

        bayes_search = BayesSearchCV(
            estimator=estimator,
            search_spaces=build_search_spaces(search_space_config),
            n_iter=hyper_tuning_params["n_iter_bayes"],
            cv=cv,
            n_jobs=-1,
            verbose=0,
            scoring=hyper_tuning_params["scoring_metric"],
            random_state=base_model_params.get("random_state", 42),
        )
        bayes_search.fit(X_train_val, y_train_val)
        tuned_params[base_model_name] = dict(bayes_search.best_params_)

    return tuned_params

def train_stacking_model(model_params, best_params, X_train, y_train, X_val, y_val):
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_val = X_val.replace([np.inf, -np.inf], np.nan)
    base_models = []
    for base_model_name, base_model_params in model_params["base_models"].items():
        base_model_params = base_model_params.copy()
        base_model_params.update(
            best_params.get(base_model_name, {})
        )
        if base_model_name == "lgbm":
            base_model = lgb.LGBMClassifier(**base_model_params)
        elif base_model_name == "xgb":
            negative_count = np.sum(y_train == 0)
            positive_count = np.sum(y_train == 1)
            if positive_count > 0:
                base_model_params.setdefault("scale_pos_weight", negative_count / positive_count)
            base_model = xgb.XGBClassifier(**base_model_params)
        else:
            raise ValueError(f"Unknown base model: {base_model_name}")
        base_models.append((base_model_name, base_model))

    meta_model_params = model_params["meta_model"].copy()
    meta_model = lgb.LGBMClassifier(**meta_model_params)
    if y_train.nunique() < 2:
        raise ValueError("Stacking requires both classes in the training set.")
    min_class_count = y_train.value_counts().min()
    cv_folds = min(model_params.get("cv", 5), int(min_class_count))
    if cv_folds < 2:
        raise ValueError("Stacking requires at least 2 samples in each class.")

    stacking_model = StackingClassifier(
        estimators=base_models,
        final_estimator=meta_model,
        cv=cv_folds,
        n_jobs=-1,
        passthrough=model_params.get("passthrough", True),
        stack_method=model_params.get("stack_method", "predict_proba"),
    )

    stacking_model.fit(X_train, y_train)
    return stacking_model


def train_configured_model(model_config, hyper_tuning_params, X_train, y_train, X_val, y_val):
    model_type = model_config.get("active_model", "lightgbm")
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_val = X_val.replace([np.inf, -np.inf], np.nan)
    if model_type == "lightgbm":
        model_params = model_config["lightgbm"]
        best_params = hyperparameter_tuning_lgb(
            hyper_tuning_params, model_params, X_train, y_train, X_val, y_val
        )
        final_model = train_lgb_model(model_params, best_params, X_train, y_train, X_val, y_val)
    elif model_type == "xgboost":
        model_params = model_config["xgboost"]
        best_params = hyperparameter_tuning_xgb(
            hyper_tuning_params, model_params, X_train, y_train, X_val, y_val
        )
        final_model = train_xgb_model(model_params, best_params, X_train, y_train, X_val, y_val)
    elif model_type == "stacking":
        tuned_base_params = tune_stacking_base_models(
            model_config["stacking"], hyper_tuning_params, X_train, y_train, X_val, y_val
        )
        best_params = {
            "model_type": "stacking",
            "hyperparameter_tuning": "base_model_l1",
            "base_models": tuned_base_params,
        }
        final_model = train_stacking_model(
            model_config["stacking"], best_params, X_train, y_train, X_val, y_val)
    else:
        raise ValueError(f"Unknown active_model: {model_type}")

    return final_model, best_params

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "auc": roc_auc_score(y_test, y_proba),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "classification_report": classification_report(y_test, y_pred, zero_division=0),
    }
    return metrics, y_proba


def save_roc_plot(model, X_train, y_train, X_test, y_test, out_path: Path, title: str):
    train_proba = model.predict_proba(X_train)[:, 1]
    test_proba = model.predict_proba(X_test)[:, 1]

    fpr_train, tpr_train, _ = roc_curve(y_train, train_proba)
    fpr_test, tpr_test, _ = roc_curve(y_test, test_proba)
    auc_train = roc_auc_score(y_train, train_proba)
    auc_test = roc_auc_score(y_test, test_proba)

    plt.figure(figsize=(8, 6))
    plt.plot(fpr_train, tpr_train, label=f"Train AUC = {auc_train:.4f}")
    plt.plot(fpr_test, tpr_test, label=f"Test AUC = {auc_test:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="red")
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def get_feature_importance_df(model, feature_names):
    if hasattr(model, "booster_"):
        booster = model.booster_
        importances = booster.feature_importance(importance_type="gain")
        features = booster.feature_name()
        return pd.DataFrame({"feature": features, "importance_gain": importances})

    if hasattr(model, "feature_importances_"):
        return pd.DataFrame({
            "feature": feature_names,
            "importance_gain": model.feature_importances_,
        })

    if isinstance(model, StackingClassifier):
        final_estimator = model.final_estimator_
        if not hasattr(final_estimator, "booster_"):
            return None
        try:
            features = model.get_feature_names_out(feature_names)
        except Exception:
            stack_features = [f"{name}_stack_proba" for name, _ in model.estimators]
            features = stack_features + list(feature_names)

        booster = final_estimator.booster_
        importances = booster.feature_importance(importance_type="gain")
        if len(features) != len(importances):
            features = [f"feature_{idx}" for idx in range(len(importances))]
        return pd.DataFrame({"feature": features, "importance_gain": importances})
    return None


def save_feature_importance_plot(model, out_path: Path, title: str, feature_names, top_n: int = 30):
    fi_df = get_feature_importance_df(model, feature_names)
    if fi_df is None or fi_df.empty:
        plt.figure(figsize=(10, 3))
        plt.text(0.5, 0.5, "Feature importance unavailable", ha="center", va="center")
        plt.axis("off")
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        return

    fi_df = (
        fi_df.sort_values("importance_gain", ascending=False)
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
    print("Successfully scaled features.")

    return X_train_scaled, X_val_scaled, X_test_scaled

    
def run_single_scenario(
    df_ticker, scenario_name, iv_filter, use_sentiment, use_alpha, psi_filter, scale_features, params, output_dir, ticker
):
    base_cols = params["base_columns"]
    fs_params = params["feature_selection_params"]["T2"]
    hyper_tuning_params = params["hyper_tuning"]
    model_config = params["model"].copy()
    if scenario_name == "baseline":
        model_config["active_model"] = "lightgbm"

    # feature selection
    train_df, val_df, test_df = split_dataset(df_ticker, purpose="psi")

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
        selected_features = psi_filter_features(X_train, X_val, selected_features, threshold=0.25, bins=10)
        print(f"Selected features after PSI filtering: {len(selected_features)}")
    
    if len(selected_features) == 0:
        raise ValueError(f"[{ticker}-{scenario_name}] No selected features after IV filtering.")

    # Split data
    train_df, val_df, test_df = split_dataset(df_ticker, purpose="train_val_test")
    
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError(f"[{ticker}-{scenario_name}] Empty split encountered.")
    
    X_train, y_train = train_df[selected_features], train_df["label"]
    X_val, y_val = val_df[selected_features], val_df["label"]
    X_test, y_test = test_df[selected_features], test_df["label"]

    final_model, best_params = train_configured_model(
        model_config, hyper_tuning_params, X_train, y_train, X_val, y_val
    )
    metrics, y_proba_test = evaluate_model(final_model, X_test, y_test)

    # Save plots
    ticker_output_dir = output_dir / ticker
    ticker_output_dir.mkdir(parents=True, exist_ok=True)
    roc_path = ticker_output_dir / f"{ticker}_{scenario_name}_roc.png"
    fi_path = ticker_output_dir / f"{ticker}_{scenario_name}_feature_importance.png"
    save_roc_plot(final_model, X_train, y_train, X_test, y_test, roc_path, f"{ticker} - {scenario_name} ROC")
    save_feature_importance_plot(
        final_model,
        fi_path,
        f"{ticker} - {scenario_name} Feature Importance",
        selected_features,
    )

    result = {
        "ticker": ticker,
        "scenario": scenario_name,
        "model": model_config.get("active_model", "lightgbm"),
        "n_train": len(train_df),
        "n_val": len(val_df),
        "n_test": len(test_df),
        "n_features": len(selected_features),
        "auc": metrics["auc"],
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1": metrics["f1"],
        "best_params": best_params,
        "classification_report": metrics["classification_report"],
        "roc_plot": str(roc_path),
        "feature_importance_plot": str(fi_path),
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
            lines.append(f"  Model: {r.get('model', 'lightgbm')}")
            lines.append(f"  Samples(train/val/test): {r['n_train']}/{r['n_val']}/{r['n_test']}")
            lines.append(f"  Features: {r['n_features']}")
            lines.append(f"  AUC: {r['auc']:.4f}")
            lines.append(f"  Accuracy: {r['accuracy']:.4f}")
            lines.append(f"  Precision: {r['precision']:.4f}")
            lines.append(f"  Recall: {r['recall']:.4f}")
            lines.append(f"  F1: {r['f1']:.4f}")
            lines.append(f"  ROC plot: {r['roc_plot']}")
            lines.append(f"  FI plot: {r['feature_importance_plot']}")
            lines.append(f"  Best params: {r['best_params']}")
            lines.append("")

        baseline = next((x for x in ticker_rows if x["scenario"] == "baseline"), None)
        no_alpha = next((x for x in ticker_rows if x["scenario"] == "sentiment_no_alpha"), None)
        with_alpha = next((x for x in ticker_rows if x["scenario"] == "sentiment_with_alpha"), None)
        
        if baseline and with_alpha:
            lines.append("Comparison (sentiment_with_alpha vs baseline):")
            lines.append(f"  Delta AUC: {with_alpha['auc'] - baseline['auc']:+.4f}")
            lines.append(f"  Delta Accuracy: {with_alpha['accuracy'] - baseline['accuracy']:+.4f}")
            lines.append(f"  Delta Precision: {with_alpha['precision'] - baseline['precision']:+.4f}")
            lines.append(f"  Delta Recall: {with_alpha['recall'] - baseline['recall']:+.4f}")
            lines.append(f"  Delta F1: {with_alpha['f1'] - baseline['f1']:+.4f}")
            #lines.append("-" * 80)
            
        if no_alpha and baseline:
            lines.append("Comparison (sentiment_no_alpha vs baseline):")
            lines.append(f"  Delta AUC: {no_alpha['auc'] - baseline['auc']:+.4f}")
            lines.append(f"  Delta Accuracy: {no_alpha['accuracy'] - baseline['accuracy']:+.4f}")
            lines.append(f"  Delta Precision: {no_alpha['precision'] - baseline['precision']:+.4f}")
            lines.append(f"  Delta Recall: {no_alpha['recall'] - baseline['recall']:+.4f}")
            lines.append(f"  Delta F1: {no_alpha['f1'] - baseline['f1']:+.4f}")
            #lines.append("-" * 80)
        
        if no_alpha and with_alpha:
            lines.append("Comparison (sentiment_with_alpha - sentiment_no_alpha):")
            lines.append(f"  Delta AUC: {with_alpha['auc'] - no_alpha['auc']:+.4f}")
            lines.append(f"  Delta Accuracy: {with_alpha['accuracy'] - no_alpha['accuracy']:+.4f}")
            lines.append(f"  Delta Precision: {with_alpha['precision'] - no_alpha['precision']:+.4f}")
            lines.append(f"  Delta Recall: {with_alpha['recall'] - no_alpha['recall']:+.4f}")
            lines.append(f"  Delta F1: {with_alpha['f1'] - no_alpha['f1']:+.4f}")
            #lines.append("-" * 80)
            
        lines.append("-" * 80)

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report_path


def run_experiment_for_tickers(tickers: list[str], output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = Path(PROJECT_ROOT) / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
    og_df = pd.read_parquet(data_path)
    new_label = (og_df["return_T1_to_T2"] >= 0.01).astype(int)
    og_df["label"] = new_label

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
            print(f"[INFO] Done baseline for {ticker}: AUC={res_baseline['auc']:.4f}")
        except Exception as e:
            print(f"[ERROR] baseline failed for {ticker}: {e}")


        # with alpha
        try:
            df_with_alpha = calculate_alpha_features(df_ticker, sentiment_data, ticker)
            res_with_alpha = run_single_scenario(
                df_with_alpha,
                scenario_name="sentiment_with_alpha",
                iv_filter=False,
                use_sentiment=True,
                use_alpha=True,
                psi_filter=True,
                scale_features=False,
                params=PARAMS,
                output_dir=output_dir,
                ticker=ticker,
            )
            all_results.append(res_with_alpha)
            print(f"[INFO] Done with_alpha for {ticker}: AUC={res_with_alpha['auc']:.4f}")
        except Exception as e:
            print(f"[ERROR] with_alpha failed for {ticker}: {e}")
            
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
                scale_features=False,
                params=PARAMS,
                output_dir=output_dir,
                ticker=ticker,
            )
            all_results.append(res_no_alpha)
            print(f"[INFO] Done no_alpha for {ticker}: AUC={res_no_alpha['auc']:.4f}")
        except Exception as e:
            print(f"[ERROR] no_alpha failed for {ticker}: {e}")

    if len(all_results) == 0:
        print("[WARN] No successful run.")
        return

    # Save csv
    summary_df = pd.DataFrame(all_results).drop(columns=["classification_report"])
    summary_csv = output_dir / "alpha_experiment_summary_stacking.csv"
    summary_df.to_csv(summary_csv, index=False)

    # Save txt
    report_path = save_text_report(all_results, output_dir)

    print("\n[INFO] Finished.")
    print(f"[INFO] Summary CSV: {summary_csv}")
    print(f"[INFO] TXT report : {report_path}")


if __name__ == "__main__":
    ticker_list = [
        "ABB", "TCB", "EIB", "SGB", "SHB", "VCB",
        "ACB", "BID", "CTG", "HDB", "MBB", "SSB",
        "LPB", "BAB", "VPB", "NAB", "TPB", "BVB",
        "STB", "PGB", "NCB", "VIB",
        "KLB", "OCB", "MSB", "VBB",
    ]

    # Có thể đổi output dir nếu muốn
    run_experiment_for_tickers(
        tickers=ticker_list,
        output_dir=DEFAULT_OUTPUT_DIR,
    )
