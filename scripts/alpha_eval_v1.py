import argparse
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import ppscore as pps
from pandas.errors import PerformanceWarning


warnings.filterwarnings("ignore", category=PerformanceWarning)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from modules.apply_alphas_v4 import ALPHA_FUNCTIONS, apply_alphas_company


DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "stock_data/processed/labeled_data_multiperiod_T2.parquet"
)
DEFAULT_SENTIMENT_DIR = PROJECT_ROOT / "stock_data/processed/sentiment_chunk_org"
DEFAULT_OUTPUT_DIR = (
    PROJECT_ROOT / "experiment/LLM_generated_alphas/alpha_evaluation_v1"
)
ALPHA_MODULE_PATH = PROJECT_ROOT / "modules/apply_alphas_v4.py"
TOP5_MODULE_PATH = PROJECT_ROOT / "modules/apply_top5_alphas.py"
ALPHA_COLUMNS = [f"alpha_{index}" for index in range(1, 101)]
SENTIMENT_COLUMNS = [
    "content_sent_pos",
    "content_sent_neg",
    "title_sent_pos",
    "title_sent_neg",
    "content_sent_pos_disc",
    "content_sent_neg_disc",
    "title_sent_pos_disc",
    "title_sent_neg_disc",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Select top alpha features per ticker using validation Sharpe, "
            "classification PPS, and Pearson IC."
        )
    )
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--sentiment-dir", type=Path, default=DEFAULT_SENTIMENT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--tickers", nargs="+", default=None)
    parser.add_argument("--validation-start", default="2025-02-01")
    parser.add_argument("--validation-end", default="2025-06-30")
    parser.add_argument("--test-start", default="2025-07-01")
    parser.add_argument("--price-col", default="avg_price")
    parser.add_argument("--return-col", default="return_T1_to_T2")
    parser.add_argument("--target-threshold", type=float, default=0.01)
    parser.add_argument(
        "--use-existing-return",
        action="store_true",
        help=(
            "Use --return-col from the parquet. By default, recompute T+1 to "
            "T+2 return from consecutive trading sessions using --price-col."
        ),
    )
    parser.add_argument("--zscore-window", type=int, default=60)
    parser.add_argument("--zscore-min-periods", type=int, default=20)
    parser.add_argument("--entry-z", type=float, default=0.5)
    parser.add_argument("--cost-bps", type=float, default=15.0)
    parser.add_argument("--pps-folds", type=int, default=4)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--min-observations", type=int, default=60)
    parser.add_argument("--min-coverage", type=float, default=0.60)
    parser.add_argument("--min-active-days", type=int, default=20)
    parser.add_argument("--min-trades", type=int, default=10)
    parser.add_argument(
        "--threshold-mode",
        choices=("auto", "fixed"),
        default="auto",
        help=(
            "Tune metric gates per ticker from validation quantiles, or use "
            "the fixed metric floors directly."
        ),
    )
    parser.add_argument(
        "--threshold-quantiles",
        nargs="+",
        type=float,
        default=[0.75, 0.65, 0.55, 0.45, 0.35, 0.25, 0.0],
        help="Quantiles tried from strict to loose in auto mode.",
    )
    parser.add_argument("--threshold-candidate-multiplier", type=float, default=2.0)
    parser.add_argument("--min-sharpe", type=float, default=0.0)
    parser.add_argument("--min-pps", type=float, default=0.0)
    parser.add_argument("--min-pearson-ic", type=float, default=0.0)
    parser.add_argument("--correlation-cap", type=float, default=0.80)
    parser.add_argument(
        "--include-direct-lookahead",
        action="store_true",
        help="Allow formulas containing a direct negative shift. Not recommended.",
    )
    parser.add_argument("--save-daily", action="store_true")
    parser.add_argument(
        "--update-top5-module",
        action="store_true",
        help="Update SELECTED_ALPHAS in modules/apply_top5_alphas.py.",
    )
    return parser.parse_args()


def validate_args(args):
    validation_start = pd.Timestamp(args.validation_start)
    validation_end = pd.Timestamp(args.validation_end)
    test_start = pd.Timestamp(args.test_start)
    if validation_start > validation_end:
        raise ValueError("--validation-start must not be after --validation-end.")
    if validation_end >= test_start:
        raise ValueError("Validation must end before --test-start.")
    if args.zscore_window < 2:
        raise ValueError("--zscore-window must be at least 2.")
    if not 2 <= args.zscore_min_periods <= args.zscore_window:
        raise ValueError(
            "--zscore-min-periods must be between 2 and --zscore-window."
        )
    if args.entry_z < 0:
        raise ValueError("--entry-z cannot be negative.")
    if args.cost_bps < 0:
        raise ValueError("--cost-bps cannot be negative.")
    if args.pps_folds < 2:
        raise ValueError("--pps-folds must be at least 2.")
    if args.top_n < 1:
        raise ValueError("--top-n must be at least 1.")
    if args.min_observations < 2:
        raise ValueError("--min-observations must be at least 2.")
    if not 0 < args.min_coverage <= 1:
        raise ValueError("--min-coverage must be in (0, 1].")
    if args.min_active_days < 1 or args.min_trades < 1:
        raise ValueError("Activity thresholds must be positive.")
    if any(not 0 <= value <= 1 for value in args.threshold_quantiles):
        raise ValueError("--threshold-quantiles values must be in [0, 1].")
    if args.threshold_candidate_multiplier < 1:
        raise ValueError("--threshold-candidate-multiplier must be at least 1.")
    if not 0 <= args.min_pps <= 1:
        raise ValueError("--min-pps must be in [0, 1].")
    if not 0 <= args.correlation_cap <= 1:
        raise ValueError("--correlation-cap must be in [0, 1].")


def require_columns(df, columns, source_name):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def resolve_tickers(requested_tickers):
    available = set(ALPHA_FUNCTIONS)
    if requested_tickers is None:
        return sorted(available)
    tickers = list(dict.fromkeys(str(ticker).upper() for ticker in requested_tickers))
    unsupported = sorted(set(tickers) - available)
    if unsupported:
        raise ValueError(f"No dsv4 alpha formulas for tickers: {unsupported}")
    return tickers


def load_sentiment(sentiment_dir, ticker):
    path = sentiment_dir / f"{ticker}_sentiment_features.csv"
    if not path.exists():
        raise FileNotFoundError(f"Sentiment file not found for {ticker}: {path}")
    sentiment = pd.read_csv(path)
    require_columns(sentiment, ["time", *SENTIMENT_COLUMNS], str(path))
    sentiment = sentiment[["time", *SENTIMENT_COLUMNS]].copy()
    sentiment["time"] = pd.to_datetime(sentiment["time"], errors="coerce")
    sentiment = sentiment.dropna(subset=["time"])
    sentiment = sentiment.drop_duplicates("time", keep="last")
    sentiment[SENTIMENT_COLUMNS] = sentiment[SENTIMENT_COLUMNS].fillna(0)
    return sentiment


def find_function_blocks(source):
    matches = list(
        re.finditer(
            r"^def apply_alphas_([A-Z0-9]+)\(df\):",
            source,
            flags=re.MULTILINE,
        )
    )
    blocks = {}
    for index, match in enumerate(matches):
        ticker = match.group(1)
        end = matches[index + 1].start() if index + 1 < len(matches) else len(source)
        blocks[ticker] = source[match.start():end]
    return blocks


def audit_alpha_formulas(module_path, tickers):
    source = module_path.read_text(encoding="utf-8")
    blocks = find_function_blocks(source)
    audit_rows = []
    excluded = {}

    assignment_pattern = re.compile(
        r"df\[['\"](?P<alpha>alpha_\d+)['\"]\]\s*=\s*(?P<formula>[^\n]+)"
    )
    for ticker in tickers:
        block = blocks.get(ticker, "")
        direct_lookahead = set()
        for match in assignment_pattern.finditer(block):
            formula = match.group("formula")
            if re.search(r"\.shift\(\s*-\d+", formula):
                direct_lookahead.add(match.group("alpha"))
        excluded[ticker] = direct_lookahead
        audit_rows.append(
            {
                "ticker": ticker,
                "direct_lookahead_alphas": ",".join(sorted(direct_lookahead)),
                "direct_lookahead_count": len(direct_lookahead),
                "has_backward_fill": bool(
                    re.search(r"\.(?:bfill|fillna\([^\n]*bfill)", block)
                ),
                "rank_operation_count": len(re.findall(r"\.rank\(|rank_", block)),
                "negative_shift_count": len(
                    re.findall(r"\.shift\(\s*-\d+", block)
                ),
                "audit_note": (
                    "Direct negative-shift alphas are excluded by default. "
                    "Rank and backward-fill counts are warnings for manual review."
                ),
            }
        )
    return excluded, pd.DataFrame(audit_rows)


def calculate_trading_session_return(df, price_col):
    price = pd.to_numeric(df[price_col], errors="coerce")
    price_t1 = price.shift(-1)
    price_t2 = price.shift(-2)
    future_return = price_t2 / price_t1 - 1.0
    return future_return.replace([np.inf, -np.inf], np.nan)


def build_ticker_dataset(
    base_data,
    sentiment_dir,
    ticker,
    validation_end,
    price_col,
    return_col,
    target_threshold,
    use_existing_return,
):
    ticker_data = base_data[base_data["ticker"].eq(ticker)].copy()
    ticker_data = ticker_data[ticker_data["time"] <= validation_end]
    ticker_data = ticker_data.sort_values("time").drop_duplicates("time", keep="last")
    if ticker_data.empty:
        raise RuntimeError(f"No labeled data available for {ticker}.")

    sentiment = load_sentiment(sentiment_dir, ticker)
    ticker_data = ticker_data.drop(
        columns=[column for column in SENTIMENT_COLUMNS if column in ticker_data],
        errors="ignore",
    )
    ticker_data = ticker_data.merge(
        sentiment,
        on="time",
        how="left",
        validate="one_to_one",
    )
    ticker_data[SENTIMENT_COLUMNS] = ticker_data[SENTIMENT_COLUMNS].fillna(0)
    ticker_data = ticker_data.sort_values("time").reset_index(drop=True)

    ticker_data = apply_alphas_company(ticker_data, ticker)
    require_columns(
        ticker_data,
        ["time", "ticker", price_col, *ALPHA_COLUMNS],
        f"calculated alpha data for {ticker}",
    )

    if use_existing_return:
        require_columns(ticker_data, [return_col], f"labeled data for {ticker}")
        target_return = pd.to_numeric(ticker_data[return_col], errors="coerce")
        target_return = target_return.replace([np.inf, -np.inf], np.nan)
    else:
        target_return = calculate_trading_session_return(ticker_data, price_col)

    ticker_data["evaluation_return"] = target_return
    ticker_data["new_label"] = pd.Series(
        pd.NA,
        index=ticker_data.index,
        dtype="Int8",
    )
    valid_target = ticker_data["evaluation_return"].notna()
    ticker_data.loc[valid_target, "new_label"] = (
        ticker_data.loc[valid_target, "evaluation_return"] >= target_threshold
    ).astype("int8")
    return ticker_data


def calculate_sharpe(pnl, periods_per_year=252):
    clean = pd.Series(pnl).replace([np.inf, -np.inf], np.nan).dropna()
    if len(clean) < 2:
        return np.nan
    standard_deviation = clean.std(ddof=1)
    if standard_deviation == 0 or not np.isfinite(standard_deviation):
        return np.nan
    return np.sqrt(periods_per_year) * clean.mean() / standard_deviation


def calculate_pearson_ic(alpha, target):
    paired = pd.DataFrame({"alpha": alpha, "target": target})
    paired = paired.replace([np.inf, -np.inf], np.nan).dropna()
    if len(paired) < 2:
        return np.nan
    if paired["alpha"].nunique() < 2 or paired["target"].nunique() < 2:
        return np.nan
    return paired["alpha"].corr(paired["target"], method="pearson")


def calculate_monthly_ic(validation):
    monthly = validation.assign(month=validation["time"].dt.to_period("M"))
    values = []
    for _, group in monthly.groupby("month", sort=True):
        if len(group) < 10:
            continue
        value = calculate_pearson_ic(group["alpha_value"], group["evaluation_return"])
        if np.isfinite(value):
            values.append(value)
    if not values:
        return np.nan, np.nan, 0
    values = np.asarray(values, dtype=float)
    standard_deviation = values.std(ddof=1) if len(values) > 1 else np.nan
    icir = (
        values.mean() / standard_deviation
        if np.isfinite(standard_deviation) and standard_deviation > 0
        else np.nan
    )
    return icir, float(np.mean(values > 0)), len(values)


def calculate_pps(validation, folds, random_seed):
    pps_data = validation[["alpha_value", "new_label"]].dropna().copy()
    if pps_data.empty or pps_data["new_label"].nunique() < 2:
        return np.nan, np.nan, np.nan
    if pps_data["alpha_value"].nunique() < 2:
        return np.nan, np.nan, np.nan
    pps_data["new_label"] = pps_data["new_label"].astype(int).map(
        {0: "negative", 1: "positive"}
    )
    try:
        result = pps.score(
            df=pps_data,
            x="alpha_value",
            y="new_label",
            sample=None,
            cross_validation=folds,
            random_seed=random_seed,
        )
    except (TypeError, ValueError, IndexError):
        return np.nan, np.nan, np.nan
    if not result.get("is_valid_score", False):
        return np.nan, np.nan, np.nan
    return (
        float(result["ppscore"]),
        float(result["model_score"]),
        float(result["baseline_score"]),
    )


def calculate_strategy_metrics(data, alpha_col, args):
    alpha_value = pd.to_numeric(data[alpha_col], errors="coerce")
    alpha_value = alpha_value.replace([np.inf, -np.inf], np.nan)
    historical_alpha = alpha_value.shift(1)
    rolling = historical_alpha.rolling(
        window=args.zscore_window,
        min_periods=args.zscore_min_periods,
    )
    rolling_mean = rolling.mean()
    rolling_std = rolling.std(ddof=1).replace(0, np.nan)
    alpha_zscore = (alpha_value - rolling_mean) / rolling_std
    position = pd.Series(
        np.select(
            [alpha_zscore > args.entry_z, alpha_zscore < -args.entry_z],
            [1.0, -1.0],
            default=0.0,
        ),
        index=data.index,
        dtype=float,
    )
    position.loc[alpha_zscore.isna()] = 0.0
    turnover = 0.5 * position.diff().abs().fillna(position.abs())

    frame = pd.DataFrame(
        {
            "time": data["time"],
            "alpha_value": alpha_value,
            "alpha_zscore": alpha_zscore,
            "position": position,
            "turnover": turnover,
            "evaluation_return": data["evaluation_return"],
            "new_label": data["new_label"],
        }
    )
    validation = frame[
        (frame["time"] >= pd.Timestamp(args.validation_start))
        & (frame["time"] <= pd.Timestamp(args.validation_end))
    ].copy()
    target_observations = validation["evaluation_return"].notna().sum()
    valid = validation.dropna(subset=["alpha_value", "evaluation_return"]).copy()
    if valid.empty:
        return None, validation

    valid["gross_pnl"] = valid["position"] * valid["evaluation_return"]
    valid["transaction_cost"] = valid["turnover"] * args.cost_bps / 10_000.0
    valid["net_pnl"] = valid["gross_pnl"] - valid["transaction_cost"]
    valid["portfolio_value"] = (1.0 + valid["net_pnl"]).cumprod()
    running_peak = valid["portfolio_value"].cummax().clip(lower=1.0)
    valid["drawdown"] = valid["portfolio_value"] / running_peak - 1.0

    pps_score, pps_model_score, pps_baseline_score = calculate_pps(
        valid,
        folds=args.pps_folds,
        random_seed=args.random_seed,
    )
    pearson_ic = calculate_pearson_ic(
        valid["alpha_value"],
        valid["evaluation_return"],
    )
    icir, positive_ic_ratio, ic_periods = calculate_monthly_ic(valid)
    sharpe = calculate_sharpe(valid["net_pnl"])
    periods = len(valid)
    ending_value = valid["portfolio_value"].iloc[-1]
    annualized_return = (
        ending_value ** (252 / periods) - 1
        if periods > 0 and ending_value > 0
        else np.nan
    )
    average_turnover = valid["turnover"].mean()
    fitness = (
        sharpe * np.sqrt(abs(annualized_return) / max(average_turnover, 0.125))
        if np.isfinite(sharpe) and np.isfinite(annualized_return)
        else np.nan
    )
    total_turnover = valid["turnover"].sum()
    margin = (
        valid["net_pnl"].sum() / total_turnover
        if total_turnover > 0
        else np.nan
    )

    metrics = {
        "alpha": alpha_col,
        "observations": periods,
        "target_observations": int(target_observations),
        "coverage": periods / target_observations if target_observations else 0.0,
        "unique_values": int(valid["alpha_value"].nunique()),
        "nonzero_alpha_days": int(valid["alpha_value"].fillna(0).ne(0).sum()),
        "active_days": int(valid["position"].ne(0).sum()),
        "active_ratio": float(valid["position"].ne(0).mean()),
        "trade_events": int(valid["turnover"].gt(0).sum()),
        "sharpe_ratio": sharpe,
        "pps": pps_score,
        "pps_model_score": pps_model_score,
        "pps_baseline_score": pps_baseline_score,
        "pearson_ic": pearson_ic,
        "monthly_icir": icir,
        "positive_monthly_ic_ratio": positive_ic_ratio,
        "ic_periods": ic_periods,
        "annualized_return": annualized_return,
        "cumulative_return": ending_value - 1.0,
        "maximum_drawdown": valid["drawdown"].min(),
        "average_turnover": average_turnover,
        "fitness": fitness,
        "margin": margin,
        "total_transaction_cost": valid["transaction_cost"].sum(),
    }
    return metrics, valid


def add_quality_scores(metrics, args):
    result = metrics.copy()
    score_components = {
        "sharpe_ratio": 0.35,
        "pps": 0.30,
        "pearson_ic": 0.30,
        "monthly_icir": 0.05,
    }
    result["quality_score"] = 0.0
    for metric, weight in score_components.items():
        percentile = result.groupby("ticker")[metric].transform(
            lambda values: values.rank(pct=True, method="average")
        )
        result["quality_score"] += weight * percentile.fillna(0.0)

    result["activity_eligible"] = (
        (result["observations"] >= args.min_observations)
        & (result["coverage"] >= args.min_coverage)
        & (result["unique_values"] >= 2)
        & (result["active_days"] >= args.min_active_days)
        & (result["trade_events"] >= args.min_trades)
        & result[["sharpe_ratio", "pps", "pearson_ic"]].notna().all(axis=1)
    )
    result["positive_direction"] = (
        (result["sharpe_ratio"] > 0) & (result["pearson_ic"] > 0)
    )
    return result


def tune_metric_thresholds(ticker_metrics, args):
    result = ticker_metrics.copy()
    activity_candidates = result[result["activity_eligible"]].copy()
    target_candidate_count = max(
        args.top_n,
        int(np.ceil(args.top_n * args.threshold_candidate_multiplier)),
    )
    target_candidate_count = min(target_candidate_count, len(activity_candidates))

    floors = {
        "sharpe_ratio": args.min_sharpe,
        "pps": args.min_pps,
        "pearson_ic": args.min_pearson_ic,
    }
    selected_quantile = np.nan
    thresholds = floors.copy()
    passing_count = 0

    quantiles = (
        sorted(set(args.threshold_quantiles), reverse=True)
        if args.threshold_mode == "auto"
        else [None]
    )
    for quantile in quantiles:
        candidate_thresholds = floors.copy()
        if quantile is not None and not activity_candidates.empty:
            for metric, floor in floors.items():
                empirical = activity_candidates[metric].quantile(quantile)
                if np.isfinite(empirical):
                    candidate_thresholds[metric] = max(floor, float(empirical))

        passing = result["activity_eligible"].copy()
        for metric, threshold in candidate_thresholds.items():
            passing &= result[metric] >= threshold
        candidate_count = int(passing.sum())
        thresholds = candidate_thresholds
        passing_count = candidate_count
        selected_quantile = quantile if quantile is not None else np.nan
        if candidate_count >= target_candidate_count:
            break

    result["threshold_sharpe_ratio"] = thresholds["sharpe_ratio"]
    result["threshold_pps"] = thresholds["pps"]
    result["threshold_pearson_ic"] = thresholds["pearson_ic"]
    result["tuned_threshold_quantile"] = selected_quantile
    result["metric_eligible"] = (
        (result["sharpe_ratio"] >= thresholds["sharpe_ratio"])
        & (result["pps"] >= thresholds["pps"])
        & (result["pearson_ic"] >= thresholds["pearson_ic"])
    )
    result["eligible"] = result["activity_eligible"] & result["metric_eligible"]

    rejection_reasons = []
    for _, row in result.iterrows():
        reasons = []
        if not row["activity_eligible"]:
            reasons.append("activity_or_coverage")
        if row["sharpe_ratio"] < thresholds["sharpe_ratio"]:
            reasons.append("sharpe")
        if row["pps"] < thresholds["pps"]:
            reasons.append("pps")
        if row["pearson_ic"] < thresholds["pearson_ic"]:
            reasons.append("pearson_ic")
        rejection_reasons.append(",".join(reasons))
    result["rejection_reasons"] = rejection_reasons

    ticker = result["ticker"].iloc[0]
    threshold_row = {
        "ticker": ticker,
        "threshold_mode": args.threshold_mode,
        "selected_quantile": selected_quantile,
        "target_candidate_count": target_candidate_count,
        "activity_candidate_count": len(activity_candidates),
        "eligible_candidate_count": passing_count,
        "min_sharpe_ratio": thresholds["sharpe_ratio"],
        "min_pps": thresholds["pps"],
        "min_pearson_ic": thresholds["pearson_ic"],
    }
    return result, threshold_row


def select_diverse_top_alphas(ticker_metrics, ticker_data, args):
    ordered = ticker_metrics.sort_values(
        ["eligible", "quality_score", "positive_direction", "sharpe_ratio"],
        ascending=[False, False, False, False],
        na_position="last",
    )
    eligible = ordered[ordered["eligible"]]
    pool = eligible if len(eligible) >= args.top_n else ordered
    validation_mask = (
        (ticker_data["time"] >= pd.Timestamp(args.validation_start))
        & (ticker_data["time"] <= pd.Timestamp(args.validation_end))
    )
    validation_alphas = ticker_data.loc[validation_mask, ALPHA_COLUMNS].apply(
        pd.to_numeric,
        errors="coerce",
    )

    selected = []
    selection_details = {}
    for _, row in pool.iterrows():
        alpha = row["alpha"]
        correlations = []
        for selected_alpha in selected:
            correlation = validation_alphas[alpha].corr(
                validation_alphas[selected_alpha],
                method="pearson",
            )
            if np.isfinite(correlation):
                correlations.append(abs(correlation))
        maximum_correlation = max(correlations, default=0.0)
        if maximum_correlation <= args.correlation_cap:
            selected.append(alpha)
            selection_details[alpha] = (maximum_correlation, False)
        if len(selected) == args.top_n:
            break

    if len(selected) < args.top_n:
        for _, row in pool.iterrows():
            alpha = row["alpha"]
            if alpha in selected:
                continue
            correlations = [
                abs(validation_alphas[alpha].corr(validation_alphas[other]))
                for other in selected
            ]
            correlations = [value for value in correlations if np.isfinite(value)]
            selected.append(alpha)
            selection_details[alpha] = (max(correlations, default=0.0), True)
            if len(selected) == args.top_n:
                break

    selected_rows = ordered[ordered["alpha"].isin(selected)].copy()
    order = {alpha: index + 1 for index, alpha in enumerate(selected)}
    selected_rows["selected_rank"] = selected_rows["alpha"].map(order)
    selected_rows["max_abs_correlation_at_selection"] = selected_rows["alpha"].map(
        lambda alpha: selection_details[alpha][0]
    )
    selected_rows["correlation_cap_relaxed"] = selected_rows["alpha"].map(
        lambda alpha: selection_details[alpha][1]
    )
    selected_rows["eligibility_relaxed"] = ~selected_rows["eligible"]
    return selected_rows.sort_values("selected_rank")


def update_top5_module(selected, module_path=TOP5_MODULE_PATH):
    mapping = (
        selected.sort_values(["ticker", "selected_rank"])
        .groupby("ticker", sort=True)["alpha"]
        .apply(list)
        .to_dict()
    )
    source = module_path.read_text(encoding="utf-8")
    mapping_start = source.find("SELECTED_ALPHAS = {")
    mapping_end = source.find("\n}\n", mapping_start)
    if mapping_start < 0 or mapping_end < 0:
        raise RuntimeError(f"Could not locate SELECTED_ALPHAS in {module_path}.")
    mapping_source = source[mapping_start:mapping_end]
    for ticker, alpha_cols in mapping.items():
        pattern = re.compile(
            rf"^    {re.escape(repr(ticker))}: \[[^\n]*\],$",
            flags=re.MULTILINE,
        )
        replacement = f"    {ticker!r}: {alpha_cols!r},"
        mapping_source, count = pattern.subn(replacement, mapping_source)
        if count != 1:
            raise RuntimeError(
                f"Expected one SELECTED_ALPHAS entry for {ticker}, found {count}."
            )
    updated = source[:mapping_start] + mapping_source + source[mapping_end:]
    temporary_path = module_path.with_suffix(f"{module_path.suffix}.tmp")
    temporary_path.write_text(updated, encoding="utf-8")
    temporary_path.replace(module_path)
    return mapping


def save_results(metrics, selected, thresholds, audit, daily, args, tickers):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "ticker_alpha_validation_metrics.csv"
    selected_path = args.output_dir / "ticker_top5_alphas.csv"
    thresholds_path = args.output_dir / "ticker_metric_thresholds.csv"
    audit_path = args.output_dir / "alpha_formula_audit.csv"
    metadata_path = args.output_dir / "evaluation_metadata.json"
    metrics.to_csv(metrics_path, index=False)
    selected.to_csv(selected_path, index=False)
    thresholds.to_csv(thresholds_path, index=False)
    audit.to_csv(audit_path, index=False)

    metadata = {
        "data_path": str(args.data_path),
        "sentiment_dir": str(args.sentiment_dir),
        "tickers": tickers,
        "validation_start": args.validation_start,
        "validation_end": args.validation_end,
        "test_start": args.test_start,
        "test_used_for_selection": False,
        "target_source": (
            args.return_col if args.use_existing_return else "trading_session_recomputed"
        ),
        "price_column": args.price_col,
        "target_threshold": args.target_threshold,
        "metrics": ["sharpe_ratio", "pps", "pearson_ic", "monthly_icir"],
        "score_weights": {
            "sharpe_ratio": 0.35,
            "pps": 0.30,
            "pearson_ic": 0.30,
            "monthly_icir": 0.05,
        },
        "cost_bps": args.cost_bps,
        "threshold_mode": args.threshold_mode,
        "threshold_quantiles": args.threshold_quantiles,
        "threshold_candidate_multiplier": args.threshold_candidate_multiplier,
        "metric_floors": {
            "sharpe_ratio": args.min_sharpe,
            "pps": args.min_pps,
            "pearson_ic": args.min_pearson_ic,
        },
        "direct_lookahead_excluded": not args.include_direct_lookahead,
        "pps_note": (
            "ppscore uses its standard cross-validation inside the held-out "
            "validation interval; the test interval is not loaded."
        ),
    }
    metadata_path.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    paths = [
        metrics_path,
        selected_path,
        thresholds_path,
        audit_path,
        metadata_path,
    ]
    if args.save_daily and daily:
        daily_path = args.output_dir / "ticker_alpha_validation_daily.csv"
        pd.concat(daily, ignore_index=True).to_csv(daily_path, index=False)
        paths.append(daily_path)
    return paths


def main():
    args = parse_args()
    validate_args(args)
    tickers = resolve_tickers(args.tickers)
    direct_lookahead, audit = audit_alpha_formulas(ALPHA_MODULE_PATH, tickers)

    if not args.data_path.exists():
        raise FileNotFoundError(f"Labeled data not found: {args.data_path}")
    base_data = pd.read_parquet(args.data_path)
    required = ["time", "ticker", args.price_col]
    if args.use_existing_return:
        required.append(args.return_col)
    require_columns(base_data, required, str(args.data_path))
    base_data["time"] = pd.to_datetime(base_data["time"], errors="coerce")
    base_data["ticker"] = base_data["ticker"].astype(str).str.upper()
    base_data = base_data.dropna(subset=["time"])
    base_data = base_data[base_data["ticker"].isin(tickers)]

    metric_frames = []
    selected_frames = []
    threshold_rows = []
    daily_frames = []
    for ticker in tickers:
        print(f"\nEvaluating {ticker}...")
        ticker_data = build_ticker_dataset(
            base_data=base_data,
            sentiment_dir=args.sentiment_dir,
            ticker=ticker,
            validation_end=pd.Timestamp(args.validation_end),
            price_col=args.price_col,
            return_col=args.return_col,
            target_threshold=args.target_threshold,
            use_existing_return=args.use_existing_return,
        )
        rows = []
        ticker_daily = []
        excluded = direct_lookahead.get(ticker, set())
        for alpha_col in ALPHA_COLUMNS:
            if alpha_col in excluded and not args.include_direct_lookahead:
                continue
            metrics, daily = calculate_strategy_metrics(ticker_data, alpha_col, args)
            if metrics is None:
                continue
            metrics["ticker"] = ticker
            metrics["direct_lookahead"] = alpha_col in excluded
            rows.append(metrics)
            if args.save_daily:
                daily = daily.copy()
                daily.insert(0, "ticker", ticker)
                daily.insert(1, "alpha", alpha_col)
                ticker_daily.append(daily)

        if not rows:
            raise RuntimeError(f"No alpha metrics could be calculated for {ticker}.")
        ticker_metrics = add_quality_scores(pd.DataFrame(rows), args)
        ticker_metrics, threshold_row = tune_metric_thresholds(ticker_metrics, args)
        ticker_selected = select_diverse_top_alphas(
            ticker_metrics,
            ticker_data,
            args,
        )
        if len(ticker_selected) < args.top_n:
            raise RuntimeError(
                f"Only {len(ticker_selected)} alpha(s) selected for {ticker}; "
                f"expected {args.top_n}."
            )
        metric_frames.append(ticker_metrics)
        selected_frames.append(ticker_selected)
        threshold_rows.append(threshold_row)
        daily_frames.extend(ticker_daily)
        selected_names = ", ".join(ticker_selected["alpha"])
        print(f"Selected {ticker}: {selected_names}")

    metrics = pd.concat(metric_frames, ignore_index=True)
    selected = pd.concat(selected_frames, ignore_index=True)
    thresholds = pd.DataFrame(threshold_rows).sort_values("ticker")
    metrics = metrics.sort_values(
        ["ticker", "eligible", "quality_score"],
        ascending=[True, False, False],
    )
    selected = selected.sort_values(["ticker", "selected_rank"])
    paths = save_results(
        metrics,
        selected,
        thresholds,
        audit,
        daily_frames,
        args,
        tickers,
    )

    if args.update_top5_module:
        updated = update_top5_module(selected)
        print(f"\nUpdated {TOP5_MODULE_PATH} for {len(updated)} ticker(s).")

    display_columns = [
        "ticker",
        "selected_rank",
        "alpha",
        "quality_score",
        "sharpe_ratio",
        "pps",
        "pearson_ic",
        "monthly_icir",
        "active_days",
        "trade_events",
        "max_abs_correlation_at_selection",
        "eligibility_relaxed",
    ]
    print("\nTop alpha features selected on validation only")
    print(
        selected[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.6f}",
        )
    )
    print("\nSaved files:")
    for path in paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
