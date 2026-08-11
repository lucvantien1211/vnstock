import argparse
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.errors import PerformanceWarning


warnings.filterwarnings("ignore", category=PerformanceWarning)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from modules.apply_alphas_v4 import ALPHA_FUNCTIONS, apply_alphas_company


DEFAULT_DATA_PATH = (
    PROJECT_ROOT / "stock_data/processed/labeled_data_multiperiod_T2.parquet"
)
DEFAULT_SENTIMENT_DIR = PROJECT_ROOT / "stock_data/processed/sentiment_chunk_org"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiment/LLM_generated_alphas/alpha_evaluation"
TOP5_MODULE_PATH = PROJECT_ROOT / "modules/apply_top5_alphas.py"
DEFAULT_TRAIN_START = "2022-05-01"
DEFAULT_TRAIN_END = "2024-12-31"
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
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--sentiment-dir", type=Path, default=DEFAULT_SENTIMENT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--return-col",
        default="return_T1_to_T2",
        help=(
            "Forward-return column used to calculate daily PnL. The default "
            "matches the target used by run_alpha_experiment.py."
        ),
    )
    parser.add_argument(
        "--alpha-cols",
        nargs="+",
        default=ALPHA_COLUMNS,
        choices=ALPHA_COLUMNS,
    )
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=None,
        help="Ticker subset. By default, evaluate all tickers in apply_alphas_v4.",
    )
    parser.add_argument("--start-date", default=None)
    parser.add_argument("--end-date", default=None)
    parser.add_argument(
        "--portfolio",
        choices=("auto", "long-short-rank", "long-only-top"),
        default="auto",
        help=(
            "Portfolio construction method. 'auto' uses long-only-top for a "
            "single ticker and long-short-rank otherwise."
        ),
    )
    parser.add_argument(
        "--top-quantile",
        type=float,
        default=0.2,
        help="Fraction selected by long-only-top.",
    )
    parser.add_argument(
        "--min-assets",
        type=int,
        default=None,
        help=(
            "Minimum number of valid stocks required on a backtest date. "
            "By default, use the smaller of 5 and the available universe."
        ),
    )
    parser.add_argument(
        "--cost-bps",
        type=float,
        default=0.0,
        help="Transaction cost in basis points per unit of turnover.",
    )
    parser.add_argument(
        "--save-weights",
        action="store_true",
        help="Save ticker weights for every alpha and date.",
    )
    parser.add_argument(
        "--select-top5-train",
        action="store_true",
        help="Select up to five eligible alphas per ticker using train data only.",
    )
    parser.add_argument("--train-start", default=DEFAULT_TRAIN_START)
    parser.add_argument("--train-end", default=DEFAULT_TRAIN_END)
    parser.add_argument("--zscore-window", type=int, default=60)
    parser.add_argument("--entry-z", type=float, default=0.5)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--min-trading-days", type=int, default=60)
    parser.add_argument("--min-sharpe", type=float, default=0.0)
    parser.add_argument("--min-fitness", type=float, default=0.0)
    parser.add_argument("--min-annualized-return", type=float, default=-0.001)
    parser.add_argument(
        "--max-drawdown-limit",
        type=float,
        default=0.20,
        help="Maximum accepted drawdown magnitude; 0.20 means no worse than -20%%.",
    )
    parser.add_argument("--max-daily-turnover", type=float, default=0.45)
    parser.add_argument(
        "--margin-cost-multiple",
        type=float,
        default=1.0,
        help="Minimum gross margin as a multiple of transaction cost.",
    )
    parser.add_argument(
        "--min-positive-period-ratio",
        type=float,
        default=1 / 3,
    )
    return parser.parse_args()


def validate_args(args):
    if not 0 < args.top_quantile <= 1:
        raise ValueError("--top-quantile must be in (0, 1].")
    if args.min_assets is not None and args.min_assets < 1:
        raise ValueError("--min-assets must be at least 1.")
    if args.cost_bps < 0:
        raise ValueError("--cost-bps cannot be negative.")
    if args.zscore_window < 2:
        raise ValueError("--zscore-window must be at least 2.")
    if args.entry_z < 0:
        raise ValueError("--entry-z cannot be negative.")
    if args.top_n < 1:
        raise ValueError("--top-n must be at least 1.")
    if args.min_trading_days < 2:
        raise ValueError("--min-trading-days must be at least 2.")
    if args.max_drawdown_limit < 0:
        raise ValueError("--max-drawdown-limit cannot be negative.")
    if args.max_daily_turnover < 0:
        raise ValueError("--max-daily-turnover cannot be negative.")
    if args.margin_cost_multiple < 0:
        raise ValueError("--margin-cost-multiple cannot be negative.")
    if not 0 <= args.min_positive_period_ratio <= 1:
        raise ValueError("--min-positive-period-ratio must be in [0, 1].")
    if pd.Timestamp(args.train_start) > pd.Timestamp(args.train_end):
        raise ValueError("--train-start must not be after --train-end.")


def require_columns(df, columns, source_name):
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"{source_name} is missing required columns: {missing}")


def resolve_tickers(requested_tickers):
    available = set(ALPHA_FUNCTIONS)
    if requested_tickers is None:
        return sorted(available)

    tickers = list(dict.fromkeys(ticker.upper() for ticker in requested_tickers))
    unsupported = sorted(set(tickers) - available)
    if unsupported:
        raise ValueError(f"No dsv4 alpha formulas for tickers: {unsupported}")
    return tickers


def resolve_backtest_settings(alpha_data, portfolio, min_assets):
    available_assets = alpha_data["ticker"].nunique()
    if available_assets < 1:
        raise RuntimeError("No tickers are available for backtesting.")

    resolved_portfolio = portfolio
    if resolved_portfolio == "auto":
        resolved_portfolio = (
            "long-only-top" if available_assets == 1 else "long-short-rank"
        )

    if resolved_portfolio == "long-short-rank" and available_assets < 2:
        raise ValueError(
            "long-short-rank requires at least two tickers; use "
            "--portfolio long-only-top when backtesting a single ticker."
        )

    resolved_min_assets = (
        min(5, available_assets) if min_assets is None else min_assets
    )
    if resolved_min_assets > available_assets:
        raise ValueError(
            f"--min-assets={resolved_min_assets} exceeds the "
            f"{available_assets} ticker(s) available for backtesting."
        )

    return resolved_portfolio, resolved_min_assets


def load_sentiment(sentiment_dir, ticker):
    path = sentiment_dir / f"{ticker}_sentiment_features.csv"
    if not path.exists():
        print(f"Skipping {ticker}: sentiment file not found at {path}")
        return None

    sentiment = pd.read_csv(path)
    require_columns(sentiment, ["time", *SENTIMENT_COLUMNS], str(path))
    sentiment = sentiment[["time", *SENTIMENT_COLUMNS]].copy()
    sentiment["time"] = pd.to_datetime(sentiment["time"], errors="coerce")
    sentiment = sentiment.dropna(subset=["time"])
    sentiment = sentiment.drop_duplicates(subset=["time"], keep="last")
    sentiment[SENTIMENT_COLUMNS] = sentiment[SENTIMENT_COLUMNS].fillna(0)
    return sentiment


def build_alpha_dataset(
    data_path,
    sentiment_dir,
    tickers,
    return_col,
    start_date=None,
    end_date=None,
):
    if not data_path.exists():
        raise FileNotFoundError(f"Labeled data not found: {data_path}")

    data = pd.read_parquet(data_path)
    require_columns(data, ["time", "ticker", return_col], str(data_path))
    data["time"] = pd.to_datetime(data["time"], errors="coerce")
    data["ticker"] = data["ticker"].astype(str).str.upper()
    data = data.dropna(subset=["time"])
    data = data[data["ticker"].isin(tickers)]

    if start_date is not None:
        data = data[data["time"] >= pd.Timestamp(start_date)]
    if end_date is not None:
        data = data[data["time"] <= pd.Timestamp(end_date)]

    frames = []
    for ticker in tickers:
        ticker_data = data[data["ticker"] == ticker].copy()
        if ticker_data.empty:
            print(f"Skipping {ticker}: no labeled data")
            continue

        sentiment = load_sentiment(sentiment_dir, ticker)
        if sentiment is None:
            continue

        existing_sentiment = [
            column for column in SENTIMENT_COLUMNS if column in ticker_data.columns
        ]
        ticker_data = ticker_data.drop(columns=existing_sentiment)
        ticker_data = ticker_data.merge(
            sentiment,
            on="time",
            how="left",
            validate="many_to_one",
        )
        ticker_data[SENTIMENT_COLUMNS] = ticker_data[SENTIMENT_COLUMNS].fillna(0)
        ticker_data = ticker_data.sort_values("time").drop_duplicates(
            subset=["time"], keep="last"
        )

        try:
            ticker_data = apply_alphas_company(ticker_data, ticker)
        except (KeyError, TypeError, ValueError, FloatingPointError) as error:
            raise RuntimeError(f"Could not calculate alphas for {ticker}: {error}") from error

        require_columns(ticker_data, ALPHA_COLUMNS, f"calculated alpha data for {ticker}")
        frame = ticker_data[["time", "ticker", return_col, *ALPHA_COLUMNS]].copy()
        for column in [return_col, *ALPHA_COLUMNS]:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frames.append(frame)

    if not frames:
        raise RuntimeError("No ticker data was available for alpha evaluation.")

    result = pd.concat(frames, ignore_index=True)
    result = result.replace([np.inf, -np.inf], np.nan)
    return result.sort_values(["time", "ticker"]).reset_index(drop=True)


def long_short_rank_weights(group, alpha_col):
    ranks = group[alpha_col].rank(method="average")
    scores = ranks - ranks.mean()
    gross_exposure = scores.abs().sum()
    if gross_exposure == 0 or not np.isfinite(gross_exposure):
        return None
    return scores / gross_exposure


def long_only_top_weights(group, alpha_col, top_quantile):
    count = max(1, int(np.ceil(len(group) * top_quantile)))
    selected = group[alpha_col].nlargest(count).index
    weights = pd.Series(0.0, index=group.index)
    weights.loc[selected] = 1.0 / count
    return weights


def build_weights(
    alpha_data,
    alpha_col,
    return_col,
    portfolio,
    top_quantile,
    min_assets,
):
    records = []
    required_assets = max(min_assets, 2 if portfolio == "long-short-rank" else 1)

    for date, date_data in alpha_data.groupby("time", sort=True):
        valid = date_data.dropna(subset=[alpha_col, return_col]).copy()
        if len(valid) < required_assets:
            continue

        if portfolio == "long-short-rank":
            weights = long_short_rank_weights(valid, alpha_col)
        else:
            weights = long_only_top_weights(valid, alpha_col, top_quantile)
        if weights is None:
            continue

        valid["weight"] = weights
        valid["alpha"] = alpha_col
        records.append(valid[["time", "ticker", "alpha", "weight", return_col]])

    if not records:
        raise RuntimeError(
            f"No valid portfolio dates for {alpha_col}; lower --min-assets or check data."
        )
    return pd.concat(records, ignore_index=True)


def calculate_daily_backtest(weight_data, return_col, cost_bps):
    weights = weight_data.pivot(index="time", columns="ticker", values="weight")
    weights = weights.sort_index().fillna(0.0)
    returns = weight_data.pivot(index="time", columns="ticker", values=return_col)
    returns = returns.reindex(index=weights.index, columns=weights.columns).fillna(0.0)

    previous_weights = weights.shift(1).fillna(0.0)
    daily_turnover = 0.5 * (weights - previous_weights).abs().sum(axis=1)
    gross_pnl = (weights * returns).sum(axis=1)
    transaction_cost = daily_turnover * cost_bps / 10_000.0
    net_pnl = gross_pnl - transaction_cost
    portfolio_value = (1.0 + net_pnl).cumprod()
    running_peak = portfolio_value.cummax().clip(lower=1.0)
    drawdown = portfolio_value / running_peak - 1.0
    active_assets = weights.ne(0).sum(axis=1)

    daily = pd.DataFrame(
        {
            "gross_pnl": gross_pnl,
            "turnover": daily_turnover,
            "transaction_cost": transaction_cost,
            "net_pnl": net_pnl,
            "portfolio_value": portfolio_value,
            "drawdown": drawdown,
            "active_assets": active_assets,
        }
    )
    daily.index.name = "time"
    return daily.reset_index(), weights


def safe_sharpe(pnl, annualization=252):
    volatility = pnl.std(ddof=1)
    if len(pnl) < 2 or volatility == 0 or not np.isfinite(volatility):
        return np.nan
    return pnl.mean() / volatility * np.sqrt(annualization)


def calculate_metrics(alpha_col, daily, cost_bps, annualization=252):
    pnl = daily["net_pnl"]
    periods = len(daily)
    ending_value = daily["portfolio_value"].iloc[-1]
    cumulative_return = ending_value - 1.0
    annualized_return = (
        ending_value ** (annualization / periods) - 1.0
        if periods > 0 and ending_value > 0
        else np.nan
    )
    sharpe = safe_sharpe(pnl, annualization)
    average_turnover = daily["turnover"].mean()
    fitness = (
        sharpe
        * np.sqrt(abs(annualized_return) / max(average_turnover, 0.125))
        if np.isfinite(sharpe) and np.isfinite(annualized_return)
        else np.nan
    )
    total_turnover = daily["turnover"].sum()
    margin = (
        daily["gross_pnl"].sum() / total_turnover
        if total_turnover > 0
        else np.nan
    )
    net_margin = pnl.sum() / total_turnover if total_turnover > 0 else np.nan

    return {
        "alpha": alpha_col,
        "start_date": daily["time"].min(),
        "end_date": daily["time"].max(),
        "trading_days": periods,
        "average_active_assets": daily["active_assets"].mean(),
        "sharpe_ratio": sharpe,
        "turnover": average_turnover,
        "average_daily_turnover": average_turnover,
        "annualized_turnover": average_turnover * annualization,
        "fitness": fitness,
        "returns": annualized_return,
        "cumulative_return": cumulative_return,
        "annualized_return": annualized_return,
        "drawdown": daily["drawdown"].min(),
        "maximum_drawdown": daily["drawdown"].min(),
        "margin": margin,
        "net_margin": net_margin,
        "gross_cumulative_pnl": daily["gross_pnl"].sum(),
        "net_cumulative_pnl": pnl.sum(),
        "total_transaction_cost": daily["transaction_cost"].sum(),
        "cost_bps": cost_bps,
    }


def build_ticker_alpha_backtest(
    ticker_data,
    alpha_col,
    return_col,
    train_start,
    train_end,
    zscore_window,
    entry_z,
    cost_bps,
):
    data = ticker_data.sort_values("time").copy()
    minimum_history = max(20, zscore_window // 3)
    rolling = data[alpha_col].rolling(
        window=zscore_window,
        min_periods=minimum_history,
    )
    rolling_mean = rolling.mean()
    rolling_std = rolling.std(ddof=1).replace(0, np.nan)
    data["alpha_zscore"] = (data[alpha_col] - rolling_mean) / rolling_std
    data["position"] = np.select(
        [data["alpha_zscore"] > entry_z, data["alpha_zscore"] < -entry_z],
        [1.0, -1.0],
        default=0.0,
    )
    data.loc[data["alpha_zscore"].isna(), "position"] = np.nan
    data = data[
        (data["time"] >= pd.Timestamp(train_start))
        & (data["time"] <= pd.Timestamp(train_end))
    ]
    data = data.dropna(subset=["position", return_col]).copy()
    if data.empty:
        return None

    previous_position = data["position"].shift(1).fillna(0.0)
    data["turnover"] = 0.5 * (data["position"] - previous_position).abs()
    data["gross_pnl"] = data["position"] * data[return_col]
    data["transaction_cost"] = data["turnover"] * cost_bps / 10_000.0
    data["net_pnl"] = data["gross_pnl"] - data["transaction_cost"]
    data["portfolio_value"] = (1.0 + data["net_pnl"]).cumprod()
    running_peak = data["portfolio_value"].cummax().clip(lower=1.0)
    data["drawdown"] = data["portfolio_value"] / running_peak - 1.0
    data["active_assets"] = data["position"].ne(0).astype(int)
    return data[
        [
            "time",
            "alpha_zscore",
            "position",
            "gross_pnl",
            "turnover",
            "transaction_cost",
            "net_pnl",
            "portfolio_value",
            "drawdown",
            "active_assets",
        ]
    ].reset_index(drop=True)


def calculate_positive_period_ratio(daily, annualization=252):
    period_sharpes = []
    periods = daily.assign(period=daily["time"].dt.to_period("Y")).groupby("period")
    for _, period_data in periods:
        if len(period_data) < 20:
            continue
        sharpe = safe_sharpe(period_data["net_pnl"], annualization)
        if np.isfinite(sharpe):
            period_sharpes.append(sharpe)
    if not period_sharpes:
        return np.nan
    return np.mean(np.asarray(period_sharpes) > 0)


def cross_sectional_zscore(series):
    standard_deviation = series.std(ddof=0)
    if standard_deviation == 0 or not np.isfinite(standard_deviation):
        return pd.Series(0.0, index=series.index)
    return (series - series.mean()) / standard_deviation


def add_selection_scores(metrics):
    scored = metrics.replace([np.inf, -np.inf], np.nan).copy()
    components = {
        "sharpe_ratio": 0.30,
        "fitness": 0.25,
        "annualized_return": 0.20,
        "margin": 0.15,
        "turnover": -0.05,
        "maximum_drawdown": 0.05,
    }
    scored["selection_score"] = 0.0
    for metric, weight in components.items():
        normalized = scored.groupby("ticker", group_keys=False)[metric].transform(
            cross_sectional_zscore
        )
        scored["selection_score"] += weight * normalized.fillna(0.0)
    return scored


def rejection_reasons(row, thresholds):
    reasons = []
    checks = [
        (
            "trading_days",
            row["trading_days"],
            row["trading_days"] < thresholds["min_trading_days"],
        ),
        (
            "sharpe",
            row["sharpe_ratio"],
            row["sharpe_ratio"] < thresholds["min_sharpe"],
        ),
        (
            "fitness",
            row["fitness"],
            row["fitness"] < thresholds["min_fitness"],
        ),
        (
            "annualized_return",
            row["annualized_return"],
            row["annualized_return"] <= thresholds["min_annualized_return"],
        ),
        (
            "drawdown",
            row["maximum_drawdown"],
            row["maximum_drawdown"] < -thresholds["max_drawdown_limit"],
        ),
        (
            "turnover",
            row["turnover"],
            row["turnover"] > thresholds["max_daily_turnover"],
        ),
        (
            "margin",
            row["margin"],
            row["margin"] < thresholds["min_margin"],
        ),
        (
            "positive_period_ratio",
            row["positive_period_ratio"],
            row["positive_period_ratio"]
            < thresholds["min_positive_period_ratio"],
        ),
    ]
    for name, value, failed in checks:
        if pd.isna(value) or bool(failed):
            reasons.append(name)
    return ",".join(reasons)


def select_top_alphas_by_ticker(
    alpha_data,
    alpha_cols,
    return_col,
    train_start,
    train_end,
    zscore_window,
    entry_z,
    cost_bps,
    top_n,
    thresholds,
):
    metric_rows = []
    daily_frames = []

    for ticker, ticker_data in alpha_data.groupby("ticker", sort=True):
        for alpha_col in alpha_cols:
            daily = build_ticker_alpha_backtest(
                ticker_data=ticker_data,
                alpha_col=alpha_col,
                return_col=return_col,
                train_start=train_start,
                train_end=train_end,
                zscore_window=zscore_window,
                entry_z=entry_z,
                cost_bps=cost_bps,
            )
            if daily is None:
                continue

            metrics = calculate_metrics(alpha_col, daily, cost_bps)
            metrics["ticker"] = ticker
            metrics["positive_period_ratio"] = calculate_positive_period_ratio(daily)
            metric_rows.append(metrics)

            daily.insert(0, "ticker", ticker)
            daily.insert(1, "alpha", alpha_col)
            daily_frames.append(daily)

    if not metric_rows:
        raise RuntimeError("No train-period alpha metrics could be calculated.")

    metrics = add_selection_scores(pd.DataFrame(metric_rows))
    eligible = (
        (metrics["trading_days"] >= thresholds["min_trading_days"])
        & (metrics["sharpe_ratio"] >= thresholds["min_sharpe"])
        & (metrics["fitness"] >= thresholds["min_fitness"])
        & (metrics["annualized_return"] > thresholds["min_annualized_return"])
        & (metrics["maximum_drawdown"] >= -thresholds["max_drawdown_limit"])
        & (metrics["turnover"] <= thresholds["max_daily_turnover"])
        & (metrics["margin"] >= thresholds["min_margin"])
        & (
            metrics["positive_period_ratio"]
            >= thresholds["min_positive_period_ratio"]
        )
    )
    metrics["eligible"] = eligible.fillna(False)
    metrics["rejection_reasons"] = metrics.apply(
        rejection_reasons,
        axis=1,
        thresholds=thresholds,
    )
    metrics["train_start"] = pd.Timestamp(train_start)
    metrics["train_end"] = pd.Timestamp(train_end)
    for threshold_name, threshold_value in thresholds.items():
        metrics[f"threshold_{threshold_name}"] = threshold_value
    metrics = metrics.sort_values(
        ["ticker", "eligible", "selection_score"],
        ascending=[True, False, False],
    )

    selected = metrics[metrics["eligible"]].copy()
    selected = selected.groupby("ticker", group_keys=False).head(top_n)
    selected["selected_rank"] = selected.groupby("ticker").cumcount() + 1
    daily_results = pd.concat(daily_frames, ignore_index=True)
    return metrics, selected, daily_results


def save_selection_results(metrics, selected, daily, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "ticker_alpha_train_metrics.csv"
    selected_path = output_dir / "ticker_top5_alphas_train.csv"
    daily_path = output_dir / "ticker_alpha_train_daily.csv"
    metrics.to_csv(metrics_path, index=False)
    selected.to_csv(selected_path, index=False)
    daily.to_csv(daily_path, index=False)
    return [metrics_path, selected_path, daily_path]


def update_top5_module(selected, module_path=TOP5_MODULE_PATH):
    if selected.empty:
        return {}

    required_columns = ["ticker", "alpha", "selected_rank"]
    require_columns(selected, required_columns, "selected alpha results")
    selected_mapping = (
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
    for ticker, alpha_cols in selected_mapping.items():
        pattern = re.compile(
            rf"^    {re.escape(repr(ticker))}: \[[^\n]*\],$",
            flags=re.MULTILINE,
        )
        replacement = f"    {ticker!r}: {alpha_cols!r},"
        mapping_source, replacement_count = pattern.subn(
            replacement,
            mapping_source,
        )
        if replacement_count != 1:
            raise RuntimeError(
                f"Expected exactly one SELECTED_ALPHAS entry for {ticker} "
                f"in {module_path}, found {replacement_count}."
            )

    updated_source = (
        source[:mapping_start] + mapping_source + source[mapping_end:]
    )
    temporary_path = module_path.with_suffix(f"{module_path.suffix}.tmp")
    temporary_path.write_text(updated_source, encoding="utf-8")
    temporary_path.replace(module_path)
    return selected_mapping


def evaluate_alphas(
    alpha_data,
    alpha_cols,
    return_col,
    portfolio,
    top_quantile,
    min_assets,
    cost_bps,
):
    summaries = []
    daily_frames = []
    weight_frames = []

    for alpha_col in alpha_cols:
        weight_data = build_weights(
            alpha_data=alpha_data,
            alpha_col=alpha_col,
            return_col=return_col,
            portfolio=portfolio,
            top_quantile=top_quantile,
            min_assets=min_assets,
        )
        daily, weights = calculate_daily_backtest(weight_data, return_col, cost_bps)
        daily.insert(1, "alpha", alpha_col)
        summaries.append(calculate_metrics(alpha_col, daily, cost_bps))
        daily_frames.append(daily)

        weights = weights.stack().rename("weight").reset_index()
        weights.insert(1, "alpha", alpha_col)
        weight_frames.append(weights)

    summary = pd.DataFrame(summaries).sort_values(
        ["fitness", "sharpe_ratio"], ascending=False, na_position="last"
    )
    daily_results = pd.concat(daily_frames, ignore_index=True)
    weight_results = pd.concat(weight_frames, ignore_index=True)
    return summary, daily_results, weight_results


def save_results(summary, daily, weights, output_dir, save_weights):
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "alpha_metrics.csv"
    daily_path = output_dir / "alpha_daily_backtest.csv"
    summary.to_csv(summary_path, index=False)
    daily.to_csv(daily_path, index=False)

    paths = [summary_path, daily_path]
    if save_weights:
        weights_path = output_dir / "alpha_weights.csv"
        weights.to_csv(weights_path, index=False)
        paths.append(weights_path)
    return paths


def main():
    args = parse_args()
    validate_args(args)
    tickers = resolve_tickers(args.tickers)

    data_start = None if args.select_top5_train else args.start_date
    data_end = args.train_end if args.select_top5_train else args.end_date
    alpha_data = build_alpha_dataset(
        data_path=args.data_path,
        sentiment_dir=args.sentiment_dir,
        tickers=tickers,
        return_col=args.return_col,
        start_date=data_start,
        end_date=data_end,
    )

    if args.select_top5_train:
        thresholds = {
            "min_trading_days": args.min_trading_days,
            "min_sharpe": args.min_sharpe,
            "min_fitness": args.min_fitness,
            "min_annualized_return": args.min_annualized_return,
            "max_drawdown_limit": args.max_drawdown_limit,
            "max_daily_turnover": args.max_daily_turnover,
            "min_margin": (
                args.margin_cost_multiple * args.cost_bps / 10_000.0
            ),
            "min_positive_period_ratio": args.min_positive_period_ratio,
        }
        metrics, selected, daily = select_top_alphas_by_ticker(
            alpha_data=alpha_data,
            alpha_cols=args.alpha_cols,
            return_col=args.return_col,
            train_start=args.train_start,
            train_end=args.train_end,
            zscore_window=args.zscore_window,
            entry_z=args.entry_z,
            cost_bps=args.cost_bps,
            top_n=args.top_n,
            thresholds=thresholds,
        )
        paths = save_selection_results(metrics, selected, daily, args.output_dir)
        updated_top5 = update_top5_module(selected)
        display_columns = [
            "ticker",
            "selected_rank",
            "alpha",
            "selection_score",
            "sharpe_ratio",
            "fitness",
            "annualized_return",
            "maximum_drawdown",
            "turnover",
            "margin",
            "positive_period_ratio",
        ]
        print("\nTop eligible alphas selected from train data only")
        if selected.empty:
            print("No alpha passed every configured threshold.")
        else:
            print(
                selected[display_columns].to_string(
                    index=False,
                    float_format=lambda x: f"{x:.6f}",
                )
            )
            print("\nUpdated SELECTED_ALPHAS:")
            for ticker, alpha_cols in updated_top5.items():
                print(f"- {ticker}: {', '.join(alpha_cols)}")
        print("\nSaved files:")
        for path in paths:
            print(f"- {path}")
        return

    portfolio, min_assets = resolve_backtest_settings(
        alpha_data=alpha_data,
        portfolio=args.portfolio,
        min_assets=args.min_assets,
    )
    if portfolio != args.portfolio or min_assets != args.min_assets:
        print(
            "\nResolved backtest configuration: "
            f"portfolio={portfolio}, min-assets={min_assets}"
        )

    summary, daily, weights = evaluate_alphas(
        alpha_data=alpha_data,
        alpha_cols=args.alpha_cols,
        return_col=args.return_col,
        portfolio=portfolio,
        top_quantile=args.top_quantile,
        min_assets=min_assets,
        cost_bps=args.cost_bps,
    )
    paths = save_results(summary, daily, weights, args.output_dir, args.save_weights)

    display_columns = [
        "alpha",
        "sharpe_ratio",
        "turnover",
        "fitness",
        "returns",
        "drawdown",
        "margin",
    ]
    print("\nAlpha evaluation results")
    print(summary[display_columns].to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print("\nSaved files:")
    for path in paths:
        print(f"- {path}")


if __name__ == "__main__":
    main()
