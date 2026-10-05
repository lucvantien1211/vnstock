import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.text import Text
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from scripts import run_alpha_experiment as experiment

DATA_PATH = PROJECT_ROOT / "stock_data/processed/labeled_data_multiperiod_T2.parquet"
OUTPUT_DIR = experiment.DEFAULT_OUTPUT_DIR / "shap_analysis"
TICKERS = experiment.TICKER


def feature_group(feature_name):
    if feature_name.startswith("alpha_"):
        return "alpha"
    if feature_name in experiment.SENTIMENT_FEATURES:
        return "sentiment"
    return "financial"


def save_plot(path):
    figure = plt.gcf()
    figure.set_size_inches(
        max(14, figure.get_figwidth() * 1.3), figure.get_figheight() * 1.2
    )
    # Resize SHAP text after plotting to override its fixed font sizes.
    for text in figure.findobj(match=Text):
        text.set_fontsize(max(16, text.get_fontsize() * 1.25))
    for axis in figure.axes:
        axis.title.set_fontsize(21)
        axis.xaxis.label.set_fontsize(18)
        axis.yaxis.label.set_fontsize(18)
    figure.savefig(path, dpi=180, bbox_inches="tight")
    plt.close("all")


def plot_aggregate_explanations(output_dir, tickers, importance, top_n):
    feature_names = importance["feature"].tolist()
    shap_tables = []
    feature_tables = []
    mean_baselines = []
    mean_predictions = []

    for ticker in tickers:
        ticker_dir = output_dir / ticker
        shap_values = pd.read_csv(ticker_dir / "shap_values.csv").set_index(
            ["ticker", "time"]
        )
        feature_values = pd.read_csv(ticker_dir / "feature_values.csv").set_index(
            ["ticker", "time"]
        )
        predictions = pd.read_csv(ticker_dir / "predictions.csv").set_index(
            ["ticker", "time"]
        )
        if (
            not shap_values.index.is_unique
            or not shap_values.index.equals(feature_values.index)
            or not shap_values.index.equals(predictions.index)
        ):
            raise ValueError(
                f"SHAP, feature and prediction rows do not align for {ticker}"
            )

        shap_values = shap_values.reindex(columns=feature_names, fill_value=0)
        np.testing.assert_allclose(
            predictions["base_value"].to_numpy() + shap_values.sum(axis=1).to_numpy(),
            predictions["predicted_close_change"].to_numpy(),
            rtol=1e-5,
            atol=1e-6,
        )
        shap_tables.append(shap_values)
        feature_tables.append(feature_values.reindex(columns=feature_names))
        mean_baselines.append(predictions["base_value"].mean())
        mean_predictions.append(predictions["predicted_close_change"].mean())

    pooled_explanation = shap.Explanation(
        values=pd.concat(shap_tables).to_numpy(),
        data=pd.concat(feature_tables).to_numpy(),
        feature_names=feature_names,
    )
    shap.plots.beeswarm(
        pooled_explanation,
        max_display=top_n,
        order=np.arange(len(feature_names)),
        show=False,
    )
    plt.title("")
    plt.xlabel("SHAP value for predicted next-day close")
    save_plot(output_dir / "shap_beeswarm_all_tickers.png")

    mean_shap_values = np.stack(
        [table.mean(axis=0).to_numpy() for table in shap_tables]
    ).mean(axis=0)
    mean_baseline = float(np.mean(mean_baselines))
    mean_prediction = float(np.mean(mean_predictions))
    np.testing.assert_allclose(
        mean_shap_values, importance["mean_shap"], rtol=1e-5, atol=1e-6
    )
    np.testing.assert_allclose(
        mean_baseline + mean_shap_values.sum(), mean_prediction, rtol=1e-5, atol=1e-6
    )

    display_scale = 1000.0
    average_explanation = shap.Explanation(
        values=mean_shap_values * display_scale,
        base_values=mean_baseline * display_scale,
        feature_names=feature_names,
    )
    shap.plots.waterfall(average_explanation, max_display=top_n, show=False)
    plt.title(
        f"Average prediction explanation — {len(tickers)} tickers (equal weights)"
    )
    plt.gcf().axes[0].set_xlabel("")
    save_plot(output_dir / "shap_waterfall_all_tickers.png")


def aggregate_shap(output_dir, tickers, top_n=30):
    importance_tables = []
    for ticker in tickers:
        ticker_importance = pd.read_csv(output_dir / ticker / "shap_importance.csv")
        ticker_importance["ticker"] = ticker
        importance_tables.append(ticker_importance)
    combined_importance = pd.concat(importance_tables, ignore_index=True)

    signed_importance = combined_importance.pivot(
        index="ticker", columns="feature", values="mean_shap"
    ).fillna(0)
    absolute_importance = combined_importance.pivot(
        index="ticker", columns="feature", values="mean_abs_shap"
    ).fillna(0)
    importance = (
        pd.DataFrame(
            {
                "mean_abs_shap": absolute_importance.mean(axis=0),
                "mean_shap": signed_importance.mean(axis=0),
                "n_tickers": len(tickers),
                "n_tickers_with_feature": combined_importance.groupby("feature")[
                    "ticker"
                ].nunique(),
            }
        )
        .rename_axis("feature")
        .reset_index()
        .sort_values("mean_abs_shap", ascending=False)
    )
    importance.to_csv(output_dir / "shap_importance_all_tickers.csv", index=False)
    importance.loc[importance["feature"].str.startswith("alpha_")].to_csv(
        output_dir / "alpha_shap_importance_all_tickers.csv", index=False
    )

    top_features = importance.head(top_n).iloc[::-1]
    for column, filename, title, label in [
        (
            "mean_abs_shap",
            "shap_bar_all_tickers.png",
            "Mean absolute SHAP across tickers",
            "Cross-ticker mean absolute SHAP value",
        ),
        (
            "mean_shap",
            "shap_signed_mean_all_tickers.png",
            "Mean signed SHAP across tickers",
            "Mean signed SHAP value",
        ),
    ]:
        figure, axis = plt.subplots(figsize=(11, max(5, 0.32 * len(top_features))))
        colors = [
            "#d95f59" if value < 0 else "#2878b5" for value in top_features[column]
        ]
        axis.barh(top_features["feature"], top_features[column], color=colors)
        axis.axvline(0, color="gray", linewidth=0.8)
        axis.set(title=f"{title} (n={len(tickers)})", xlabel=label)
        figure.tight_layout()
        save_plot(output_dir / filename)

    plot_aggregate_explanations(output_dir, tickers, importance, top_n)
    print(f"[INFO] Aggregate SHAP for {len(tickers)} tickers saved to {output_dir}")
    return importance


def explain_model(model, test_features, test_data, output_dir):
    feature_values = test_features.reset_index(drop=True)
    observations = test_data.reset_index(drop=True)

    explainer = shap.TreeExplainer(model, feature_perturbation="tree_path_dependent")
    explanation = explainer(feature_values)
    predicted_changes = np.asarray(model.predict(feature_values)).reshape(-1)
    baselines = np.broadcast_to(explanation.base_values, predicted_changes.shape)
    shap_totals = explanation.values.sum(axis=1)
    reconstructed_predictions = baselines + shap_totals
    np.testing.assert_allclose(
        reconstructed_predictions, predicted_changes, rtol=1e-5, atol=1e-6
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions = observations[["ticker", "time", "close", "next_close"]].copy()
    predictions["base_value"] = baselines
    predictions["predicted_close_change"] = predicted_changes
    predictions["predicted_next_close"] = (
        predictions["close"].to_numpy() + predicted_changes
    )
    predictions["shap_sum"] = shap_totals
    predictions["additivity_error"] = reconstructed_predictions - predicted_changes
    predictions.to_csv(output_dir / "predictions.csv", index=False)

    row_identifiers = observations[["ticker", "time"]].reset_index(drop=True)
    shap_values = pd.DataFrame(explanation.values, columns=feature_values.columns)
    pd.concat([row_identifiers, shap_values], axis=1).to_csv(
        output_dir / "shap_values.csv", index=False
    )
    pd.concat([row_identifiers, feature_values.reset_index(drop=True)], axis=1).to_csv(
        output_dir / "feature_values.csv", index=False
    )
    importance = pd.DataFrame(
        {
            "feature": feature_values.columns,
            "mean_abs_shap": np.abs(explanation.values).mean(axis=0),
            "mean_shap": explanation.values.mean(axis=0),
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance["group"] = importance["feature"].map(feature_group)
    importance.to_csv(output_dir / "shap_importance.csv", index=False)
    importance.loc[importance["group"] == "alpha"].to_csv(
        output_dir / "alpha_shap_importance.csv", index=False
    )
    return len(feature_values)


def analyze_ticker(data, ticker, output_root):
    ticker_data = data.loc[data["ticker"] == ticker].copy()
    sentiment_data = experiment.load_sentiment_data(ticker)
    ticker_data = experiment.calculate_alpha_features(
        ticker_data, sentiment_data, ticker
    )
    result, model, test_features, test_data = experiment.run_single_scenario(
        ticker_data,
        scenario_name="sentiment_with_alpha",
        iv_filter=False,
        use_sentiment=True,
        use_alpha=True,
        psi_filter=True,
        scale_features=False,
        params=experiment.PARAMS,
        output_dir=output_root,
        ticker=ticker,
        return_model=True,
    )
    metrics = {
        name: result[name] for name in ("mae", "mse", "rmse", "r2", "mape", "smape")
    }

    output_dir = output_root / ticker
    output_dir.mkdir(parents=True, exist_ok=True)
    model.booster_.save_model(str(output_dir / "lightgbm_model.txt"))
    explained_rows = explain_model(model, test_features, test_data, output_dir)
    return {
        "ticker": ticker,
        "status": "success",
        "n_explained": explained_rows,
        **metrics,
    }


def main():
    data = pd.read_parquet(DATA_PATH)
    data["time"] = pd.to_datetime(data["time"])
    data = data.sort_values(["ticker", "time"])
    data["next_close"] = data.groupby("ticker")["close"].shift(-1)
    data["label"] = data["next_close"] - data["close"]
    data = data.dropna(subset=["label", "close", "next_close"])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for ticker in TICKERS:
        result = analyze_ticker(data, ticker, OUTPUT_DIR)
        results.append(result)
        pd.DataFrame(results).to_csv(OUTPUT_DIR / "summary.csv", index=False)
    aggregate_shap(OUTPUT_DIR, TICKERS)


if __name__ == "__main__":
    main()
