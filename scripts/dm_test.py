import numpy as np 
import pandas as pd
from dieboldmariano import dm_test
from pathlib import Path
import os,sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

data_path = PROJECT_ROOT / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
metric_path = PROJECT_ROOT / "experiment" / "transformer" / "dm_test.csv"
transformer_path = RESULT_PATH = PROJECT_ROOT / "experiment" / "transformer" / "transformer_metrics.csv"
lgbm_path = Path(PROJECT_ROOT) / "experiment" / "LLM_generated_alphas" / "results" / "alpha_experiment_summary.csv"
rf_path = Path(PROJECT_ROOT) / "experiment" / "transformer" / "rf_metrics.csv"
xgb_path = Path(PROJECT_ROOT) / "experiment" / "transformer" / "xgb_metrics.csv"
svr_path = Path(PROJECT_ROOT) / "experiment" / "transformer" / "svr_metrics.csv"
informer_path = Path(PROJECT_ROOT) / "experiment" / "transformer" / "informer_metrics.csv"
lstm_path = Path(PROJECT_ROOT) / "experiment" / "transformer" / "lstm_metrics.csv"
tcn_path = Path(PROJECT_ROOT) / "experiment" / "transformer" / "tcn_metrics.csv"

def get_pred_model(path):
    df = pd.read_csv(path)
    if "scenario" in df.columns:
        df = df.loc[df["scenario"] == "sentiment_with_alpha"]
    column = "predictions" if "predictions" in df.columns else "prediction"
    result = df[["ticker", column]].rename(columns={column: "predictions"})
    return result
def parse_prediction(x):
    if isinstance(x, str):
        x = x.replace("[", " ")
        x = x.replace("]", " ")
        x = x.replace("\n", " ")
        x = x.replace(",", " ")
        values = np.asarray(x.split(), dtype=float)
    else:
        values = np.asarray(x, dtype=float).reshape(-1)
    return values


def eval_pred(df, predictions, model):
    df_pred = df.tail(len(predictions))
    if model in {"transformer", "rf", "xgb", "svr"}:
        predictions = df_pred["close"].to_numpy() + predictions
    return pd.Series(predictions, index=df_pred["time"], name=model)


def calculate_dm():
    df = pd.read_parquet(data_path, columns=["ticker", "time", "close"])
    df["time"] = pd.to_datetime(df["time"])
    df = df.sort_values(["ticker", "time"])
    df["actual_close"] = df.groupby("ticker")["close"].shift(-1)
    df = df.dropna(subset=["close", "actual_close"])
    df = df.loc[df["time"] >= pd.Timestamp("2025-07-01")]
    results = []
    lgbm_df = get_pred_model(lgbm_path)
    model_dfs = {
        "transformer": get_pred_model(transformer_path),
        "rf": get_pred_model(rf_path),
        "xgb": get_pred_model(xgb_path),
        "svr": get_pred_model(svr_path),
        "informer": get_pred_model(informer_path),
        "lstm": get_pred_model(lstm_path),
        "tcn": get_pred_model(tcn_path),
    }
    all_predictions = {model: [] for model in model_dfs}
    for ticker in lgbm_df["ticker"].unique():
        frame = df.loc[df["ticker"] == ticker]
        y_lgbm = parse_prediction(lgbm_df.loc[lgbm_df["ticker"] == ticker, "predictions"].iloc[0])
        baseline = eval_pred(frame, y_lgbm, "lgbm")
        for model, model_df in model_dfs.items():
            predictions = model_df.loc[model_df["ticker"] == ticker, "predictions"]
            y_model = parse_prediction(predictions.iloc[0])
            df_pred = pd.concat([frame.set_index("time")["actual_close"], baseline,eval_pred(frame, y_model, model),], axis=1, join="inner")
            all_predictions[model].append(df_pred)
    for model, frames in all_predictions.items():
        df_pred = pd.concat(frames, ignore_index=True)
        abs_loss = lambda actual, predicted: abs(actual - predicted)
        stat, p_value = dm_test(
            df_pred["actual_close"].tolist(),
            df_pred["lgbm"].tolist(),
            df_pred[model].tolist(),
            loss=abs_loss,
            h=1,
            one_sided=True
        )
        results.append(dict(
            baseline="lgbm", model=model, dm_stat=stat, p_value=p_value,
        ))
    return pd.DataFrame(results)

if __name__ == "__main__":
    result = calculate_dm()
    print(result)
    metric_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(metric_path, index=False)
    
