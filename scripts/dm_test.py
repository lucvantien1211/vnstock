import numpy as np 
import pandas as pd
from dieboldmariano import dm_test
from pathlib import Path
import os,sys
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

data_path = PROJECT_ROOT / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
metric_path = PROJECT_ROOT / "experiment" / "transformer_v3" / "dm_test.csv"
transformer_path = RESULT_PATH = PROJECT_ROOT / "experiment" / "transformer_v3" / "transformer_metrics.csv"
lgbm_path = Path(PROJECT_ROOT) / "experiment" / "LLM_generated_alphas" / "results_v33_polarity_score" / "alpha_experiment_summary_v33.csv"

def get_pred_lgbm():
    df = pd.read_csv(lgbm_path)
    pred_df = df.loc[df["scenario"] == "sentiment_with_alpha",["ticker", "prediction"]]
    return pred_df
def get_pred_transformer():
    df = pd.read_csv(transformer_path)
    pred_df = df[["ticker", "predictions"]]
    return pred_df
def parse_prediction(x):
    if isinstance(x, str):
        x = x.replace("[", " ")
        x = x.replace("]", " ")
        x = x.replace("\n", " ")
        return np.fromstring(x, sep=" ")
    return np.asarray(x, dtype=float).reshape(-1)
def calculate_dm():
    df = pd.read_parquet(data_path)
    results = []
    lgbm_df = get_pred_lgbm()
    trans_df = get_pred_transformer()
    for ticker in lgbm_df["ticker"].unique():
        y_true = df.loc[df["ticker"] == ticker,"return_T1_to_T2"].to_numpy()
        y_lgbm = parse_prediction(lgbm_df.loc[lgbm_df["ticker"] == ticker,"prediction"].iloc[0])
        y_trans = parse_prediction(trans_df.loc[trans_df["ticker"] == ticker,"predictions"].iloc[0])
        n = min(len(y_true), len(y_lgbm), len(y_trans))
        dm_stat, p_value = dm_test(y_true[-n:].tolist(), y_lgbm[-n:].tolist(), y_trans[-n:].tolist(),h=1,)
        results.append({
            "ticker": ticker,
            "dm_stat": dm_stat,
            "p_value": p_value
        })

    return pd.DataFrame(results)

if __name__ == "__main__":
    result = calculate_dm()
    print(result)
    result.to_csv(metric_path, index=False)
    

