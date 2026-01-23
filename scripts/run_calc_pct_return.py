from lightgbm import LGBMClassifier
import sys
import os
from datetime import timedelta, datetime
import warnings
warnings.filterwarnings("ignore")
import logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, ROOT_DIR)
LOGGER_DIR = os.path.join(ROOT_DIR, 'logs')
config_path = os.path.join(ROOT_DIR, 'config', 'params.yaml')

from modules.utils import load_yaml, save_yaml
from modules.pre_filter_tickers import pre_filter_adv
import pandas as pd
import numpy as np
import argparse
from collections import defaultdict

params = load_yaml(config_path)

def iterative_inference_last_n_days_labeled(df, best_params, strategy, n_days=5, trading_df=None):
    if trading_df is None or trading_df.empty:
        logger.error("Trading DataFrame is not provided or is empty.")
        raise ValueError("Trading DataFrame is not provided or is empty.")
    trading_df = trading_df.copy()
    trading_df["time"] = pd.to_datetime(trading_df["time"])
    trading_df["date"] = trading_df["time"].dt.date

    log_path = os.path.join(LOGGER_DIR, "return_est", f"T{strategy}_iterative_inference.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path, mode='w'))
    logger.info(f"Starting iterative inference for strategy T{strategy} with n_days={n_days}")
    
    df = df.copy()
    df['time'] = pd.to_datetime(df['time'])
    df['date'] = df['time'].dt.date
    days = sorted(df['date'].unique())[-n_days:]
    drop_cols = ['time','date','ticker','label', f'return_T{strategy}']
    records = []
    for d in days:
        temp_trading_df = trading_df[trading_df['date'] <= d].copy()
        _, _, valid_tickers = pre_filter_adv(temp_trading_df, temp_trading_df, adv_window=7)
        temp_df = df[df['ticker'].isin(valid_tickers)].copy()

        train = df[df['date'] < d].copy()
        test  = temp_df[temp_df['date'] == d].copy()
        X_train = train.drop(drop_cols, axis=1)
        y_train = train['label']
        model = LGBMClassifier(**best_params).fit(X_train, y_train)
        X_test = test.drop(drop_cols, axis=1)
        test['pred_prob'] = model.predict_proba(X_test)[:,1]
        threshold_10pct_interval_range = [test["pred_prob"].quantile(x/10) for x in range(0, 11)]
        temp_vals = defaultdict()
        # for each 10pct interval, calculate the avg return of that group
        for i in range(len(threshold_10pct_interval_range)-1):
            threshold_range = threshold_10pct_interval_range[i:i+2]
            decile_avg_return = test[(test['pred_prob'] >= threshold_range[0]) & (test['pred_prob'] < threshold_range[1])][f'return_T{strategy}'].mean()
            col_name = f"decile_avg_return_{i+1}"
            temp_vals[col_name] = decile_avg_return

        # avg return of top 5 pct specifically
        top_5_percent = test[test['pred_prob'] >= test['pred_prob'].quantile(0.95)]
        avg_return_top5pct = top_5_percent[f'return_T{strategy}'].mean()
        temp_vals['avg_return_top_5pct'] = avg_return_top5pct
        temp_vals['date'] = str(d)
    
        records.append(temp_vals)
        logger.info(f"Finished processing date {d}")
    
    # calculate rolling average mean 5d
    result = defaultdict()
    result['date'] = str(days[-1])
    for key in records[0].keys():
        if key != 'date':
            result[key] = np.mean([r[key] for r in records])
    
    MODEL_DIR = os.path.join(ROOT_DIR, f'models/T{strategy}')
    STORE_RETURN = os.path.join(MODEL_DIR, 'rolling_return_by_pct.csv')
    if os.path.exists(STORE_RETURN):
        df_store = pd.read_csv(STORE_RETURN)
    else:
        df_store = pd.DataFrame()
    df_store = pd.concat([df_store, pd.DataFrame([result])], ignore_index=True).sort_values(by='date', ascending=False).drop_duplicates(keep='last')
    logger.info(f"Rolling average return results:\n{df_store.tail(10)}")
    df_store.to_csv(STORE_RETURN, index=False)
    logger.info(f"Saved rolling average return to {STORE_RETURN}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Iterative test last n days')
    parser.add_argument('--strategy', type=int, required=True, help='Strategy number')
    parser.add_argument('--n_days', type=int, default=5, help='Number of days to test')
    args = parser.parse_args()

    strategy = args.strategy
    n_days = args.n_days

    model_params = params['model']['lightgbm']
    best_params_path = os.path.join(ROOT_DIR, f'models/T{strategy}/hyper_tuned_best_params.yaml')
    if os.path.exists(best_params_path):
        best_params = load_yaml(best_params_path)
    else:
        best_params = model_params['base_model_args']
    # latest_features = load_yaml(os.path.join(ROOT_DIR, 'config/latest_features_update.yaml'))[f'T{strategy}']['relevant_features']
    df_labeled = pd.read_parquet(os.path.join(ROOT_DIR, f'stock_data/processed/labeled_data_T{strategy}.parquet'))
    trading_df = pd.read_parquet(os.path.join(ROOT_DIR, "stock_data", "raw", "trading_history.parquet"))
    try:
        iterative_inference_last_n_days_labeled(df_labeled, best_params, strategy, n_days=n_days, trading_df=trading_df)
    except Exception as e:
        logger.error(f"An error occurred during the inference pipeline for strategy {strategy}: {e}", exc_info=True)
        sys.exit(1)