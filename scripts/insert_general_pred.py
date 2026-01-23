import pandas as pd
import numpy as np
import sys
import os
from datetime import timedelta
import pandas_ta as ta
import glob
import warnings
warnings.filterwarnings("ignore")

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)
sys.path.insert(0, ROOT_DIR)
LOG_DIR = os.path.join(ROOT_DIR, "logs")

from modules.utils import *
from modules.suggest_position import load_model_pred, suggest_entry_price, suggest_buy_size
from modules.pre_filter_tickers import pre_filter_adv
from modules.compute_est_stockreturn import *
from databases.elasticsearch_base import *
from services import telegram_notify as tgbot
import pytz
import logging
VN_tz = pytz.timezone('Asia/Ho_Chi_Minh')

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT_DIR, "databases", ".env"))

MYSQL_DIR = os.path.join(ROOT_DIR, "databases", "mysql")
sys.path.insert(0, MYSQL_DIR)
from stock.suggest_buy import inserts_suggest_buy
# from stock.suggestion_sell import *
# from system.user import *

logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                   datefmt='%Y-%m-%d %H:%M:%S',
                   handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# es = client()

valid_params_strategies = load_yaml(os.path.join(ROOT_DIR, "config", "params.yaml")).get("strategies", [2, 30, 90])

MODEL_ARTIFACTS_DIR = os.path.join(ROOT_DIR, "stock_data", "model_artifacts")

def save_general_pred(strategy: int, top_k: int):
    """
    Insert latest static daily prediction data into Elasticsearch.
    """
    ini_time = datetime.now(VN_tz)
    log_path = os.path.join(LOG_DIR, f"inference/T{strategy}_{ini_time.strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path))
    logger.info(f"Starting general inference for strategy: {strategy}")
    trading_df = pd.read_parquet(os.path.join(ROOT_DIR, "stock_data", "raw", "trading_history.parquet"))
    inference_df = load_model_pred(strategy)

    max_date = inference_df["time"].max()
    if max_date.weekday() == 4:  # Friday
        inference_df["target_date"] = (max_date + timedelta(days=3))
    else:
        inference_df["target_date"] = (max_date + timedelta(days=1))

    # apply pre-filtering based on ADV
    inference_df, trading_df, _ = pre_filter_adv(inference_df, trading_df, adv_window=7)

    # only suggest entry for top n tickers
    sorted_inf_df = inference_df.sort_values(by="prediction_proba", ascending=False).reset_index(drop=True)
    top_ticker = sorted_inf_df.head(top_k)["ticker"].tolist()
    
    cnt_missing = 0
    top_sugg = []
    for ticker in top_ticker:
        lower_bound, upper_bound, ATR_14 = suggest_entry_price(ticker, trading_df, strategy)
        if lower_bound == -1 or np.isnan(lower_bound) or upper_bound == -1 or np.isnan(upper_bound):
            cnt_missing += 1
            logger.warning(f"Ticker {ticker} has invalid entry price: lower={lower_bound}, upper={upper_bound}")
        else:
            top_sugg.append({
                "ticker": ticker,
                "entry_lower": lower_bound,
                "entry_upper": upper_bound,
                "ATR_14": ATR_14
            })

    flag = (cnt_missing > 0)
    next_step = top_k
    while flag:
        logger.warning(f"Total {cnt_missing} tickers have invalid entry prices out of {top_k} top tickers, appending {cnt_missing} new ones")
        next_tickers = sorted_inf_df.iloc[next_step:next_step+cnt_missing]["ticker"].tolist()
        next_step += cnt_missing
        for ticker in next_tickers:
            lower_bound, upper_bound, ATR_14 = suggest_entry_price(ticker, trading_df, strategy)
            if lower_bound == -1 or np.isnan(lower_bound) or upper_bound == -1 or np.isnan(upper_bound):
                logger.warning(f"Ticker {ticker} has invalid entry price: lower={lower_bound}, upper={upper_bound}")
            else:
                cnt_missing -= 1
                top_sugg.append({
                    "ticker": ticker,
                    "entry_lower": lower_bound,
                    "entry_upper": upper_bound,
                    "ATR_14": ATR_14
                })
        flag = (cnt_missing > 0)
    logger.info(f"TOTAL NO OF VALID TICKERS WITH ENTRY PRICE: {len(top_sugg)} out of {top_k}")        
    top_sugg_df = pd.DataFrame(top_sugg)
    inference_df = inference_df.merge(top_sugg_df, on="ticker", how="left")
    # inference_df.fillna(value={"entry_lower": -1, "entry_upper": -1, "opzn_weight": -1}, inplace=True)

    inference_df.rename(columns={
        "ticker": "symbol",
        "prediction_proba": "predProba",
        "entry_lower": "entryLower",
        "entry_upper": "entryUpper",
        "target_date": "targetDate"
    }, inplace=True)
    inference_df["strategy"] = strategy

    # save locally a copy
    output_path = os.path.join(MODEL_ARTIFACTS_DIR, f"general_infer_T{strategy}.parquet")
    if not os.path.exists(output_path):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        inference_df.to_parquet(output_path, index=False)
    else:
        try:
            existing_df = pd.read_parquet(output_path)
            full_inference_df = pd.concat([existing_df, inference_df], ignore_index=True).drop_duplicates(subset=["symbol", "targetDate"], keep="last")
            full_inference_df.to_parquet(output_path, index=False)
        except Exception as e:
            logger.error(f"Error reading existing parquet file: {e}")
            tgbot.send_telegram_error(
                f'<b>Error reading existing parquet file in insert_general_pred: </b>\n'
                f'  - <b>Function: </b> <code>insert_general_pred.py/save_general_pred</code>\n'
                f'  - <b>Message: </b> <code>{e}</code>\n',
            )
            inference_df.to_parquet(output_path, index=False)
    logger.info(f"Saved latest inference with price/weight data to {output_path}")

    # save to MySQL
    inference_df = inference_df.fillna(-1)
    try:
        inserts_suggest_buy(inference_df.to_dict(orient="records"))
    except Exception as e:
        logger.error(f"Error inserting records into MySQL: {e}")
        tgbot.send_telegram_error(
            f'<b>Error inserting records into MySQL in insert_general_pred: </b>\n'
            f'  - <b>Function: </b> <code>insert_general_pred.py/save_general_pred</code>\n'
            f'  - <b>Message: </b> <code>{e}</code>\n',
        )

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Insert general prediction data into Elasticsearch.")
    parser.add_argument("--strategy", type=int, choices=valid_params_strategies, required=True, help="Strategy number (e.g., 2, 30, 90)")
    parser.add_argument("--top", type=int, required=True, help="Top tickers to show")
    args = parser.parse_args()
    
    save_general_pred(args.strategy, args.top)

    

    