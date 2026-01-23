import pandas as pd
import numpy as np
import sys
import os
from datetime import timedelta
import pandas_ta as ta
import glob

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)
sys.path.insert(0, ROOT_DIR)

from modules.utils import *
from modules.suggest_position import *
import logging
import argparse

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Trial module')
    parser.add_argument('--strategy', type=int, required=True, help='Strategy number')
    args = parser.parse_args()

    trading_df = pd.read_parquet(r"E:\Work\personal\mlops_v3\stock_data\raw\trading_history.parquet")
    inference_df = load_model_pred(args.strategy)
    top_20_ticker = inference_df.sort_values(by="prediction_proba", ascending=False).head(20)["ticker"].tolist()
    top_20_sugg = []
    for ticker in top_20_ticker:
        lower_bound, upper_bound = suggest_entry_price(ticker, trading_df, args.strategy)
        # logger.info(f"Suggested entry price range for {ticker}: {lower_bound} - {upper_bound}")

        # assume we buy at upper bound for suggest quantity
        Q_final = suggest_buy_size(trading_df, args.strategy, ticker, upper_bound, 300_000_000)
        # logger.info(f"Suggested buy quantity for {ticker}: {Q_final}")
        top_20_sugg.append({"ticker": ticker, "entry_lower": lower_bound, "entry_upper": upper_bound, "suggested_buy_size": Q_final})

    top_20_sugg_df = pd.DataFrame(top_20_sugg)
    logger.info(f"Top 20 suggested entries: \n{top_20_sugg_df}")

    data = {
        "ticker":      ["FPT",   "VNM",  "MSN",   "NVL",   "CTG"],
        "entry_price": [111800,  61700,  77300,  16850,  45650],
        "quantity":    [500,    1000,    800,    3500,   1300]
    }


    cur_port_df = pd.DataFrame(data)

    sell_signal = suggest_sell(cur_port_df, trading_df, args.strategy)
    logger.info(f"Sell signal: \n{sell_signal}")