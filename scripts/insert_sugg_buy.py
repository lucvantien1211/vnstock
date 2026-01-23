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
from modules.suggest_position import suggest_entry_price, load_model_pred, suggest_buy_size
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
from stock.suggest_buy import get_latest_suggest_buy, inserts_suggest_buy_user
# from stock.suggestion_sell import *
from system.user import get_user_list

logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                   datefmt='%Y-%m-%d %H:%M:%S',
                   handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

valid_params_strategies = load_yaml(os.path.join(ROOT_DIR, "config", "params.yaml")).get("strategies", [2, 30, 90])

# es = client()

def sugg_buy_individual(trading_df: pd.DataFrame, general_infer: pd.DataFrame, top_tickers: list, strategy: int, nav: float, userid: str):
    """
    Insert latest static daily prediction data into MySQL including the quantity/volume for each userid
    """
    try:
        top_quantity = []
        for ticker in top_tickers:
            ticker_weight = general_infer[general_infer["symbol"] == ticker]["opzn_weight"].values[0]
            upper_bound = general_infer[general_infer["symbol"] == ticker]["entryUpper"].values[0]
            Q_final = suggest_buy_size(trading_df, strategy, ticker, upper_bound, nav*ticker_weight, use_kelly=False)
            top_quantity.append({
                "symbol": ticker,
                "volume": Q_final
            })
        top_quantity_df = pd.DataFrame(top_quantity)

        final_df = general_infer.merge(top_quantity_df, on="symbol", how="left")[[
            "suggestBuyId",
            "volume"
        ]]
        final_df["strategy"] = strategy
        final_df["userId"] = userid
        # final_df["status"] = 1
        
        # tam fill NA voi -1
        final_df.fillna(-1,inplace=True)

        inserts_suggest_buy_user(final_df.to_dict(orient="records"))
        logger.info(f"Successfully inserted {len(final_df)} records for user {userid}")
    except Exception as e:
        logger.error(f"Error inserting suggest buy for user {userid}: {e}")
        tgbot.send_telegram_error(
            f'<b>Error inserting suggest buy for user in sugg_buy_individual: </b>\n'
            f'  - <b>Function: </b> <code>insert_general_pred.py/sugg_buy_individual</code>\n'
            f'  - <b>UserID: </b> <code>{userid}</code>\n'
            f'  - <b>Message: </b> <code>{e}</code>\n',
        )


def append_weight_to_general_infer(general_infer: pd.DataFrame, strategy: int, top_k: int):
    """
    Append weight to general inference data
    """
    top_tickers = general_infer[(general_infer["entryUpper"] != -1) & (general_infer["entryLower"] != -1)].sort_values(by="predProba", ascending=False).head(top_k)["symbol"].tolist()
    if top_tickers == []:
        logger.warning("No valid tickers with entry price != -1 found in general_infer, Using Fallback")
        raise
    weight_distro,_ = MaximizeSharpeRatioOptmzn(strategy, top_tickers, window = 126)

    top_sugg = []
    for ticker in top_tickers:
        try:
            ticker_weight = weight_distro[weight_distro["ticker"] == ticker]["weight"].values[0]
            top_sugg.append({
                "symbol": ticker,
                "opzn_weight": ticker_weight,
            })
        except Exception as e:
            logger.error(f"Error processing ticker {ticker}: {e}")
            tgbot.send_telegram_error(
                f'<b>Error processing ticker in append_weight_to_general_infer: </b>\n'
                f'  - <b>Function: </b> <code>insert_general_pred.py/append_weight_to_general_infer</code>\n'
                f'  - <b>Ticker: </b> <code>{ticker}</code>\n'
                f'  - <b>Message: </b> <code>{e}</code>\n',
            )
            top_tickers.remove(ticker) # fallback remove faulty ticker
    top_sugg_df = pd.DataFrame(top_sugg)
    general_infer = general_infer.merge(top_sugg_df, on="symbol", how="left")
    return general_infer, top_tickers
    

if __name__ == "__main__":
    ini_time = datetime.now(VN_tz)
    log_path = os.path.join(LOG_DIR, f"indiv_infer/buy_{ini_time.strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path))
    

    import argparse
    parser = argparse.ArgumentParser(description='Insert static prediction data into Elasticsearch')
    parser.add_argument('--strategy', type=int, choices=valid_params_strategies, required=True, help='Strategy number to insert predictions for')
    parser.add_argument("--top", type=int, required=True, help="Top tickers to show")
    args = parser.parse_args()
    
    if args.strategy not in valid_params_strategies:
        logger.error("Invalid strategy number. Must be one of: " + ", ".join(map(str, valid_params_strategies)))
        sys.exit(1)

    # trading_df
    trading_df = pd.read_parquet(os.path.join(ROOT_DIR, "stock_data", "raw", "trading_history.parquet"))

    # query latest information on balance of users
    user_df = get_user_list()[["id", "availableBalance"]]
    user_df.rename(columns={"id": "userId", "availableBalance": "nav"}, inplace=True)
    user_df["nav"] = user_df["nav"].astype(float) * 1000

    # general sugg buy
    general_sugg_buy = get_latest_suggest_buy(args.strategy)
    logger.info(f"Loaded {len(general_sugg_buy)} records from MySQL 'tbl_suggest_buy'")
    sugg_buy_df = pd.DataFrame(general_sugg_buy)
    sugg_buy_df.rename(
        columns={"id": "suggestBuyId"},
        inplace=True
    )

    # append weight to general inference data
    sugg_buy_df, top_tickers = append_weight_to_general_infer(sugg_buy_df, args.strategy, args.top)
    logger.info(f"Successfully appended weight to general inference data")

    # insert to MySQL
    for userid in user_df["userId"].unique():
        sugg_buy_individual(trading_df, sugg_buy_df, top_tickers, args.strategy, user_df[user_df["userId"] == userid]["nav"].values[0], userid)
    logger.info(f"Successfully inserted {len(user_df)} records into MySQL 'tbl_suggest_buy_user'")
    

    
    
    
    