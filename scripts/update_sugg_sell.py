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
from modules.suggest_position import suggest_sell, load_model_pred, estimate_target_stop
from modules.compute_est_stockreturn import *
from services import telegram_notify as tgbot
from databases.elasticsearch_base import *
import pytz
import logging
VN_tz = pytz.timezone('Asia/Ho_Chi_Minh')

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT_DIR, "databases", ".env"))

MYSQL_DIR = os.path.join(ROOT_DIR, "databases", "mysql")
sys.path.insert(0, MYSQL_DIR)
from stock.suggest_buy import get_latest_suggest_buy, inserts_suggest_buy_user
from stock.suggestion_sell import inserts_suggest_sell_user
from system.user import get_user_list

logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                   datefmt='%Y-%m-%d %H:%M:%S',
                   handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)

valid_params_strategies = load_yaml(os.path.join(ROOT_DIR, "config", "params.yaml")).get("strategies", [2, 30, 90])
# valid_params_strategies = [30]

def stock_holdings_to_df(user_id, stock_holdings: dict) -> pd.DataFrame:
    if not stock_holdings:
        logger.error(f"No stock holdings found for user {user_id}")
        tgbot.send_telegram_error(
            f'<b>Error processing stock holdings: </b>\n'
            f'  - <b>Function: </b> <code>update_sugg_sell.py/stock_holdings_to_df</code>\n'
            f'  - <b>Message: </b> <code>No stock holdings found for user {user_id}</code>\n',
        )
        return pd.DataFrame()

    df = pd.DataFrame({
        "stock_holding_id": stock_holdings.get("stock_holding_id", []),
        "symbol": stock_holdings.get("symbol", []),
        "avg_buy_price": stock_holdings.get("avg_buy_price", []),
        "quantity": stock_holdings.get("quantity", []),
        "last_update": stock_holdings.get("last_update", [])
    })

    df["avg_buy_price"] = pd.to_numeric(df["avg_buy_price"], errors="coerce")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["last_update"] = pd.to_datetime(df["last_update"], errors="coerce").dt.tz_localize(VN_tz)
    return df

def main(user_id: int, user_df: pd.DataFrame = None):
    ini_time = datetime.now(VN_tz)
    log_path = os.path.join(LOG_DIR, f"sell_sugg/userid_{user_id}_{ini_time.strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path))

    # trading data
    trading_df = pd.read_parquet(os.path.join(ROOT_DIR, "stock_data", "raw", "trading_history.parquet"))

    # user info
    user_df = user_df[user_df["id"] == user_id]
    if user_df.empty:
        logger.error(f"User {user_id} not found in user_list")
        sys.exit(1)
    
    stock_holdings = user_df["stockHoldings"].values[0]
    cur_port_df = stock_holdings_to_df(user_id, stock_holdings)
    if cur_port_df.empty:
        logger.warning(f"User {user_id} has no stock holdings, skipping suggest sell update")
        return
    cur_port_df.rename(
        columns={
            "stock_holding_id": "stockHoldingId",
            "symbol": "ticker",
            "avg_buy_price": "avg_entry_price"
        },
        inplace=True
    )
    cur_port_df["avg_entry_price"] = cur_port_df["avg_entry_price"] * 1000

    for strategy in valid_params_strategies:
        try:
            sugg_sell_df = suggest_sell(cur_port_df, trading_df, strategy)
        except Exception as e:
            logger.error(f"Error generating suggest sell for user {user_id} - strategy {strategy}: {e}")
            tgbot.send_telegram_error(
                f'<b>Error generating suggest sell for user {user_id} - strategy {strategy}: </b>\n'
                f'  - <b>Function: </b> <code>update_sugg_sell.py/main</code>\n'
                f'  - <b>User ID: </b> <code>{user_id}</code>\n'
                f'  - <b>Strategy: </b> <code>{strategy}</code>\n'
                f'  - <b>Message: </b> <code>{e}</code>\n',
            )
            continue
        sugg_sell_df["userId"] = user_id
        sugg_sell_df["strategy"] = strategy
        sugg_sell_df.rename(columns = {
            "p_target": "pTarget",
            "p_stop": "pStop",
            "atr_14": "ATR_14",
            "proba_sell_qty": "probaSellQuantity",
            "safe_sell_price": "safeSellPrice",
            "pred_proba": "predProba",
            "cur_volume": "volume"
        }, inplace=True)

        sugg_sell_df["daysSinceLastUpdate"] = (ini_time - sugg_sell_df["last_update"]).dt.days.fillna(-1)
        final_sugg = sugg_sell_df[
            [
            "userId",
            "stockHoldingId",
            "strategy",
            "pTarget",
            "pStop",
            "ATR_14",
            "probaSellQuantity",
            "safeSellPrice",
            "predProba",
            "daysSinceLastUpdate",
            "volume"
            ]
        ].copy()
        final_sugg.fillna(-1, inplace=True)
        inserts_suggest_sell_user(final_sugg.to_dict('records'))
        logger.info(f"UPDATED SUGGEST SELL for user {user_id} - strategy {strategy} into MySQL 'tbl_suggest_sell_user'")
    
def parse_args():
    import argparse
    parser = argparse.ArgumentParser(description='Update suggestion sell data for users')
    parser.add_argument('--user_id', type=str, required=True, help='User ID')
    args = parser.parse_args()
    return args

if __name__ == "__main__":
    # args = parse_args()
    # query latest information of user
    user_df = get_user_list()[["id", "stockHoldings"]]
    for user_id in user_df["id"].unique():
        main(user_id=user_id, user_df=user_df)