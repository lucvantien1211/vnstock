import os
import pandas as pd
from datetime import datetime, timedelta
import logging
import sys
import pytz
VN_tz = pytz.timezone('Asia/Ho_Chi_Minh')

logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                   datefmt='%Y-%m-%d %H:%M:%S',
                   handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
LOG_DIR = os.path.join(project_root, "logs")
sys.path.insert(0, project_root)

from modules.collect_data import compile_trading_history, compile_finance_ratio, compile_sjcgold_data
from modules.utils import list_day_inbetween, load_yaml, save_yaml
from services import telegram_notify as tgbot
from vnstock_data import Listing
from databases.elasticsearch_base import *
from dotenv import load_dotenv
load_dotenv(os.path.join(project_root, "databases", ".env"))

CONFIG_DIR = os.path.join(project_root, "config")
DATA_LABEL_REGISTRY_DIR = os.path.join(project_root, "data_label_registry")

es = client()

def main():
    log_path = os.path.join(LOG_DIR, f"collect_raw/data_collection_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok = True)
    logger.addHandler(logging.FileHandler(log_path))
    logger.info("Starting data collection process...")

    # Load configurations
    paths_config = load_yaml(os.path.join(CONFIG_DIR, "paths.yaml"))
    if not paths_config:
        logger.error("Failed to load paths_config. Exiting.")
        return
    raw_data_dir = os.path.join(project_root, paths_config.get('data_raw_dir', 'stock_data/raw'))
    os.makedirs(raw_data_dir, exist_ok=True)

    last_collection_file = os.path.join(DATA_LABEL_REGISTRY_DIR, "last_collection_dates.yaml")
    last_collection_dates = load_yaml(last_collection_file) or {}

    # Get last collection dates, with defaults for initial run
    last_trading_data_date_str = last_collection_dates.get("last_trading_data_date", "2021-12-31")
    last_vn30_data_date_str = last_collection_dates.get("last_vn30_data_date", "2021-12-31")
    last_gold_data_date_str = last_collection_dates.get("last_gold_data_date", "2021-12-31")
    logger.info(f"Last collection dates from file: Trading={last_trading_data_date_str}, VN30={last_vn30_data_date_str}, Gold={last_gold_data_date_str}")

    # Convert to datetime objects for comparison
    last_date_dt_trading_hist = pd.to_datetime(last_trading_data_date_str).tz_localize(VN_tz)
    last_date_dt_vn30_data = pd.to_datetime(last_vn30_data_date_str).tz_localize(VN_tz)
    last_date_dt_gold_data = pd.to_datetime(last_gold_data_date_str).tz_localize(VN_tz)

    try:
        listing_vnd = Listing(source='vnd')
        all_listed_symbols_df = listing_vnd.all_symbols()
        if 'status' in all_listed_symbols_df.columns and 'symbol' in all_listed_symbols_df.columns:
            tracked_tickers = all_listed_symbols_df[all_listed_symbols_df["status"]=="listed"]["symbol"].unique().tolist()
            logger.info(f"Successfully fetched {len(tracked_tickers)} listed tickers from VND source.")
        elif 'symbol' in all_listed_symbols_df.columns:
            logger.warning("'status' column not found in VND listing. Using all symbols as tracked tickers.")
            tracked_tickers = all_listed_symbols_df["symbol"].unique().tolist()
        else:
            logger.error("'symbol' column not found in VND listing. Cannot fetch tracked tickers.")
            tracked_tickers = []
    except Exception as list_err:
        logger.error(f"Error fetching ticker list from VND source: {list_err}")
        tgbot.send_telegram_error(
            f'<b>Error fetching ticker list from VND source: </b>\n'
            f'  - <b>Function: </b> <code>run_data_collection.py</code>\n'
            f'  - <b>Message: </b> <code>{list_err}</code>\n',
        )
        tracked_tickers = []

    try:
        start_date_dt = last_date_dt_trading_hist + timedelta(days=1)
        start_date_str = start_date_dt.strftime("%Y-%m-%d")
        end_date = datetime.now(VN_tz)
        end_date_str = end_date.strftime("%Y-%m-%d")

        if start_date_dt.date() <= end_date.date():
            logger.info(f"Fetching trading history from {start_date_str} to {end_date_str}")
            
            new_trading_data = compile_trading_history(tracked_tickers, start_date_str, end_date_str)
            
            trading_history_path = os.path.join(raw_data_dir, "trading_history.parquet")
            if new_trading_data is not None and not new_trading_data.empty:
                # Update to elasticsearch
                if es.client.indices.exists(index="trading-history"):
                    insert_dict = new_trading_data.to_dict(orient="records")
                    es.inserts("trading-history", insert_dict)
                    logger.info(f"Inserted {len(insert_dict)} records into 'trading-history' index")
                else:
                    es.create_index("trading-history", settings={})
                    insert_dict = new_trading_data.to_dict(orient="records")
                    es.inserts("trading-history", insert_dict)
                    logger.info(f"Created 'trading-history' index and inserted {len(insert_dict)} records")

                if os.path.exists(trading_history_path):
                    logger.info(f"Loading existing trading history from {trading_history_path}")
                    existing_trading_data = pd.read_parquet(trading_history_path)
                    combined_trading_data = pd.concat([existing_trading_data, new_trading_data]).drop_duplicates(subset=['time', 'ticker'], keep='last').sort_values(by=['ticker', 'time'])
                else:
                    logger.info("No existing trading history found. Using new data.")
                    combined_trading_data = new_trading_data.sort_values(by=['ticker', 'time'])
                
                combined_trading_data.to_parquet(trading_history_path, index=False)
                logger.info(f"Saved/Updated trading history to {trading_history_path}")
                
                # Update the last trading data date in the dictionary
                last_collection_dates["last_trading_data_date"] = new_trading_data['time'].max().strftime("%Y-%m-%d")
            else:
                logger.info("No new trading data fetched.")
        else:
            logger.info("Trading data is already up-to-date.")

    except Exception as e:
        logger.error(f"Error processing trading history: {e}", exc_info=True)
        tgbot.send_telegram_error(
            f'<b>Error processing trading history: </b>\n'
            f'  - <b>Function: </b> <code>run_data_collection.py</code>\n'
            f'  - <b>Message: </b> <code>{e}</code>\n',
        )

    try:
        last_fin_ratio_date = last_collection_dates["last_financial_ratios_date"]
        last_fin_ratio_date_dt = pd.to_datetime(last_fin_ratio_date).tz_localize(VN_tz)
        last_fin_update_quarter = last_fin_ratio_date_dt.quarter
        current_time = pd.Timestamp.now(tz=VN_tz)
        current_quarter = current_time.quarter

        if last_fin_update_quarter == current_quarter:
            logger.info("Financial ratios are already up-to-date.")
        else:
            logger.info("Last fin update quarter already passed. Collecting financial ratios...")
            logger.info(f"Collecting financial ratios for {len(tracked_tickers)} tickers...")
            df_fin_ratio = compile_finance_ratio(tracked_tickers)
            if df_fin_ratio is not None and not df_fin_ratio.empty:
                # insert to elasticsearch
                if es.client.indices.exists(index="fin_ratio"):
                    temp_insert_df = df_fin_ratio.fillna(value=-1)  # Fill NaN with -1 for financial ratios
                    insert_dict = temp_insert_df.to_dict(orient="records")
                    es.inserts("fin_ratio", insert_dict)
                    logger.info(f"Inserted {len(insert_dict)} records into 'fin_ratio' index")
                else:
                    es.create_index("fin_ratio", settings={})
                    insert_dict = df_fin_ratio.to_dict(orient="records")
                    es.inserts("fin_ratio", insert_dict)
                    logger.info(f"Created 'fin_ratio' index and inserted {len(insert_dict)} records")

                fin_ratio_path = os.path.join(raw_data_dir, "financial_ratios.parquet")
                df_fin_ratio.to_parquet(fin_ratio_path, index=False)
                logger.info(f"Saved/Updated financial ratios to {fin_ratio_path}")
            else:
                logger.info("No financial ratio data collected.")
        
        last_collection_dates["last_financial_ratios_date"] = current_time.strftime("%Y-%m-%d")
    except Exception as e:
        logger.error(f"Error processing financial ratios: {e}", exc_info=True)
        tgbot.send_telegram_error(
            f'<b>Error processing financial ratios: </b>\n'
            f'  - <b>Function: </b> <code>run_data_collection.py</code>\n'
            f'  - <b>Message: </b> <code>{e}</code>\n',
        )

    try:
        logger.info(f"Collecting SJC Gold data for {len(tracked_tickers)} tickers...")
        gold_start_date_dt = last_date_dt_gold_data + timedelta(days=1)
        gold_end_date_dt = datetime.now(VN_tz)

        if gold_start_date_dt.date() <= gold_end_date_dt.date():
            gold_start_date_str = gold_start_date_dt.strftime("%Y-%m-%d")
            gold_end_date_str = gold_end_date_dt.strftime("%Y-%m-%d")
            logger.info(f"Fetching SJC Gold data from {gold_start_date_str} to {gold_end_date_str}")
            
            new_df_sjcgold_data = compile_sjcgold_data(gold_start_date_str, gold_end_date_str)
            sjcgold_data_path = os.path.join(raw_data_dir, "sjc_gold_data.parquet")

            if new_df_sjcgold_data is not None and not new_df_sjcgold_data.empty:
                # insert to elasticsearch
                if es.client.indices.exists(index="sjcgold"):
                    insert_dict = new_df_sjcgold_data.to_dict(orient="records")
                    es.inserts("sjcgold", insert_dict)
                    logger.info(f"Inserted {len(insert_dict)} records into 'sjcgold' index")
                else:
                    es.create_index("sjcgold", settings={})
                    insert_dict = new_df_sjcgold_data.to_dict(orient="records")
                    es.inserts("sjcgold", insert_dict)
                    logger.info(f"Created 'sjcgold' index and inserted {len(insert_dict)} records")
                # Save to parquet file
                if os.path.exists(sjcgold_data_path):
                    logger.info(f"Loading existing SJC Gold data from {sjcgold_data_path}")
                    existing_sjcgold_data = pd.read_parquet(sjcgold_data_path)
                    combined_sjcgold_data = pd.concat([existing_sjcgold_data, new_df_sjcgold_data]).drop_duplicates(subset=['time'], keep='last').sort_values(by='time')
                else:
                    logger.info("No existing SJC Gold data found. Using new data.")
                    combined_sjcgold_data = new_df_sjcgold_data.sort_values(by='time')
                combined_sjcgold_data.to_parquet(sjcgold_data_path, index=False)
                logger.info(f"Saved/Updated SJC Gold data to {sjcgold_data_path}")

                last_collection_dates["last_gold_data_date"] = new_df_sjcgold_data['time'].max().strftime("%Y-%m-%d")
            else:
                logger.info("No new SJC Gold data fetched.")
        else:
            logger.info("SJC Gold data is already up-to-date.")

    except Exception as e:
        logger.error(f"Error processing SJC Gold data: {e}", exc_info=True)
        tgbot.send_telegram_error(
            f'<b>Error processing SJC Gold data: </b>\n'
            f'  - <b>Function: </b> <code>run_data_collection.py</code>\n'
            f'  - <b>Message: </b> <code>{e}</code>\n',
        )

    try:
        logger.info("Collecting VN30 Index data...")
        reference_ticker = "VN30"
        vn30_start_date_dt = last_date_dt_vn30_data + timedelta(days=1)
        vn30_end_date_dt = datetime.now(VN_tz)

        if vn30_start_date_dt.date() <= vn30_end_date_dt.date():
            vn30_start_date_str = vn30_start_date_dt.strftime("%Y-%m-%d")
            vn30_end_date_str = vn30_end_date_dt.strftime("%Y-%m-%d")
            logger.info(f"Fetching VN30 Index data from {vn30_start_date_str} to {vn30_end_date_str}")

            df_ref_vn30 = compile_trading_history([reference_ticker], vn30_start_date_str, vn30_end_date_str)
            ref_vn30_path = os.path.join(raw_data_dir, "vn30_index_data.parquet")

            if df_ref_vn30 is not None and not df_ref_vn30.empty:
                # insert to elasticsearch
                if es.client.indices.exists(index="ref_vn30"):
                    insert_dict = df_ref_vn30.to_dict(orient="records")
                    es.inserts("ref_vn30", insert_dict)
                    logger.info(f"Inserted {len(insert_dict)} records into 'ref_vn30' index")
                else:
                    es.create_index("ref_vn30", settings={})
                    insert_dict = df_ref_vn30.to_dict(orient="records")
                    es.inserts("ref_vn30", insert_dict)
                    logger.info(f"Created 'ref_vn30' index and inserted {len(insert_dict)} records")
                # Save to parquet file
                if os.path.exists(ref_vn30_path):
                    logger.info(f"Loading existing VN30 Index data from {ref_vn30_path}")
                    existing_vn30_data = pd.read_parquet(ref_vn30_path)
                    combined_vn30_data = pd.concat([existing_vn30_data, df_ref_vn30]).drop_duplicates(subset=['time', 'ticker'], keep='last').sort_values(by=['ticker', 'time'])
                else:
                    logger.info("No existing VN30 Index data found. Using new data.")
                    combined_vn30_data = df_ref_vn30.sort_values(by=['ticker', 'time'])
                combined_vn30_data.to_parquet(ref_vn30_path, index=False)
                logger.info(f"Saved/Updated VN30 Index data to {ref_vn30_path}")

                last_collection_dates["last_vn30_data_date"] = df_ref_vn30['time'].max().strftime("%Y-%m-%d")
            else:
                logger.info("No new VN30 Index data fetched.")
        else:
            logger.info("VN30 data is already up-to-date.")
    except Exception as e:
        logger.error(f"Error processing VN30 Index data: {e}", exc_info=True)
        tgbot.send_telegram_error(
            f'<b>Error processing VN30 Index data: </b>\n'
            f'  - <b>Function: </b> <code>run_data_collection.py</code>\n'
            f'  - <b>Message: </b> <code>{e}</code>\n',
        )

    # Save all updated dates to the YAML file at the end
    save_yaml(last_collection_dates, last_collection_file)
    logger.info("Data collection process finished.")

if __name__ == "__main__":
    main()
