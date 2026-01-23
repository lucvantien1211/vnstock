import os
import yaml
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
import argparse
import sys
import warnings
warnings.filterwarnings("ignore")
import pytz
VN_tz = pytz.timezone('Asia/Ho_Chi_Minh')

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(CUR_DIR)
LOG_DIR = os.path.join(ROOT_DIR, "logs")
sys.path.insert(0, ROOT_DIR)

logging.basicConfig(level=logging.INFO, 
                   format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                   datefmt='%Y-%m-%d %H:%M:%S',
                   handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

from modules.define_label import label_calc_MA_compare_norm_calendar
from modules.transform_data import generate_all_features, add_dynamic_rolling_avg_price
from modules.utils import list_day_inbetween, save_yaml, load_yaml

CONFIG_DIR = os.path.join(ROOT_DIR, "config")

def main(strategy):
    log_path = os.path.join(LOG_DIR, f"preprocess/T{strategy}_{datetime.now(VN_tz).strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path))
    logger.info(f"Starting preprocessing and labeling for T+{strategy}...")

    # Load configurations
    paths_config = load_yaml(os.path.join(CONFIG_DIR, "paths.yaml"))
    params_config = load_yaml(os.path.join(CONFIG_DIR, "params.yaml"))

    if not paths_config or not params_config:
        logger.error("Failed to load configuration files. Exiting.")
        return

    raw_data_dir = os.path.join(ROOT_DIR, paths_config.get('data_raw_dir', 'stock_data/raw'))
    processed_data_dir = os.path.join(ROOT_DIR, paths_config.get('data_processed_dir', 'stock_data/processed'))
    os.makedirs(processed_data_dir, exist_ok=True)

    logger.info("Loading raw data...")
    try:
        trading_history_path = os.path.join(raw_data_dir, "trading_history.parquet")
        df_trading = pd.read_parquet(trading_history_path)
        df_trading['time'] = pd.to_datetime(df_trading['time'])
        logger.info(f"Loaded trading history: {df_trading.shape}")

        df_fin_ratios_raw = None
        try:
            fin_ratios_path = os.path.join(raw_data_dir, "financial_ratios.parquet")
            df_fin_ratios_raw = pd.read_parquet(fin_ratios_path)
            logger.info(f"Loaded financial ratios: {df_fin_ratios_raw.shape}")
        except FileNotFoundError:
            logger.warning(f"Financial ratios file not found at {fin_ratios_path}. Proceeding without it.")
        except Exception as e:
            logger.error(f"Error loading financial ratios: {e}", exc_info=True)

        df_gold_raw = None
        try:
            gold_path = os.path.join(raw_data_dir, "sjc_gold_data.parquet")
            df_gold_raw = pd.read_parquet(gold_path)
            logger.info(f"Loaded SJC gold data: {df_gold_raw.shape}")
        except FileNotFoundError:
            logger.warning(f"SJC gold data file not found at {gold_path}. Proceeding without it.")
        except Exception as e:
            logger.error(f"Error loading SJC gold data: {e}", exc_info=True)

        df_vn30_raw = None
        try:
            vn30_path = os.path.join(raw_data_dir, "vn30_index_data.parquet")
            df_vn30_raw = pd.read_parquet(vn30_path)
            logger.info(f"Loaded VN30 index data: {df_vn30_raw.shape}")
        except FileNotFoundError:
            logger.warning(f"VN30 index data file not found at {vn30_path}. Proceeding without it.")
        except Exception as e:
            logger.error(f"Error loading VN30 index data: {e}", exc_info=True)

    except FileNotFoundError as e:
        logger.error(f"Critical raw data file trading_history.parquet not found: {e}. Please run data collection first.")
        return
    except Exception as e:
        logger.error(f"Error loading critical raw data (trading_history.parquet): {e}", exc_info=True)
        return

    price_col_source = params_config.get('labeling', {}).get('price_col_source', 'avg_price')
    if price_col_source == 'avg_price' and 'high' in df_trading.columns and 'low' in df_trading.columns:
        df_trading['avg_price'] = (df_trading['high'] + df_trading['low']) / 2
        logger.info("Created 'avg_price' column from (high+low)/2 for trading history")
    if price_col_source == 'avg_price' and 'high' in df_vn30_raw.columns and 'low' in df_vn30_raw.columns:
        df_vn30_raw['avg_price'] = (df_vn30_raw['high'] + df_vn30_raw['low']) / 2
        logger.info("Created 'avg_price' column from (high+low)/2 for VN30 index")
    
    logger.info("Starting comprehensive feature engineering...")
    fe_params = params_config.get('feature_engineering', {})

    try:
        df_processed = generate_all_features(
            df_trading_processed=df_trading, # trading history data with avg_price col
            df_fin_ratios_raw=df_fin_ratios_raw,
            df_gold_raw=df_gold_raw,
            df_vn30_raw=df_vn30_raw,
            fe_params=fe_params
        )
        logger.info(f"Comprehensive feature engineering complete. Processed data shape: {df_processed.shape}")
    except Exception as e:
        logger.error(f"Error during comprehensive feature engineering: {e}", exc_info=True)
        return

    if df_processed is None or df_processed.empty:
        logger.error("Feature engineering resulted in an empty or None dataframe. Cannot proceed.")
        return

    logger.info("Separating latest records for inference...")
    df_processed.sort_values(by=['ticker', 'time'], ascending=[True, True], inplace=True)
    df_processed = add_dynamic_rolling_avg_price(df_processed, price_col_used=price_col_source, norm_days_shift=strategy)
    
    latest_records = []
    historical_data = []

    for _, group in df_processed.groupby('ticker'):
        if not group.empty:
            latest_records.append(group.iloc[-1:])
            if len(group) > 1:
                historical_data.append(group.iloc[:-1])
    
    df_latest_unlabeled = pd.concat(latest_records) if latest_records else pd.DataFrame(columns=df_processed.columns)
    df_historical = pd.concat(historical_data) if historical_data else pd.DataFrame(columns=df_processed.columns)

    if not df_latest_unlabeled.empty:
        latest_unlabeled_path = os.path.join(processed_data_dir, f"latest_unlabeled_T{strategy}.parquet")
        df_latest_unlabeled.to_parquet(latest_unlabeled_path, index=False)
        logger.info(f"Saved latest unlabeled records ({df_latest_unlabeled.shape}) to {latest_unlabeled_path}")
    else:
        logger.warning("No latest records found to save for inference.")

    if df_historical.empty:
        logger.warning("No historical data available after separating latest records. Cannot proceed with labeling.")
        return

    logger.info(f"Applying T+{strategy} labeling to historical data ({df_historical.shape})...")
    labeling_params = params_config.get('labeling', {})
    
    if price_col_source not in df_historical.columns:
        logger.error(f"Critical: price_col_source '{price_col_source}' not found in historical data columns: {df_historical.columns}. Cannot label.")
        return

    try:
        df_labeled = label_calc_MA_compare_norm_calendar(
            df=df_historical.copy(),
            price_col_used=price_col_source, 
            return_name=f"return_T{strategy}", 
            norm_days_shift=strategy, 
            keep_return=True
        )
        logger.info(f"Labeling complete. Labeled data shape: {df_labeled.shape}")

        labeled_data_path = os.path.join(processed_data_dir, f"labeled_data_T{strategy}.parquet")
        df_labeled.to_parquet(labeled_data_path, index=False)
        logger.info(f"Saved labeled data to {labeled_data_path}")

        # Update feature selection params
        if f"T{strategy}" not in params_config['feature_selection_params']:
            params_config['feature_selection_params'][f"T{strategy}"] = {}
        
        params_config['feature_selection_params'][f"T{strategy}"]["anchor_date"] = df_labeled["time"].max().strftime('%Y-%m-%d')
        span_label = (df_labeled["time"].max() - df_labeled["time"].min()).days
        params_config['feature_selection_params'][f"T{strategy}"]["train_days_for_selection"] = min(span_label, 120)
        params_config['feature_selection_params'][f"T{strategy}"]["iv_threshold"] = 0.02
        save_yaml(params_config, os.path.join(CONFIG_DIR, "params.yaml"))
        logger.info(f"Updated feature selection params for T+{strategy} in params.yaml, with anchor_date: {params_config['feature_selection_params'][f'T{strategy}']['anchor_date']}, train_days_for_selection: {params_config['feature_selection_params'][f'T{strategy}']['train_days_for_selection']}, iv_threshold: {params_config['feature_selection_params'][f'T{strategy}']['iv_threshold']}")

    except Exception as e:
        logger.error(f"Error during labeling process: {e}", exc_info=True)
        return

    logger.info(f"Preprocessing and labeling for T+{strategy} finished.")

if __name__ == "__main__":
    params_config_temp = load_yaml(os.path.join(CONFIG_DIR, "params.yaml"))
    if not params_config_temp:
        sys.exit(1)

    parser = argparse.ArgumentParser(description=f"Run preprocessing and labeling for a T+N strategy.")
    parser.add_argument("--strategy", type=int, required=True, 
                        help="The T+N value for the strategy (e.g., 2, 30, 90).")
    args = parser.parse_args()

    if args.strategy not in params_config_temp.get('strategies', [2, 30, 90]):
        logger.error(f"Invalid T+N value: {args.strategy}. Allowed values are {params_config_temp.get('strategies')}")
    else:
        main(args.strategy)
