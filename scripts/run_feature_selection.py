import os
import sys
import yaml
import argparse
import logging
import pandas as pd
from datetime import datetime, timedelta
import warnings 
warnings.filterwarnings("ignore")
import pytz
VN_tz = pytz.timezone('Asia/Ho_Chi_Minh')

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# Add the root directory to the Python path
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
LOG_DIR = os.path.join(root_path, "logs")
sys.path.insert(0, root_path)

from modules.utils import load_yaml, save_yaml, estimate_next_day
from modules.filter_relevant_features import calc_iv_return_rel_features


def run_feature_selection(config_path: str, strategy: int, logger: logging.Logger):
    """Runs the feature selection pipeline based on IV.

    Args:
        config_path (str): Path to the configuration file.
        strategy (int): The trading strategy (e.g., 90).
        logger (logging.Logger): Logger instance.
    """
    log_path = os.path.join(LOG_DIR, f"select_feats/T{strategy}_{datetime.now(VN_tz).strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path))
    logger.info(f"Starting feature selection for strategy: {strategy}")

    # Load Configuration
    params = load_yaml(config_path)
    fs_params = params['feature_selection_params'][f"T{strategy}"]
    data_params = params['data_params']
    
    # Load Processed & Labeled Data
    processed_dir = data_params['processed_dir']
    labeled_file = os.path.join(root_path, processed_dir, f"labeled_data_T{strategy}.parquet")
    
    if not os.path.exists(labeled_file):
        logger.error(f"Labeled data file not found at: {labeled_file}")
        raise FileNotFoundError(f"Labeled data file not found at: {labeled_file}")

    df_labeled = pd.read_parquet(labeled_file)
    logger.info(f"Loaded labeled data from {labeled_file}. Shape: {df_labeled.shape}")

    # Define Training Window for Feature Selection
    anchor_date = pd.to_datetime(fs_params['anchor_date'])
    days_back = fs_params['train_days_for_selection']
    start_date = estimate_next_day(anchor_date, - days_back)[0]
    start_date = pd.to_datetime(start_date)
    
    df_train = df_labeled[(df_labeled['time'] >= start_date) & (df_labeled['time'] <= anchor_date)].copy()
    logger.info(f"Training window for feature selection: {df_train['time'].min().date()} to {df_train['time'].max().date()}")

    if df_train.empty:
        logger.error("No data available in the selected training window for feature selection.")
        raise ValueError("No data available in the selected training window.")

    # Separate Features and Target
    base_cols = params['base_columns']
    cols_to_drop = [
        base_cols['ticker_col'],
        base_cols['date_col'],
        base_cols['label_col'],
        base_cols['future_return_col'][f"T{strategy}"]
    ] + base_cols.get('other_base_cols', [])

    X_train = df_train.drop(columns=cols_to_drop)
    y_train = df_train[base_cols['label_col']]
    logger.info(f"Prepared training set for IV calculation. Features: {X_train.shape[1]}, Samples: {X_train.shape[0]}")

    # Calculate IV and Filter Relevant Features
    iv_threshold = fs_params['iv_threshold']
    iv_df, rel_features = calc_iv_return_rel_features(df_train, X_train.columns, y_train.name, iv_threshold)
    logger.info(f"Selected {len(rel_features)} features with IV >= {iv_threshold}")
    logger.info(f"IV DataFrame:\n{iv_df}")

    # Save Relevant Features to YAML
    features_output_file = os.path.join(root_path, data_params['features_list_output_file'])
    os.makedirs(os.path.dirname(features_output_file), exist_ok=True)

    if os.path.exists(features_output_file):
        features_config = load_yaml(features_output_file) or {}
    else:
        features_config = {}

    features_config[f"T{strategy}"] = {
        'last_updated': datetime.now(VN_tz).strftime('%Y-%m-%d %H:%M:%S'),
        'relevant_features': rel_features
    }

    save_yaml(features_config, features_output_file)
    logger.info(f"Saved relevant features for strategy 'T{strategy}' to {features_output_file}")


def main():
    """Main function to run the script from the command line."""
    parser = argparse.ArgumentParser(description="Run feature selection based on Information Value.")
    parser.add_argument('--config', type=str, default='config/params.yaml', help='Path to the config file.')
    parser.add_argument('--strategy', type=int, required=True, help='Trading strategy (e.g., 90).')
    args = parser.parse_args()

    try:
        run_feature_selection(config_path=os.path.join(root_path, args.config), strategy=args.strategy, logger=logger)
    except Exception as e:
        logger.error(f"An error occurred during feature selection for strategy {args.strategy}: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
