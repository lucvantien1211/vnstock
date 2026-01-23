import os
import sys
import yaml
import argparse
import logging
import pandas as pd
import joblib
from datetime import datetime
import warnings
warnings.filterwarnings("ignore")
import pytz
VN_tz = pytz.timezone('Asia/Ho_Chi_Minh')

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[logging.StreamHandler()])
logger = logging.getLogger(__name__)

# Add the root directory to the Python path
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, root_path)
from modules.utils import load_yaml, save_yaml, estimate_next_day, list_day_inbetween
from services import telegram_notify as tgbot
LOG_DIR = os.path.join(root_path, "logs")

def run_inference(config_path: str, strategy: str):
    """Runs the inference pipeline for a given strategy.

    Args:
        config_path (str): Path to the configuration file.
        strategy (str): The trading strategy (e.g., 'T90').
    """
    ini_time = datetime.now(VN_tz)
    log_path = os.path.join(LOG_DIR, f"inference/T{strategy}_{ini_time.strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path))
    logger.info(f"Starting inference pipeline for strategy: {strategy}")

    # 1. Load Configurations
    params = load_yaml(config_path)
    data_params = params['data_params']
    base_cols = params['base_columns']

    # 2. Load Model and Relevant Features
    model_dir = os.path.join(data_params['model_dir'], f"T{strategy}")
    ideal_model = os.path.join(model_dir, 'hyper_tuned_model.joblib')
    if os.path.exists(ideal_model):
        model_path = ideal_model
    else:
        model_path = os.path.join(model_dir, 'model.joblib')

    if not os.path.exists(model_path):
        logger.error(f"Model not found at {model_path}. Please run the training pipeline first.")
        tgbot.send_telegram_error(
            f'<b>Error loading model for strategy {strategy}: </b>\n'
            f'  - <b>Function: </b> <code>run_inference.py</code>\n'
            f'  - <b>Message: </b> <code>Model not found at {model_path}</code>\n',
        )
        raise FileNotFoundError(f"Model not found at {model_path}")

    model = joblib.load(model_path)
    logger.info(f"Loaded model for strategy '{strategy}' from {model_path}")

    features_file = os.path.join(root_path, data_params['features_list_output_file'])
    features_config = load_yaml(features_file)
    rel_features = features_config[f"T{strategy}"]['relevant_features']
    logger.info(f"Loaded {len(rel_features)} relevant features for strategy '{strategy}'.")

    # 3. Load Latest Unlabeled Data
    unlabeled_file = os.path.join(root_path, data_params['processed_dir'], f"latest_unlabeled_T{strategy}.parquet")
    if not os.path.exists(unlabeled_file):
        logger.error(f"Unlabeled data file not found at: {unlabeled_file}")
        tgbot.send_telegram_error(
            f'<b>Error loading unlabeled data for strategy {strategy}: </b>\n'
            f'  - <b>Function: </b> <code>run_inference.py</code>\n'
            f'  - <b>Message: </b> <code>Unlabeled data file not found at: {unlabeled_file}</code>\n',
        )
        raise FileNotFoundError(f"Unlabeled data file not found at: {unlabeled_file}")

    df_unlabeled = pd.read_parquet(unlabeled_file)
    logger.info(f"Loaded unlabeled data from {unlabeled_file}. Shape: {df_unlabeled.shape}")

    if df_unlabeled.empty:
        logger.warning("Unlabeled data is empty. No inference to perform.")
        return

    # 4. Prepare Data for Inference
    id_cols = [col for col in [base_cols['ticker_col'], base_cols['date_col']] if col in df_unlabeled.columns]
    df_ids = df_unlabeled[id_cols].copy()

    missing_features = set(rel_features) - set(df_unlabeled.columns)
    if missing_features:
        logger.error(f"Missing required features in unlabeled data: {sorted(list(missing_features))}")
        raise ValueError(f"Missing features: {sorted(list(missing_features))}")

    X_inference = df_unlabeled[rel_features].copy()
    
    # # Handle potential NaNs in features, if any
    # if X_inference.isnull().values.any():
    #     logger.warning("NaNs found in inference features. Filling with 0.")
    #     X_inference.fillna(0, inplace=True)

    logger.info(f"Prepared inference data. Shape: {X_inference.shape}")

    # 5. Perform Inference
    logger.info("Performing inference...")
    predictions_proba = model.predict_proba(X_inference)[:, 1]
    logger.info("Inference complete.")

    # 6. Save Predictions
    df_predictions = df_ids
    df_predictions['prediction_proba'] = predictions_proba

    inference_output_dir = os.path.join(root_path, data_params['inference_output_dir'])
    os.makedirs(inference_output_dir, exist_ok=True)
    
    timestamp = ini_time.strftime('%Y-%m-%d_%H-%M-%S')
    predictions_filename = f"predictions_T{strategy}_{timestamp}.parquet"
    predictions_path = os.path.join(inference_output_dir, predictions_filename)
    
    df_predictions.to_parquet(predictions_path, index=False)
    logger.info(f"Saved predictions ({df_predictions.shape}) to {predictions_path}")

    logger.info(f"Inference pipeline for strategy {strategy} finished.")


def main():
    """Main function to run the script from the command line."""
    parser = argparse.ArgumentParser(description="Run the model inference pipeline.")
    parser.add_argument('--config', type=str, default='config/params.yaml', help='Path to the config file.')
    parser.add_argument('--strategy', type=int, required=True, help='Trading strategy (e.g., 90).')

    args = parser.parse_args()

    try:
        run_inference(config_path=os.path.join(root_path, args.config), strategy=args.strategy)
    except Exception as e:
        logger.error(f"An error occurred during the inference pipeline for strategy {args.strategy}: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

