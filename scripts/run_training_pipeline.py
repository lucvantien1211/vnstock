import os
import sys
from sklearn.model_selection import StratifiedKFold
import yaml
import argparse
import logging
import pandas as pd
import numpy as np
import joblib
import lightgbm as lgb
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
from skopt import BayesSearchCV
from skopt.space import Real, Categorical, Integer
from sklearn.metrics import classification_report, roc_auc_score
import logging
import pytz
VN_tz = pytz.timezone('Asia/Ho_Chi_Minh')

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(filename)s - %(levelname)s - %(message)s',
                    datefmt='%Y-%m-%d %H:%M:%S',
                    handlers=[logging.StreamHandler(sys.stdout)])
logger = logging.getLogger(__name__)

# Add the root directory 
root_path = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, root_path)
LOG_DIR = os.path.join(root_path, "logs")

from modules.utils import load_yaml, save_yaml, estimate_next_day

def run_training_pipeline(config_path: str, strategy: int, logger: logging.Logger, hypertune: bool):
    """Runs the model training pipeline for a given strategy.

    Args:
        config_path (str): Path to the configuration file.
        strategy (int): The trading strategy (e.g., 90).
        logger (logging.Logger): Logger instance.
    """
    ini_time = datetime.now(VN_tz)
    log_path = os.path.join(LOG_DIR, f"train_model/T{strategy}_{ini_time.strftime('%Y-%m-%d_%H-%M-%S')}.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    logger.addHandler(logging.FileHandler(log_path))
    logger.info(f"Starting training pipeline for strategy: {strategy}")

    # Load Configurations
    params = load_yaml(config_path)
    data_params = params['data_params']
    hyper_tuning_params = params['hyper_tuning']
    model_params = params['model']['lightgbm']
    base_cols = params['base_columns']

    # Load Relevant Features
    features_file = os.path.join(root_path, data_params['features_list_output_file'])
    if not os.path.exists(features_file):
        logger.error(f"Features file not found at {features_file}. Please run feature selection first.")
        raise FileNotFoundError(f"Features file not found at {features_file}")

    features_config = load_yaml(features_file)
    if f"T{strategy}" not in features_config or 'relevant_features' not in features_config[f"T{strategy}"]:
        logger.error(f"Relevant features for strategy 'T{strategy}' not found in {features_file}.")
        raise KeyError(f"Relevant features for strategy 'T{strategy}' not found.")
    
    rel_features = features_config[f"T{strategy}"]['relevant_features']
    logger.info(f"Loaded {len(rel_features)} relevant features for strategy 'T{strategy}'.")

    # Load Labeled Data
    labeled_file = os.path.join(root_path, data_params['processed_dir'], f"labeled_data_T{strategy}.parquet")
    if not os.path.exists(labeled_file):
        logger.error(f"Labeled data file not found at: {labeled_file}")
        raise FileNotFoundError(f"Labeled data file not found at: {labeled_file}")

    df_labeled = pd.read_parquet(labeled_file)
    df_labeled.dropna(subset=[base_cols['label_col']], inplace=True)
    logger.info(f"Loaded and cleaned labeled data from {labeled_file}. Shape: {df_labeled.shape}")

    if df_labeled.empty:
        logger.error("Labeled data is empty after dropping NaNs. Cannot proceed.")
        raise ValueError("Labeled data is empty after dropping NaNs.")

    # Split Data into Training and Validation Sets
    df_labeled[base_cols['date_col']] = pd.to_datetime(df_labeled[base_cols['date_col']])
    last_date = df_labeled[base_cols['date_col']].max()
    val_period_days = hyper_tuning_params['validation_period_days'][f"T{strategy}"]
    validation_split_date = estimate_next_day(last_date, -val_period_days)[0]
    validation_split_date = pd.to_datetime(validation_split_date)

    train_df = df_labeled[df_labeled[base_cols['date_col']] < validation_split_date]
    val_df = df_labeled[df_labeled[base_cols['date_col']] >= validation_split_date]

    if train_df.empty or val_df.empty:
        logger.error("Training or validation set is empty. Check data and split date.")
        raise ValueError("Training or validation set is empty.")

    X_train, y_train = train_df[rel_features], train_df[base_cols['label_col']]
    X_val, y_val = val_df[rel_features], val_df[base_cols['label_col']]
    logger.info(f"Training set size: {X_train.shape[0]}, Validation set size: {X_val.shape[0]}")

    # Hyperparameter Tuning with BayesSearchCV
    logger.info("Starting hyperparameter tuning with BayesSearchCV...")
    search_spaces = {}
    for param, details in model_params['search_spaces'].items():
        space_type = details['type']
        args = details.get('args', [])
        kwargs = details.get('kwargs', {})
        if space_type == 'Real':
            search_spaces[param] = Real(*args, **kwargs)
        elif space_type == 'Integer':
            search_spaces[param] = Integer(*args, **kwargs)
        elif space_type == 'Categorical':
            search_spaces[param] = Categorical(*args, **kwargs)

    # Calculate scale_pos_weight to handle class imbalance
    negative_count_final = np.sum(y_train == 0)
    positive_count_final = np.sum(y_train == 1)
    scale_pos_weight_final = negative_count_final / positive_count_final
    search_spaces['scale_pos_weight'] = (scale_pos_weight_final,)

    fit_params = {
        "eval_set": [(X_train, y_train), (X_val, y_val)],
        "eval_metric": hyper_tuning_params.get("eval_metric", "auc"),
        "callbacks": [
            lgb.early_stopping(hyper_tuning_params.get("early_stopping_rounds", 20)),
            lgb.log_evaluation(period=0),
        ]
    }

    if hypertune:
        lgbm_estimator = lgb.LGBMClassifier(**model_params['base_model_args'])
        cv = StratifiedKFold(n_splits=hyper_tuning_params['cv_folds'], shuffle=True, random_state=42)
        
        bayes_search = BayesSearchCV(
            estimator=lgbm_estimator,
            search_spaces=search_spaces,
            n_iter=hyper_tuning_params['n_iter_bayes'],
            cv=cv,
            n_jobs=-1,
            verbose=1,
            scoring=hyper_tuning_params['scoring_metric'],
            random_state=model_params['base_model_args'].get('random_state', 42)
    )

        bayes_search.fit(X_train, y_train, **fit_params)
        best_params = bayes_search.best_params_
        logger.info(f"Best hyperparameters found: {best_params}")

        best_lgbm_searched = bayes_search.best_estimator_
        lgb_eval_searched_results = best_lgbm_searched.evals_result_

        plt.figure(figsize=(10, 6))
        plt.plot(lgb_eval_searched_results['training']['auc'], label='Train AUC')
        plt.plot(lgb_eval_searched_results['valid_1']['auc'], label='Valid AUC')
        plt.xlabel('Boosting Iterations')
        plt.ylabel('ROC AUC')
        plt.title('LightGBM Training ROC AUC')
        plt.legend()
        save_dir = os.path.join(LOG_DIR, f"train_model/figs/hypertuned_train_valid_{ini_time.strftime('%Y-%m-%d_%H-%M-%S')}.png")
        os.makedirs(os.path.dirname(save_dir), exist_ok=True)
        plt.savefig(save_dir)
        plt.close()
        logger.info("Saved hypertuned_train_valid to LOG_DIR")
    else:
        best_params = model_params['base_model_args']
        logger.info("Hyperparameter tuning skipped. Using default hyperparameters.")

    # Train Final Model
    logger.info("Training final model with best hyperparameters on the full training set...")
    final_model_params = {**model_params['base_model_args'], **best_params}
    final_model = lgb.LGBMClassifier(**final_model_params)
    final_model.fit(X_train, y_train, **fit_params)
    logger.info("Final model training complete.")

    # Evaluate on Validation Set
    logger.info("Evaluating model on the validation set...")
    y_pred_val = final_model.predict(X_val)
    y_proba_val = final_model.predict_proba(X_val)[:, 1]
    report = classification_report(y_val, y_pred_val)
    val_roc_auc = roc_auc_score(y_val, y_proba_val)
    logger.info(f"Validation Set Classification Report (T{strategy}):\n{report}")
    logger.info(f"Validation Set ROC AUC (T{strategy}): {val_roc_auc:.4f}")

    # Save Model and Artifacts
    model_dir = os.path.join(root_path,data_params['model_dir'], f"T{strategy}")
    os.makedirs(model_dir, exist_ok=True)

    model_path = os.path.join(model_dir, "model.joblib" if not hypertune else "hyper_tuned_model.joblib")
    joblib.dump(final_model, model_path)
    logger.info(f"Saved trained model to {model_path}")

    best_params_path = os.path.join(model_dir, "best_params.yaml" if not hypertune else "hyper_tuned_best_params.yaml")
    if hypertune:
        save_yaml(dict(best_params), best_params_path)
        logger.info(f"Saved best hyperparameters to {best_params_path}")
    else:
        logger.info("Hyperparameter tuning skipped. Best hyperparameters not saved.")
    logger.info(f"Training pipeline for strategy T{strategy} finished.")


def main():
    """Main function to run the training pipeline from the command line."""
    parser = argparse.ArgumentParser(description="Run the model training pipeline.")
    parser.add_argument('--config', type=str, default='config/params.yaml', help='Path to the config file.')
    parser.add_argument('--strategy', type=int, required=True, help='Trading strategy (e.g., 90).')
    parser.add_argument('--hypertune', action='store_true', help='Whether to perform hyperparameter tuning.')
    args = parser.parse_args()
    try:
        run_training_pipeline(config_path=os.path.join(root_path, args.config), strategy=args.strategy, logger=logger, hypertune=args.hypertune)
    except Exception as e:
        logger.error(f"An error occurred during the training pipeline for strategy {args.strategy}: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
