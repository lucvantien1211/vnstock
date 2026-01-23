"""
Script to generate multi-period return data for stock analysis.

This script performs:
1. Load raw trading and auxiliary data
2. Feature engineering
3. Calculate returns for multiple time periods
4. Create labels based on return thresholds
5. Save processed data

Usage:
    python generate_multi_return_data.py --strategy 2 --config multi_return_config.yaml
"""

import os
import sys
import yaml
import argparse
import pandas as pd
import numpy as np
from datetime import timedelta
import warnings
warnings.filterwarnings("ignore")


def load_yaml(file_path):
    """Load YAML configuration file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def list_day_inbetween(start_date, end_date):
    """Get list of trading days between start and end date"""
    from modules.utils import list_day_inbetween as lib_list_day
    return lib_list_day(start_date, end_date)


def calculate_multi_period_returns_calendar(
    df: pd.DataFrame,
    periods_start_end: list,
    price_col_used: str,
    ticker_col="ticker",
    date_col="time"
):
    """
    Calculate returns for multiple time periods based on calendar days.
    
    Args:
        df: DataFrame with stock data
        periods_start_end: List of tuples (start_day, end_day) defining return periods
        price_col_used: Column name for price data
        ticker_col: Column name for ticker
        date_col: Column name for date
        
    Returns:
        DataFrame with calculated returns for all periods
    """
    print(f"\n[calculate_multi_period_returns_calendar] Processing {len(periods_start_end)} periods...")
    
    df_copy = df.copy().sort_values([ticker_col, date_col]).reset_index(drop=True)
    df_copy[date_col] = pd.to_datetime(df_copy[date_col])
    
    periods = [(f"return_T{start}_to_T{end}", start, end) for start, end in periods_start_end]
    print(f"  Return columns to create: {[p[0] for p in periods]}")
    
    unique_dates = df_copy[date_col].unique()
    
    def dynamic_shift(s, shift_vals):
        """Apply dynamic shift based on variable shift values"""
        res = s.copy()
        for i in range(len(s)):
            shift_val = int(shift_vals.iloc[i])
            if shift_val == 0:
                res.iloc[i] = s.iloc[i]
            elif shift_val > 0 and i + shift_val < len(s):
                res.iloc[i] = s.iloc[i + shift_val]
            else:
                res.iloc[i] = np.nan
        return res
    
    def dynamic_rolling_mean(s, win_vals):
        """Apply dynamic rolling mean based on variable window sizes"""
        res = s.copy()
        for i in range(len(s)):
            win = int(win_vals.iloc[i])
            if win == 0:
                res.iloc[i] = s.iloc[i]
            elif win > 0 and i + 1 >= win:
                res.iloc[i] = s.iloc[i - win + 1: i + 1].mean()
            else:
                res.iloc[i] = np.nan
        return res
    
    for return_col_name, start_cal_days, end_cal_days in periods:
        print(f"  Calculating {return_col_name}...")
        fwd_dict_start = {}
        fwd_dict_end = {}
        
        # Map calendar days to trading days
        for d in unique_dates:
            if start_cal_days == 0:
                fwd_trading_days_start = 0
            else:
                fwd_trading_days_start = len(list_day_inbetween(
                    start_date=d, 
                    end_date=(pd.to_datetime(d) + timedelta(days=start_cal_days)).strftime("%Y-%m-%d")
                )) - 1
            fwd_dict_start[d] = fwd_trading_days_start
            
            fwd_trading_days_end = len(list_day_inbetween(
                start_date=d, 
                end_date=(pd.to_datetime(d) + timedelta(days=end_cal_days)).strftime("%Y-%m-%d")
            )) - 1
            fwd_dict_end[d] = fwd_trading_days_end
        
        df_copy[f"trading_shift_start_{start_cal_days}"] = df_copy[date_col].map(fwd_dict_start)
        df_copy[f"trading_shift_end_{end_cal_days}"] = df_copy[date_col].map(fwd_dict_end)
        
        # Get price at T+start_cal_days
        shifted_start = df_copy.groupby(ticker_col, group_keys=False)[price_col_used].apply(
            lambda s: dynamic_shift(s, df_copy.loc[s.index, f"trading_shift_start_{start_cal_days}"])
        )
        start_shifted_col = f"T{start_cal_days}_shifted_{price_col_used}"
        df_copy[start_shifted_col] = shifted_start.reset_index(drop=True)
        
        start_rolling_mean = df_copy.groupby(ticker_col, group_keys=False)[start_shifted_col].apply(
            lambda s: dynamic_rolling_mean(s, df_copy.loc[s.index, f"trading_shift_start_{start_cal_days}"])
        )
        start_rolling_col = f"T{start_cal_days}_rolling_{price_col_used}"
        df_copy[start_rolling_col] = start_rolling_mean.reset_index(drop=True)
        
        # Get price at T+end_cal_days
        shifted_end = df_copy.groupby(ticker_col, group_keys=False)[price_col_used].apply(
            lambda s: dynamic_shift(s, df_copy.loc[s.index, f"trading_shift_end_{end_cal_days}"])
        )
        end_shifted_col = f"T{end_cal_days}_shifted_{price_col_used}"
        df_copy[end_shifted_col] = shifted_end.reset_index(drop=True)
        
        end_rolling_mean = df_copy.groupby(ticker_col, group_keys=False)[end_shifted_col].apply(
            lambda s: dynamic_rolling_mean(s, df_copy.loc[s.index, f"trading_shift_end_{end_cal_days}"])
        )
        end_rolling_col = f"T{end_cal_days}_rolling_{price_col_used}"
        df_copy[end_rolling_col] = end_rolling_mean.reset_index(drop=True)
        
        # Calculate return
        df_copy[return_col_name] = (df_copy[end_rolling_col] - df_copy[start_rolling_col]) / df_copy[start_rolling_col]
        
        # Clean up temporary columns
        cols_to_drop = [
            start_shifted_col, start_rolling_col,
            end_shifted_col, end_rolling_col,
            f"trading_shift_start_{start_cal_days}",
            f"trading_shift_end_{end_cal_days}"
        ]
        df_copy.drop(columns=cols_to_drop, inplace=True)
    
    print(f"✓ All periods calculated")
    return df_copy


def main():
    """Main execution function"""
    
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description='Generate multi-period return data for stock analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument(
        '--cur-dir',
        type=str,
        default='/Users/admin/Documents',
        help='Current working directory (default: /Users/admin/Documents)'
    )
    
    parser.add_argument(
        '--root-dir',
        type=str,
        default='training_model',
        help='Root directory for the project (default: training_model)'
    )
    
    parser.add_argument(
        '--strategy',
        type=int,
        default=2,
        help='Strategy number for labeling (T+strategy) (default: 2)'
    )
    
    parser.add_argument(
        '--config',
        type=str,
        default='multi_return_config.yaml',
        help='Path to YAML config file for periods and labeling (default: multi_return_config.yaml)'
    )
    
    parser.add_argument(
        '--price-col',
        type=str,
        default=None,
        help='Price column to use (default: from params.yaml or avg_price)'
    )
    
    parser.add_argument(
        '--output-suffix',
        type=str,
        default='',
        help='Suffix for output filename (default: empty)'
    )
    
    args = parser.parse_args()
    
    # Setup paths
    CUR_DIR = args.cur_dir
    ROOT_DIR = args.root_dir
    sys.path.insert(0, os.path.join(CUR_DIR, ROOT_DIR))
    
    from modules.utils import list_day_inbetween
    from modules.transform_data import generate_all_features, add_dynamic_rolling_avg_price
    
    CONFIG_DIR = os.path.join(CUR_DIR, ROOT_DIR, "config")
    
    print("="*70)
    print("MULTI-PERIOD RETURN DATA GENERATION")
    print("="*70)
    print(f"Current Directory: {CUR_DIR}")
    print(f"Root Directory: {ROOT_DIR}")
    print(f"Config Directory: {CONFIG_DIR}")
    print(f"Strategy: T+{args.strategy}")
    print(f"Config File: {args.config}")
    print("="*70)
    
    # Load multi-return config
    config_path = os.path.join(CUR_DIR, ROOT_DIR, args.config)
    if not os.path.exists(config_path):
        print(f"⚠ Config file not found: {config_path}")
        print(f"  Using default periods: [(0, 2), (1, 2), (1, 3)]")
        multi_config = {
            'periods_start_end': [[0, 2], [1, 2], [1, 3]],
            'labeling': {
                'label_col': 'return_T1_to_T3',
                'label_threshold': 0.03,
                'drop_label_col': False
            },
            'data_filtering': {
                'max_date': '2025-10-23'
            }
        }
    else:
        multi_config = load_yaml(config_path)
        print(f"✓ Loaded config from {config_path}")
    
    periods_start_end = [tuple(p) for p in multi_config.get('periods_start_end', [[0, 2], [1, 2], [1, 3]])]
    print(f"  Periods: {periods_start_end}")
    
    # Load standard configs
    paths_config = load_yaml(os.path.join(CONFIG_DIR, "paths.yaml"))
    params_config = load_yaml(os.path.join(CONFIG_DIR, "params.yaml"))
    
    raw_data_dir = os.path.join(CUR_DIR, ROOT_DIR, paths_config.get('data_raw_dir', 'stock_data/raw'))
    processed_data_dir = os.path.join(CUR_DIR, ROOT_DIR, paths_config.get('data_processed_dir', 'stock_data/processed'))
    os.makedirs(processed_data_dir, exist_ok=True)
    
    # ===== STEP 1: Load Raw Data =====
    print("\n" + "="*70)
    print("[STEP 1] Loading raw data...")
    print("="*70)
    
    trading_history_path = os.path.join(raw_data_dir, "trading_history.parquet")
    df_trading = pd.read_parquet(trading_history_path)
    df_trading['time'] = pd.to_datetime(df_trading['time'])
    print(f"✓ Loaded trading history: {df_trading.shape}")
    
    df_fin_ratios_raw = None
    try:
        fin_ratios_path = os.path.join(raw_data_dir, "financial_ratios.parquet")
        df_fin_ratios_raw = pd.read_parquet(fin_ratios_path)
        print(f"✓ Loaded financial ratios: {df_fin_ratios_raw.shape}")
    except Exception as e:
        print(f"⚠ Financial ratios not found, skipping... ({e})")
    
    df_gold_raw = None
    try:
        gold_path = os.path.join(raw_data_dir, "sjc_gold_data.parquet")
        df_gold_raw = pd.read_parquet(gold_path)
        print(f"✓ Loaded SJC gold data: {df_gold_raw.shape}")
    except Exception as e:
        print(f"⚠ SJC gold data not found, skipping... ({e})")
    
    df_vn30_raw = None
    try:
        vn30_path = os.path.join(raw_data_dir, "vn30_index_data.parquet")
        df_vn30_raw = pd.read_parquet(vn30_path)
        print(f"✓ Loaded VN30 index data: {df_vn30_raw.shape}")
    except Exception as e:
        print(f"⚠ VN30 index data not found, skipping... ({e})")
    
    # ===== STEP 2: Feature Engineering =====
    print("\n" + "="*70)
    print("[STEP 2] Feature engineering...")
    print("="*70)
    
    # Determine price column
    if args.price_col:
        price_col_source = args.price_col
    else:
        price_col_source = params_config.get('labeling', {}).get('price_col_source', 'avg_price')
    
    print(f"  Price column: {price_col_source}")
    
    if price_col_source == 'avg_price':
        if 'high' in df_trading.columns and 'low' in df_trading.columns:
            df_trading['avg_price'] = (df_trading['high'] + df_trading['low']) / 2
            print(f"  ✓ Created avg_price from high/low for trading data")
        if df_vn30_raw is not None and 'high' in df_vn30_raw.columns and 'low' in df_vn30_raw.columns:
            df_vn30_raw['avg_price'] = (df_vn30_raw['high'] + df_vn30_raw['low']) / 2
            print(f"  ✓ Created avg_price from high/low for VN30 data")
    
    fe_params = params_config.get('feature_engineering', {})
    df_processed = generate_all_features(
        df_trading_processed=df_trading,
        df_fin_ratios_raw=df_fin_ratios_raw,
        df_gold_raw=df_gold_raw,
        df_vn30_raw=df_vn30_raw,
        fe_params=fe_params
    )
    print(f"✓ Feature engineering complete: {df_processed.shape}")
    
    # ===== STEP 3: Calculate Multi-Period Returns =====
    print("\n" + "="*70)
    print(f"[STEP 3] Calculating multi-period returns for T+{args.strategy}...")
    print("="*70)
    
    df_processed.sort_values(by=['ticker', 'time'], ascending=[True, True], inplace=True)
    df_processed = add_dynamic_rolling_avg_price(
        df_processed, 
        price_col_used=price_col_source, 
        norm_days_shift=args.strategy
    )
    print(f"  ✓ Added dynamic rolling avg price")
    
    df_labeled = calculate_multi_period_returns_calendar(
        df_processed,
        periods_start_end,
        price_col_used=price_col_source,
        ticker_col="ticker",
        date_col="time"
    )
    print(f"✓ Multi-period returns calculated: {df_labeled.shape}")
    
    # ===== STEP 4: Create Label =====
    print("\n" + "="*70)
    print("[STEP 4] Creating labels...")
    print("="*70)
    
    # Apply date filtering
    max_date = multi_config.get('data_filtering', {}).get('max_date')
    if max_date:
        print(f"  Filtering data up to {max_date}...")
        df_labeled = df_labeled[df_labeled["time"] <= max_date]
        print(f"  ✓ Data filtered: {df_labeled.shape}")
    
    # Create labels
    label_config = multi_config.get('labeling', {})
    label_col = label_config.get('label_col', 'return_T1_to_T3')
    label_threshold = label_config.get('label_threshold', 0.03)
    drop_label_col = label_config.get('drop_label_col', False)
    
    print(f"  Label column: {label_col}")
    print(f"  Label threshold: {label_threshold}")
    
    if label_col not in df_labeled.columns:
        print(f"⚠ Warning: Label column '{label_col}' not found in data!")
        print(f"  Available return columns: {[c for c in df_labeled.columns if c.startswith('return_')]}")
    else:
        df_labeled.dropna(subset=[label_col], inplace=True)
        df_labeled["label"] = (df_labeled[label_col] >= label_threshold).astype(int)
        print(f"✓ Labels created: {df_labeled.shape}")
        print(f"  Label distribution:")
        for lbl, count in df_labeled['label'].value_counts().items():
            pct = count / len(df_labeled) * 100
            print(f"    {lbl}: {count:,} ({pct:.2f}%)")
        
        if drop_label_col:
            df_labeled.drop(columns=[label_col], inplace=True)
            print(f"  ✓ Dropped label column: {label_col}")
    
    # ===== STEP 5: Save Labeled Data =====
    print("\n" + "="*70)
    print("[STEP 5] Saving labeled data...")
    print("="*70)
    
    output_filename = f"labeled_data_multiperiod_T{args.strategy}"
    if args.output_suffix:
        output_filename += f"_{args.output_suffix}"
    output_filename += ".parquet"
    
    labeled_data_path = os.path.join(processed_data_dir, output_filename)
    df_labeled.to_parquet(labeled_data_path, index=False)
    print(f"✓ Saved to: {labeled_data_path}")
    print(f"  Final shape: {df_labeled.shape}")
    print(f"  Date range: {df_labeled['time'].min()} to {df_labeled['time'].max()}")
    
    print("\n" + "="*70)
    print("COMPLETED SUCCESSFULLY!")
    print("="*70)


if __name__ == "__main__":
    main()
