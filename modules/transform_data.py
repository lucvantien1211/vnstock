import numpy as np
import pandas as pd
import re
import os
import sys
from datetime import timedelta

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)
sys.path.insert(0, ROOT_DIR)

from modules.utils import list_day_inbetween

#from vnstock import Vnstock
import logging

# Calculate pct_change for trading data
def trading_pct_change(df: pd.DataFrame, cols_to_calc: list, ticker_col="ticker", date_col="time", periods = [1, 2, 7, 30, 60]):
    df_copy = df.copy()
    try:
        df_copy.sort_values(by=[ticker_col, date_col], ascending=True, inplace=True)
        df_copy.reset_index(drop=True, inplace=True)
        for period in periods:
            new_cols_names = [f"{name}_pct_{period}D" for name in cols_to_calc]
            df_copy[new_cols_names] = df_copy.groupby(ticker_col)[cols_to_calc].transform(lambda x: x.pct_change(periods = period))
            # print(f"{new_cols_names} generated") # Kept for debug
        return df_copy
    except Exception as e:
        raise e
        

# Calculate pct_change for fundamental records
def fundamental_pct_change(df, col_name_list, ticker_col = "ticker", time_cols=["yearReport","lengthReport"], periods: list = [1]):
    df_copy = df.copy()
    try:
        for period in periods:
            new_colnames = [f"{col_name}_pct_{period}Q" for col_name in col_name_list]
            df_copy.sort_values([ticker_col] + time_cols, ascending=True,inplace=True)
            df_copy.reset_index(drop=True, inplace=True)
            df_copy[new_colnames] = df_copy.groupby("ticker")[col_name_list].transform(lambda x: x.pct_change(periods=period))
        return df_copy
    except Exception as e:
        raise e


# Generating Mapping indices for fundemental records
def generate_mapping_indices(df, ticker_col = "ticker", ori_map_cols = ["yearReport", "lengthReport"]):
    """Shift the mapping indices for each ticker back one quarter to prevent data leakage.

    Args:
        df (pd.DataFrame): Input DataFrame.
        ticker_col (str, optional): Ticker column name. Defaults to "ticker".
        ori_map_cols (list, optional): Original mapping columns for year and quarter/length. Defaults to ["yearReport", "lengthReport"].
    """
    df_copy = df.copy()
    df_copy.sort_values([ticker_col] + ori_map_cols, ascending=True, inplace=True)
    df_copy.reset_index(drop=True, inplace=True)
    new_colnames = [f"{col_name}_mapping" for col_name in ori_map_cols]
    def shift_back_quarter(row):
        if row["lengthReport"] == 4:
            new_length = 1
            new_year = row["yearReport"] + 1
        else:
            new_length = row["lengthReport"] + 1
            new_year = row["yearReport"]
        return pd.Series({"A": new_year, "B": new_length})
    df_copy[new_colnames] = df_copy[["yearReport", "lengthReport"]].apply(shift_back_quarter, axis=1)
    return df_copy
    
# Calculate pct_change for gold data
def gold_pct_change(df, col_name_list, time_col="time", periods: list = [1, 7, 30, 60]):
    df_copy = df.copy()
    df_copy.sort_values([time_col], ascending=True, inplace=True)
    df_copy.reset_index(drop=True, inplace=True)
    try:
        for period in periods:
            new_colnames = [f"{name}_pct_{period}D" for name in col_name_list]
            df_copy[new_colnames] = df_copy[col_name_list].transform(lambda x: x.pct_change(periods = period))
            # print(f"{new_colnames} generated") # Kept for debug
        return df_copy
    except Exception as e:
        raise e
    
# Calculating Exponential Moving Average Data
def cal_ewm(df, col_names, ticker_name = "ticker", time_col = "time", windows: list = [10,20,50]):
    df_copy = df.copy()
    df_copy.sort_values(by=[ticker_name,time_col], ascending=True, inplace=True)
    df_copy.reset_index(drop=True, inplace=True)
    if not isinstance(windows, (list, tuple)):
        windows = [windows]
    try:
        for window in windows:
                new_colnames = [f"{col_name}_ewm_{window}" for col_name in col_names]
                df_copy[new_colnames] = df_copy.groupby(ticker_name)[col_names].transform(lambda x: x.ewm(span=window, adjust=True).mean())
                # print(f"{new_colnames} generated") # Kept for debug
        return df_copy
    except Exception as e:
        raise e

# Calculating RSI for tickers
def cal_rsi(df, daily_close_return_col,  windows: list, ticker_col = "ticker", date_col = "time"):
    df_copy = df.copy()
    df_copy.sort_values(by=[ticker_col, date_col], ascending = True, inplace=True)
    if not isinstance(windows, (list, tuple)):
        windows = [windows]
    for window in windows:
        rsi_colname = f"{ticker_col}_rsi_{window}D"
        avg_gain = df_copy.groupby(ticker_col)[daily_close_return_col].transform(
            lambda x: x.where(x > 0, 0).rolling(window=window, min_periods=window).mean())
        avg_loss = df_copy.groupby(ticker_col)[daily_close_return_col].transform(
            lambda x: x.where(x < 0, 0).abs().rolling(window=window, min_periods=window).mean())
        # calculate rsi
        rs = avg_gain / avg_loss.replace(0, 1e-10)
        df_copy[rsi_colname] = 100 - 100 / (1 + rs)
        print(f"{rsi_colname} generated")
    return df_copy

# Calculate overnight price change 
def prev_overnight_price_change(df, ticker_col="ticker", date_col = "time", close_col="close", open_col="open"):
    df_copy = df.copy()

    df_copy.sort_values([ticker_col, date_col], ascending=True, inplace=True)
    shift_close_name = f"{ticker_col}_T-1_close"
    df_copy[shift_close_name] = df_copy.groupby(ticker_col)[close_col].transform(lambda x: x.shift(1))
    df_copy[f"{ticker_col}_ovn_price_pct_change"] = (df_copy[open_col] - df_copy[shift_close_name]) / df_copy[shift_close_name]
    df_copy.drop(columns=[shift_close_name], inplace=True)
    return df_copy

# Calculate rolling standard deviation & mean
def add_rolling_std_mean(df, ticker_col="ticker", date_col="time", close_col="close", vol_col="volume", avg_price_col="avg_price", windows=[5, 30, 60], ratio=True):
    df_copy = df.copy()
    df_copy.sort_values(by=[ticker_col, date_col], ascending=True, inplace=True)
    original_shape = df_copy.shape
    
    for col in [close_col, vol_col, avg_price_col]:
        print(f"PROCESSING {col}")
        for window in windows:
            df_copy[f"{col}_std_{window}"] = df_copy.groupby(ticker_col)[col].transform(lambda x: x.rolling(window=window, min_periods=window).std())
            print(f"{col}_std_{window} generated")
            df_copy[f"{col}_mean_{window}"] = df_copy.groupby(ticker_col)[col].transform(lambda x: x.rolling(window=window, min_periods=window).mean())
            print(f"{col}_mean_{window} generated")
            
        if ratio:
            sorted_windows = sorted(windows)
            for i in range(len(sorted_windows)):
                for j in range(i+1, len(sorted_windows)):
                    w_i = sorted_windows[i]
                    w_j = sorted_windows[j]
                    mean_ratio_name = f"{col}_mean_ratio_{w_i}_{w_j}"
                    std_ratio_name = f"{col}_std_ratio_{w_i}_{w_j}"
                    df_copy[mean_ratio_name] = df_copy[f"{col}_mean_{w_i}"] / df_copy[f"{col}_mean_{w_j}"]
                    print(f"{mean_ratio_name} generated")
                    df_copy[std_ratio_name] = df_copy[f"{col}_std_{w_i}"] / df_copy[f"{col}_std_{w_j}"]
                    print(f"{std_ratio_name} generated")

    print(f"Shape of df: {df_copy.shape}, added {df_copy.shape[1]-original_shape[1]} features")
    return df_copy

def calc_ratio(df, numerator_col, denominator_col, ticker_col="ticker", time_col = "time"):
    df_copy = df.copy()
    new_colname = f"{numerator_col}_{denominator_col}_ratio"
    df_copy[new_colname] = df_copy[numerator_col]/df_copy[denominator_col]
    print(f"{new_colname} generated")
    return df_copy


def generate_all_features(
    df_trading_processed: pd.DataFrame,
    df_fin_ratios_raw: pd.DataFrame = None,
    df_gold_raw: pd.DataFrame = None,
    df_vn30_raw: pd.DataFrame = None,
    fe_params: dict = None,
    logger=None
) -> pd.DataFrame:
    """Orchestrates the generation of all features.

    Args:
        df_trading_processed (pd.DataFrame): Trading data, potentially with avg_price.
        df_fin_ratios_raw (pd.DataFrame, optional): Raw financial ratios data. Defaults to None.
        df_gold_raw (pd.DataFrame, optional): Raw gold price data. Defaults to None.
        df_vn30_raw (pd.DataFrame, optional): Raw VN30 index data. Defaults to None.
        fe_params (dict, optional): Dictionary of feature engineering parameters. Defaults to None.
        logger (logging.Logger, optional): Logger instance. Defaults to None.

    Returns:
        pd.DataFrame: A single dataframe with all features.
    """

    if fe_params is None:
        fe_params = {}
        logger.warning("Feature engineering parameters ('fe_params') not provided. Using defaults.")

    if logger is None:
        logger = logging.getLogger(__name__)

    # --- 1. Process Individual DataFrames ---

    # Financial Ratios
    fin_params = fe_params.get('financial_ratios_params', {})
    if df_fin_ratios_raw is not None and fin_params.get('cols_to_calc_pct_change'):
        df_fin_ratios = fundamental_pct_change(
            df_fin_ratios_raw,
            col_name_list=fin_params['cols_to_calc_pct_change'],
            periods=fin_params.get('pct_change_periods', [1, 2, 4])
        )
        df_fin_ratios = generate_mapping_indices(df_fin_ratios)
        logger.info(f"Processed financial ratios. Shape: {df_fin_ratios.shape}")
    else:
        df_fin_ratios = None
        logger.info("SKIPPING financial ratios processing.")

    # Gold Data
    gold_params = fe_params.get('gold_data_params', {})
    if df_gold_raw is not None and gold_params.get('cols_to_calc_pct_change'):
        df_gold = gold_pct_change(
            df_gold_raw,
            col_name_list=gold_params['cols_to_calc_pct_change'],
            periods=gold_params.get('pct_change_periods', [1, 7, 30, 60, 90])
        )
        logger.info(f"Processed gold data. Shape: {df_gold.shape}")
    else:
        df_gold = None
        logger.info("SKIPPING gold data processing.")

    # VN30 Data
    vn30_params = fe_params.get('vn30_data_params', {})
    if df_vn30_raw is not None and vn30_params:
        df_vn30 = df_vn30_raw.copy()
        df_vn30 = cal_ewm(df_vn30, col_names=vn30_params['ewm_cols'], windows=vn30_params['ewm_windows'])
        df_vn30 = trading_pct_change(df_vn30, cols_to_calc=vn30_params['cols_to_calc_pct_change'], periods=vn30_params['pct_change_periods'])
        df_vn30 = cal_rsi(df_vn30, daily_close_return_col=vn30_params['rsi_col'], windows=vn30_params['rsi_windows'])
        df_vn30 = prev_overnight_price_change(df_vn30)
        # df_vn30 = add_rolling_std_mean(df_vn30, windows=vn30_params['rolling_stats_windows'])
        df_vn30 = df_vn30.add_prefix("vn30_").rename(columns={"vn30_time": "time", "vn30_ticker": "ticker"})
        logger.info(f"Processed VN30 data. Shape: {df_vn30.shape}")
    else:
        df_vn30 = None

    # --- 2. Feature Engineering on Primary Trading Data ---
    df_master = df_trading_processed.copy()
    logger.info(f"Starting feature engineering on primary trading data. Initial shape: {df_master.shape}")
    trading_params = fe_params.get('trading_data_params', {})
    if trading_params:
        df_master = cal_ewm(df_master, col_names=trading_params['ewm_cols'], windows=trading_params['ewm_windows'])
        df_master = trading_pct_change(df_master, cols_to_calc=trading_params['cols_to_calc_pct_change'], periods=trading_params['pct_change_periods'])
        df_master = cal_rsi(df_master, daily_close_return_col=trading_params['rsi_col'], windows=trading_params['rsi_windows'])
        df_master = prev_overnight_price_change(df_master)
        df_master = add_rolling_std_mean(df_master, windows=trading_params['rolling_stats_windows'])
        logger.info(f"Finished primary feature engineering. Shape: {df_master.shape}")

    # --- 3. Merge External Data Sources ---
    logger.info("Merging external data sources...")
    if df_vn30 is not None:
        df_master = pd.merge(df_master, df_vn30.drop(columns=['ticker']), how="left", on="time")
        logger.info(f"Shape after merging VN30 data: {df_master.shape}")
    if df_gold is not None:
        df_master = pd.merge(df_master, df_gold, how="left", on="time")
        logger.info(f"Shape after merging gold data: {df_master.shape}")
    if df_fin_ratios is not None:
        df_master['yearReport'] = pd.to_datetime(df_master['time']).dt.year
        df_master['lengthReport'] = pd.to_datetime(df_master['time']).dt.quarter
        df_fin_ratios.drop(columns=["yearReport", "lengthReport"], inplace=True, errors='ignore')
        df_master = pd.merge(df_master, df_fin_ratios, how="left", left_on=["yearReport", "lengthReport", "ticker"], right_on=["yearReport_mapping", "lengthReport_mapping", "ticker"])
        df_master.drop(columns=["yearReport", "lengthReport", "yearReport_mapping", "lengthReport_mapping"], inplace=True, errors='ignore')
        logger.info(f"Shape after merging financial ratios: {df_master.shape}")

    # --- 4. Further Processing: RSI Ratio ---
    if df_vn30 is not None:
        logger.info("Calculating RSI ratio between ticker and VN30...")
        rsi_windows = trading_params.get('rsi_windows', [])
        for window in rsi_windows:
            ticker_rsi_col = f"rsi_{window}"
            vn30_rsi_col = f"vn30_rsi_{window}"
            if ticker_rsi_col in df_master.columns and vn30_rsi_col in df_master.columns:
                df_master = calc_ratio(df_master, ticker_rsi_col, vn30_rsi_col)
        logger.info(f"Shape after calculating RSI ratio: {df_master.shape}")

    # # --- 5. Final Cleanup ---
    # final_params = fe_params.get('final_fe_params', {})
    # final_drop_cols = final_params.get('cols_to_drop_after_fe', [])
    # if final_drop_cols:
    #     cols_to_drop_existing = [col for col in final_drop_cols if col in df_master.columns]
    #     if cols_to_drop_existing:
    #         df_master.drop(columns=cols_to_drop_existing, inplace=True)
    #         logger.info(f"Dropped final columns: {cols_to_drop_existing}. Shape: {df_master.shape}")
    
    logger.info(f"Feature engineering complete. Final df_master shape: {df_master.shape}")
    return df_master


def add_dynamic_rolling_avg_price(df: pd.DataFrame, price_col_used: str, norm_days_shift: int, ticker_col = "ticker", date_col = "time"):
    df_copy = df.copy()
    df_copy.sort_values([ticker_col, date_col], inplace=True)
    
    unique_dates = df_copy[date_col].unique()
    bwd_dict = {d: len(list_day_inbetween(start_date=(pd.to_datetime(d) - timedelta(days=norm_days_shift)).strftime("%Y-%m-%d"), 
                                           end_date=d)) - 1
                for d in unique_dates}
    
    df_copy["trading_shift_bwd_window"] = df_copy[date_col].map(bwd_dict)

    def dynamic_rolling_mean(s, win_vals):
        
        res = s.copy()
        for i in range(len(s)):
            win = int(win_vals.iloc[i])
            if win > 0 and i + 1 >= win:
                res.iloc[i] = s.iloc[i - win + 1: i + 1].mean()
            else:
                res.iloc[i] = np.nan
        return res

    current_roll = df_copy.groupby(ticker_col)[price_col_used].apply(
        lambda s: dynamic_rolling_mean(s, df_copy.loc[s.index, "trading_shift_bwd_window"])
    ).reset_index(level=0, drop=True)
    current_rolling_colname = f"{norm_days_shift}_calendar_rolling_{price_col_used}"
    df_copy[current_rolling_colname] = current_roll
    df_copy.drop(columns=["trading_shift_bwd_window"], inplace=True)
    return df_copy
    


