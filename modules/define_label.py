import pandas as pd
import numpy as np
import sys
import os
from datetime import timedelta

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)
sys.path.insert(0, ROOT_DIR)

from modules.utils import list_day_inbetween

def label_calc(df: pd.DataFrame, ticker_return: str, return_name: str, shift_window=30, ticker_col = "ticker", date_col = "time",  threshold=0.03, keep_return=False):
    df_copy = df.copy()
    df_copy.sort_values([ticker_col, date_col], ascending=True, inplace=True)
    print(f"Processing label on {ticker_return}")
    df_copy[return_name] = df_copy.groupby(ticker_col)[ticker_return].transform(lambda x: x.shift(-shift_window))

    if threshold < 0:
        raise ValueError("outperformance must be positive")
    else:
        df_copy.dropna(subset=[return_name], axis=0, inplace=True)
        df_copy["label"] = (df_copy[return_name] >= threshold).astype(int)
        label_rate = df_copy["label"].mean()
        if keep_return == False:
            df_copy.drop(columns=[return_name], inplace=True)
        else:
            pass
        return df_copy

def label_calc_MA_compare(df: pd.DataFrame, ticker_return: str, return_name: str, shift_window=30, ticker_col = "ticker", date_col = "time",  threshold=0.03, keep_return=False):
    df_copy = df.copy()
    df_copy.sort_values([ticker_col, date_col], ascending=True, inplace=True)
    print(f"Processing label on {ticker_return}")
    df_copy[f"shifted_{ticker_return}"] = df_copy.groupby(ticker_col)[ticker_return].transform(lambda x: x.shift(-shift_window))

    df_copy[return_name] = (df_copy[f"shifted_{ticker_return}"] - df_copy[ticker_return])/df_copy[ticker_return]

    if threshold < 0:
        raise ValueError("outperformance must be positive")
    else:
        df_copy.dropna(subset=[return_name], axis=0, inplace=True)
        df_copy["label"] = (df_copy[return_name] >= threshold).astype(int)
        shape_org = df_copy.shape[1]
        df_copy.drop(columns=[f"shifted_{ticker_return}"], inplace=True)
        if shape_org - df_copy.shape[1] !=1:
            raise ValueError("Data leakage: shifted column not dropped as expected.")

        label_rate = df_copy["label"].mean()
        if keep_return == False:
            df_copy.drop(columns=[return_name], inplace=True)
        else:
            pass
        return df_copy
    
def label_calc_MA_compare_norm_calendar(df: pd.DataFrame, price_col_used: str, return_name: str, norm_days_shift: int, ticker_col = "ticker", date_col = "time", keep_return=False):
    df_copy = df.copy()
    map_strategy_thres = {
        2: 0.03,
        30: 0.03,
        90: 0.05
    }
    threshold = map_strategy_thres[norm_days_shift]
    df_copy.sort_values([ticker_col, date_col], inplace=True)
    
    unique_dates = df_copy[date_col].unique()
    fwd_dict = {d: len(list_day_inbetween(start_date=d, 
                                           end_date=(pd.to_datetime(d) + timedelta(days=norm_days_shift)).strftime("%Y-%m-%d"))) - 1
                for d in unique_dates}
    # bwd_dict = {d: len(list_day_inbetween(start_date=(pd.to_datetime(d) - timedelta(days=norm_days_shift)).strftime("%Y-%m-%d"), 
    #                                        end_date=d)) - 1
    #             for d in unique_dates}
    
    df_copy["trading_shift_fwd_window"] = df_copy[date_col].map(fwd_dict)
    # df_copy["trading_shift_bwd_window"] = df_copy[date_col].map(bwd_dict)

    def dynamic_shift(s, shift_vals):
        res = s.copy()
        for i in range(len(s)):
            shift_val = int(shift_vals.iloc[i])

            if shift_val > 0 and i + shift_val < len(s):
                res.iloc[i] = s.iloc[i + shift_val]
            else:
                res.iloc[i] = np.nan
        return res

    shifted = df_copy.groupby(ticker_col)[price_col_used].apply(
        lambda s: dynamic_shift(s, df_copy.loc[s.index, "trading_shift_fwd_window"])
    ).reset_index(level=0, drop=True)
    df_copy[f"T{norm_days_shift}_shifted_{price_col_used}"] = shifted

    def dynamic_rolling_mean(s, win_vals):
        
        res = s.copy()
        for i in range(len(s)):
            win = int(win_vals.iloc[i])
            if win > 0 and i + 1 >= win:
                res.iloc[i] = s.iloc[i - win + 1: i + 1].mean()
            else:
                res.iloc[i] = np.nan
        return res

    # current_roll = df_copy.groupby(ticker_col)[price_col_used].apply(
    #     lambda s: dynamic_rolling_mean(s, df_copy.loc[s.index, "trading_shift_bwd_window"])
    # ).reset_index(level=0, drop=True)
    current_rolling_colname = f"{norm_days_shift}_calendar_rolling_{price_col_used}"
    # df_copy[current_rolling_colname] = current_roll

    shifted_roll = df_copy.groupby(ticker_col)[f"T{norm_days_shift}_shifted_{price_col_used}"].apply(
        lambda s: dynamic_rolling_mean(s, df_copy.loc[s.index, "trading_shift_fwd_window"])
    ).reset_index(level=0, drop=True)
    TN_roll_col = f"{norm_days_shift}_calendar_rolling_shifted_{price_col_used}"
    df_copy[TN_roll_col] = shifted_roll

    df_copy[return_name] = (df_copy[TN_roll_col] - df_copy[current_rolling_colname]) / df_copy[current_rolling_colname]

    if threshold < 0:
        raise ValueError("outperformance must be positive")
    else:
        df_copy.dropna(subset=[return_name, f"T{norm_days_shift}_shifted_{price_col_used}"], axis=0, inplace=True)
        df_copy["label"] = (df_copy[return_name] >= threshold).astype(int)
        shape_org = df_copy.shape[1]
        cols_to_drop = [TN_roll_col, "trading_shift_fwd_window", f"T{norm_days_shift}_shifted_{price_col_used}"]
        df_copy.drop(columns=cols_to_drop, inplace=True)
        if shape_org - df_copy.shape[1] != len(cols_to_drop):
            raise ValueError("Data leakage: intermediate columns not dropped as expected.")

        if keep_return == False:
            df_copy.drop(columns=[return_name], inplace=True)
        else:
            pass
        return df_copy