import pandas as pd
import numpy as np
import sys
import os
from datetime import timedelta
import pandas_ta as ta
import glob

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)
sys.path.insert(0, ROOT_DIR)

from modules.utils import *
import logging
logger = logging.getLogger(__name__)

def pre_filter_adv(inference_df, trading_df, adv_window=7):
    """Pre-filter out all tickers where the ADV_7 days with min window = 3 contains more than three 0 volume days

    Args:
        inference_df (_type_): _description_
        trading_df (_type_): _description_
        adv_window (int, optional): _description_. Defaults to 7.
    """
    trading_df = trading_df.copy()
    inference_df = inference_df.copy()
    initial_n_tickers = inference_df["ticker"].nunique()
    tickers_for_inf = inference_df["ticker"].unique().tolist()
    logger.info(f"Initial number of tickers before ADV_7 pre-filtering: {initial_n_tickers}")

    trading_df = trading_df[trading_df["ticker"].isin(tickers_for_inf)].copy()
    trading_df.sort_values(by=["ticker", "time"], inplace=True, ascending=True)

    if "volume" not in trading_df.columns:
        raise ValueError("The trading_df must contain a 'volume' column.")

    # adv_7_cond = trading_df.groupby("ticker")["volume"].rolling(adv_window).agg(
    #     lambda x: (x<=0).sum()
    # ).reset_index()

    # only keep the latest record
    # adv_7_cond = adv_7_cond.groupby("ticker").tail(1).reset_index()

    trading_df_lim = trading_df.groupby("ticker").tail(adv_window).reset_index()
    adv_7_cond = trading_df_lim.groupby("ticker")["volume"].agg(
        lambda x: (x<=0).sum()
    ).reset_index()

    adv_7_cond.rename(columns={"volume": "adv_7"}, inplace=True)

    # filter out all tickers where the ADV_7 days with min window = 3 is not null
    adv_7_cond = adv_7_cond[(adv_7_cond["adv_7"].notnull()) & (adv_7_cond["adv_7"] <= 3)]
    valid_tickers = adv_7_cond["ticker"].unique().tolist()
    inference_df = inference_df[inference_df["ticker"].isin(valid_tickers)].copy()
    final_n_tickers = inference_df["ticker"].nunique()
    logger.info(f"After ADV_7 pre-filtering: {final_n_tickers}")
    logger.info(f"Filtered out {initial_n_tickers - final_n_tickers} tickers due to ADV_7 pre-filtering")
    return inference_df, trading_df[trading_df["ticker"].isin(valid_tickers)].copy(), valid_tickers
