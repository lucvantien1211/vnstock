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

def load_model_pred(strategy: int):
    # Load latest model prediction
    data_params = load_yaml(os.path.join(ROOT_DIR, "config", "params.yaml"))
    output_path = os.path.join(ROOT_DIR, data_params["data_params"]["inference_output_dir"])
    strategies_pred = [f for f in glob.glob(os.path.join(output_path, "*.parquet")) if f"T{strategy}" in f]
    latest_file = max(strategies_pred, key=extract_ts)
    logger.info(f"Latest prediction file for strategy T{strategy} is {latest_file}")
    pred_proba_df = pd.read_parquet(latest_file)
    if pred_proba_df.empty:
        logger.warning(f"No data found in {latest_file} for strategy T{strategy}")
        return pd.DataFrame()
    else:
        return pred_proba_df

def suggest_entry_price(ticker_name: str, trading_df: pd.DataFrame, strategy: int, atr_alpha: float = 0.5, method: str = "atr"):
    """
    Suggest entry price and atr14 based on the method
    
    Args:
        ticker_name (str): Ticker name
        trading_df (pd.DataFrame): Trading data
        atr_alpha (float, optional): ATR alpha. Defaults to 0.5.
        method (str, optional): Method to suggest entry price. Defaults to "atr".
    """
    if method == "atr":
        df_ticker = trading_df[trading_df["ticker"] == ticker_name].copy()
        df_ticker.sort_values(by="time", ascending=True, inplace=True)
        # Tính ATR14
        df_ticker["atr14"] = ta.atr(high=df_ticker["high"], low=df_ticker["low"], close=df_ticker["close"], length=14)
        df_ticker["atr14"] = df_ticker["atr14"].fillna(method="bfill").fillna(method="ffill")

        # Fallback ATR5
        df_ticker["atr5"] = ta.atr(high=df_ticker["high"], low=df_ticker["low"], close=df_ticker["close"], length=5)
        df_ticker["atr5"] = df_ticker["atr5"].fillna(method="bfill").fillna(method="ffill")

        val = df_ticker["atr14"].iloc[-1]
        if val is None or (isinstance(val, (int, float)) and pd.isna(val)):
            logger.warning(f"Latest ATR14 for {ticker_name} is NaN, using ATR5 as fallback")
            val = df_ticker["atr5"].iloc[-1]

            # Entry (ATR5 pullback)
            df_ticker["avg_price"] = df_ticker[["high", "low"]].mean(axis=1)
            df_ticker["entry_price"] = df_ticker["avg_price"] - df_ticker["atr5"] * atr_alpha
            sugg_entry_price_lower = df_ticker["entry_price"].iloc[-1]*1000
        else:
            # Entry (ATR14 pullback)
            df_ticker["avg_price"] = df_ticker[["high", "low"]].mean(axis=1)
            df_ticker["entry_price"] = df_ticker["avg_price"] - df_ticker["atr14"] * atr_alpha
            sugg_entry_price_lower = df_ticker["entry_price"].iloc[-1]*1000

        latest_atr = float(val) * 1000 if val is not None and not pd.isna(val) else None
    elif method == "mid3":
        df_ticker = trading_df[trading_df["ticker"] == ticker_name].copy()
        df_ticker.sort_values(by="time", ascending=True, inplace=True)
        df_ticker["avg_price"] = df_ticker[["high", "low"]].mean(axis=1)
        df_ticker["entry_price"] = df_ticker["avg_price"].rolling(window=3).mean()
        sugg_entry_price_lower = df_ticker["entry_price"].iloc[-1]*1000

    latest_avg_price = df_ticker["avg_price"].iloc[-1]*1000
    logger.info(f"Latest average price: {latest_avg_price}")
    latest_top5pct_return = pd.read_csv(os.path.join(ROOT_DIR, f'models/T{strategy}/rolling_return_by_pct.csv')).iloc[0]['avg_return_top_5pct']
    logger.info(f"Latest top 5% return for strategy T{strategy}: {latest_top5pct_return}")
    sugg_entry_price_lower_bound = sugg_entry_price_lower
    sugg_entry_price_upper_bound = latest_avg_price * (1 + latest_top5pct_return*0.5)
    return sugg_entry_price_lower_bound, sugg_entry_price_upper_bound, latest_atr

def estimate_target_stop(trading_df: pd.DataFrame, ticker_name: str, actual_entry_price: float, strategy: int):
    """ Estimate target and stop prices based on the strategy

    Args:
        trading_df (pd.DataFrame): Trading data
        ticker_name (str): Ticker name
        actual_entry_price (float): Actual entry price that actually matched the market
        strategy (int): Strategy number (2, 30, 90)

    Returns:
        tuple: (p_target, p_stop, cur_price)
        p_target: Target price
        p_stop: Stop price
        cur_price: Current price based on the latest average price (high + low) / 2
    """
    df_ticker = trading_df[trading_df["ticker"] == ticker_name].copy()
    df_ticker.sort_values(by="time", ascending=True, inplace=True)
    # Tính ATR14
    df_ticker["atr14"] = ta.atr(high=df_ticker["high"], low=df_ticker["low"], close=df_ticker["close"], length=14)
    df_ticker["atr14"] = df_ticker["atr14"].fillna(method="bfill").fillna(method="ffill")

    if pd.isna(df_ticker["atr14"].iloc[-1]):
        df_ticker.at[df_ticker.index[-1], "atr14"] = actual_entry_price * 0.01 # fallback

    df_ticker["avg_price"] = df_ticker[["high", "low"]].mean(axis=1)
    atr_14 = df_ticker["atr14"].iloc[-1]*1000
    cur_price = df_ticker["avg_price"].iloc[-1]*1000
    
    thresh_strategy_map = {
        "label_threshold": {
            2: 0.03,
            30: 0.03,
            90: 0.05
        },
        "beta_atr": {
            2: 1,
            30: 1.5,
            90: 2
        }
    }

    csv = pd.read_csv(os.path.join(ROOT_DIR, f"models/T{strategy}/rolling_return_by_pct.csv"))
    rolling_return = float(csv.iloc[0:3][f"avg_return_top_5pct"].mean())
    thresh_strategy_map["label_threshold"][strategy] = rolling_return
    
    p_target = actual_entry_price * (1 + thresh_strategy_map["label_threshold"][strategy])
    p_stop = actual_entry_price - thresh_strategy_map["beta_atr"][strategy] * atr_14
    return p_target, p_stop, cur_price, atr_14

def suggest_buy_size(trading_df: pd.DataFrame, strategy: int, ticker_name: str, p_entry: float, nav: float, batch_size: int = 100, adv_window: int = 5, use_kelly = False):
    """
    Suggest buy size
    
    Args:
        trading_df (pd.DataFrame): Trading data
        strategy (int): Strategy
        ticker_name (str): Ticker name
        nav (float): NAV
        p_entry (float): Entry price
        batch_size (int, optional): Batch size. Defaults to 100.
        adv_window (int, optional): Adv window. Defaults to 5.
    """
    p_target, p_stop, cur_price, _ = estimate_target_stop(trading_df, ticker_name, p_entry, strategy)
    logger.info(f"p_target: {p_target}, p_stop: {p_stop}, cur_price: {cur_price}")

    # Load latest model prediction
    pred_proba_df = load_model_pred(strategy)
    pred_proba = pred_proba_df[pred_proba_df["ticker"] == ticker_name]["prediction_proba"].iloc[-1]

    # Fixed Risk (default 15% NAV)
    acc_risk = 0.15 * nav
    Q_raw = acc_risk / (p_entry - p_stop)
    # Q_batch = np.floor(Q_raw/batch_size)*batch_size
    Q_batch = np.floor(Q_raw)

    # Liquidity - pick 10%
    df_ticker = trading_df[trading_df["ticker"] == ticker_name].copy()
    df_ticker.sort_values(by="time", ascending=True, inplace=True)

    adv_5 = df_ticker["volume"].rolling(window=adv_window, min_periods=3).mean()
    latest_adv_5 = adv_5.iloc[-1]
    Q_liquid = np.floor(0.1 * latest_adv_5)

    if use_kelly:
        # Fractional Kelly:
        RR = (p_target - p_stop) / (p_entry - p_stop)
        f_frac_kelly = 1*(pred_proba - (1-pred_proba)/RR) # Full kelly
        Q_frac_kelly = np.floor((f_frac_kelly * nav)/p_entry)

        # Final Q
        logger.info(f"ticker {ticker_name} - Q_batch: {Q_batch}, Q_liquid: {Q_liquid}, Q_kelly: {Q_frac_kelly}")
        if pd.isna(Q_frac_kelly):
            Q_final = np.min([Q_batch, Q_liquid])
        else:
            Q_final = np.min([Q_batch, Q_liquid, Q_frac_kelly])
    else:
        logger.info(f"ticker {ticker_name} - Q_batch: {Q_batch}, Q_liquid: {Q_liquid}")
        Q_final = np.min([Q_batch, Q_liquid])

    Q_batch_final = int(Q_final // batch_size * batch_size) if pd.isna(Q_final) == False else 0

    # nếu Q_final quá lớn (Hơn NAV/p_entry) thì set về NAV/p_entry
    max_possible_qty = nav / p_entry
    max_possible_qty = int(max_possible_qty // batch_size * batch_size)
    if Q_batch_final > max_possible_qty:
        Q_batch_final = max_possible_qty
        logger.info(f"Adjusted Q_final to max possible qty: {Q_batch_final}")
    return Q_batch_final

def suggest_sell(cur_port_df: pd.DataFrame, trading_df: pd.DataFrame, strategy: int):
    """
    Suggest sell size
    
    Args:
        cur_port_df (pd.DataFrame): Current portfolio df, include at least ticker|entry_price|quantity cols
        **kwargs: Additional keyword arguments
    
    Returns:
        pd.DataFrame: DataFrame with suggested sell size and price, including:
        - ticker
        - avg_entry_price
        - current quantity
        - p_target: giá chốt lời
        - p_stop: giá cắt lỗ
        - current_rt_price: giá hiện tại (realtime) - append realtime thêm sau
        - current_return: tỷ suất lợi nhuận hiện tại (realtime: (price - entryprice)/ entryprice)
        - ATR_14: Biên độ dao động giá trung bình trong 14 ngày gần nhất
        - proba_sell_qty: số lượng bán theo xác suất dự đoán xu hương giảm
        - safe_sell_price: giá bán an toàn (dựa trên xác suất dự đoán)
    """
    pred_proba_df = load_model_pred(strategy)
    pct_80th_proba = pred_proba_df['prediction_proba'].quantile(0.8)
    pct_40th_proba = pred_proba_df['prediction_proba'].quantile(0.4)

    def proba_exit_qty(cur_qty: int, pred_proba: float, p_exit: float, p_reduce: float):

        if pred_proba < p_exit:
            logger.info(f"ticker {ticker_name}: pred_proba {pred_proba} < p_exit {p_exit}, SELL ALL {cur_qty}")
            qty_sell = cur_qty
        elif pred_proba < p_reduce:
            logger.info(f"ticker {ticker_name}: pred_proba {pred_proba} < p_reduce {p_reduce}, REDUCE position")
            reduce_factor = 1 - pred_proba / p_reduce       # càng thấp prob, càng bán nhiều
            qty_sell = int(cur_qty * reduce_factor // 100) * 100
        else:
            logger.info(f"ticker {ticker_name}: pred_proba {pred_proba} >= p_reduce {p_reduce}, HOLD position")
            qty_sell = 0
        return qty_sell

    def est_safe_sell_price(pred_proba_df: pd.DataFrame, ticker: str, latest_avg_price: float, strategy: int):
        # Estimate the quantile of the prediction probability
        val = pred_proba_df.loc[pred_proba_df["ticker"] == ticker, "prediction_proba"].iat[-1]
        all_probs = pred_proba_df["prediction_proba"]
        pct_rank = all_probs.rank(pct=True).loc[all_probs == val].iat[0]
        percentile = int(np.ceil(pct_rank * 100))
        decile = min(10, int(np.ceil(percentile / 10)))
        csv = pd.read_csv(os.path.join(ROOT_DIR, f"models/T{strategy}/rolling_return_by_pct.csv"))
        rolling_return = csv.iloc[0][f"decile_avg_return_{decile}"]
        safe_sell_price = latest_avg_price * (1 + rolling_return / 2)
        return safe_sell_price
    
    rows = []
    for idx, row in cur_port_df.iterrows():
        ticker_name = row["ticker"]
        avg_entry_price = row["avg_entry_price"]
        quantity = row["quantity"]
        p_target, p_stop, cur_price, atr_14 = estimate_target_stop(trading_df, ticker_name, avg_entry_price, strategy)
        # sell_signal_target_stop = "target_sell_all" if cur_price >= p_target else ("stop_sell_all" if cur_price <= p_stop else "hold")
        pred_proba = pred_proba_df[pred_proba_df["ticker"] == ticker_name]["prediction_proba"].iloc[-1]
        # logger.info(f"Prediction proba for {ticker_name}: {pred_proba}")
        if cur_price <= p_stop:
            proba_sell_qty = quantity
            logger.info(f"TICKER {ticker_name} - CUR_PRICE: {cur_price} <= STOP_PRICE {p_stop}, SELL ALL {quantity}")
        else:
            proba_sell_qty = proba_exit_qty(quantity, pred_proba, pct_40th_proba, pct_80th_proba)
        safe_sell_price = est_safe_sell_price(pred_proba_df, ticker_name, cur_price, strategy) if proba_sell_qty > 0 else None
        out = {
            **row.to_dict(),
            "p_target": p_target,
            "p_stop": p_stop,
            # "cur_avg_price": cur_price,
            # "sell_signal_target_stop": sell_signal_target_stop,
            # current_rt_price (realtime)
            "atr_14": atr_14,
            # current_return (realtime: (price - entryprice)/ entryprice)
            "proba_sell_qty": proba_sell_qty,
            "safe_sell_price": safe_sell_price,
            "pred_proba": pred_proba,
            "cur_volume": quantity
        }
        rows.append(out)
    return pd.DataFrame(rows)
