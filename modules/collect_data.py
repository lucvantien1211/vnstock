import logging

logger = logging.getLogger(__name__)
if not logging.getLogger().hasHandlers() and not logger.hasHandlers():
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')

import pandas as pd
import numpy as np
import seaborn
from vnstock import Vnstock, Finance
import vnstock
from vnstock_data.explorer.vnd import Quote
from typing import List

import re
import time
def get_finance_ratio(ticker: str) -> pd.DataFrame:
    try:
        fin = Finance(symbol=ticker, period='quarter', source='VCI')
        fin_ratio: pd.DataFrame = fin.ratio(lang="en")
        fundamentals: List[str] = [
        'Debt/Equity',
        'Fixed Asset-To-Equity',
        "Owners' Equity/Charter Capital",
        'Net Profit Margin (%)',
        'ROE (%)',
        'ROA (%)',
        'Financial Leverage',
        'Market Capital (Bn. VND)',
        'Outstanding Share (Mil. Shares)',
        'P/E',
        'P/B',
        'P/S',
        'P/Cash Flow',
        'EPS (VND)',
        'BVPS (VND)']
        
        fin_ratio: pd.DataFrame = fin_ratio[fin_ratio[('Meta', "yearReport")].isin([2021,2022, 2023, 2024, 2025])]
        fin_ratio.columns = fin_ratio.columns.droplevel(0)  # Remove the first level of MultiIndex column
        
        if fin_ratio is not None and 'symbol' in fin_ratio.columns:
            fin_ratio.rename(columns={'symbol': 'ticker'}, inplace=True)
        fund_cols_existent = [f for f in fin_ratio.columns if f in fundamentals]
        if 'ticker' in fin_ratio.columns:
            fin_ratio = fin_ratio[["ticker", "yearReport", "lengthReport"] + fund_cols_existent]
        else:
            print(f"Warning: 'ticker' column not found in financial ratios for {ticker}. Available columns: {fin_ratio.columns}")
            cols_to_select = ["yearReport", "lengthReport"] + fund_cols_existent
            if 'symbol' in fin_ratio.columns and 'ticker' not in cols_to_select:
                cols_to_select = ['symbol'] + cols_to_select
            fin_ratio = fin_ratio[[col for col in cols_to_select if col in fin_ratio.columns]]
    except ValueError as e:
        print("skipping this ticker")
        fin_ratio = None
    except KeyError as e:
            pattern = r".+Index\(\['ticker', 'yearReport', 'lengthReport'\], dtype='object'\).+"        
            if re.match(pattern, str(e)):
                print("Data not Found")
                fin_ratio = None
            else:
                raise e
    except Exception as e:
            print(e)
            fin_ratio = None

    return fin_ratio

def compile_finance_ratio(tracked_ticker):
    df_fin_ratio = pd.DataFrame()
    for idx, ticker in enumerate(tracked_ticker):
        try:
            fin_ratio = get_finance_ratio(ticker)
            if isinstance(fin_ratio, pd.DataFrame):
                if df_fin_ratio.empty:
                    df_fin_ratio = fin_ratio
                else:
                    df_fin_ratio = pd.concat([df_fin_ratio, fin_ratio], ignore_index=True)
                print(f"Finished compiling for {ticker} - {idx+1}/{len(tracked_ticker)} - shape: {fin_ratio.shape}")
            
            time.sleep(2) # sleep for 2 seconds

        except Exception as e:
            print(f"An error occurred for ticker {ticker}: {e}. Skipping...")
            time.sleep(2) # also sleep on error before next attempt
            continue

    if not df_fin_ratio.empty:
        return df_fin_ratio.reset_index(drop=True)
    return df_fin_ratio


# Collect & compile trading history
def get_trading_history(ticker, start_date, end_date):
    try:
        vnd_quote = Quote(symbol=ticker) 
        trading_history = vnd_quote.history(start=start_date, end=end_date, interval="1D")
    except Exception as e:
        print(f"Data not found or error for {ticker} using VND source: {str(e)}")
        trading_history = None
    
    if trading_history is not None and not trading_history.empty:
        if 'symbol' in trading_history.columns:
            trading_history.rename(columns={'symbol': 'ticker'}, inplace=True)
        if 'ticker' not in trading_history.columns:
            trading_history['ticker'] = ticker
        # Ensure the ticker column is consistently the one requested
        if trading_history['ticker'].iloc[0] != ticker:
            trading_history['ticker'] = ticker
            
    elif trading_history is not None and trading_history.empty:
        trading_history['ticker'] = ticker

    return trading_history

def compile_trading_history(tracked_ticker, start_date, end_date): 
    all_histories = []
    for idx, ticker_val in enumerate(tracked_ticker):
        try:
            current_trading_history = get_trading_history(ticker_val, start_date, end_date)
            
            if current_trading_history is not None and not current_trading_history.empty:
                print(f"Finished collecting data for {ticker_val} - {idx+1}/{len(tracked_ticker)} - from {current_trading_history['time'].min()} to {current_trading_history['time'].max()}")
                all_histories.append(current_trading_history)
            elif current_trading_history is not None and current_trading_history.empty:
                print(f"No data to append for {ticker_val} for the given period (empty DataFrame returned from VND source).")
            else: # current_trading_history is None
                print(f"Skipping {ticker_val} due to error in fetching data from VND source.")

            time.sleep(0.08) # Add a 0.05 delay to avoid rate limit
        except Exception as e:
            print(f"An error occurred for ticker {ticker_val}: {e}. Skipping...")
            time.sleep(0.08)
            continue

    if not all_histories:
        print("Warning: No trading history data compiled for any ticker. Returning an empty DataFrame with expected schema.")
        expected_columns = ['time', 'open', 'high', 'low', 'close', 'volume', 'ticker'] 
        return pd.DataFrame(columns=expected_columns)
    
    df_trading_history = pd.concat(all_histories, ignore_index=True)
    if 'ticker' in df_trading_history.columns:
        df_trading_history['ticker'] = df_trading_history['ticker'].astype(str)
    print(f"Total compiled trading history shape: {df_trading_history.shape}")
    return df_trading_history

# Collect & Compile Gold Price Data
def compile_sjcgold_data(start_date, end_date):
    from vnstock_data import CommodityPrice
    logger.info(f"Fetching SJC Gold data from {start_date} to {end_date} using vnstock_data.CommodityPrice")
    try:
        commodity = CommodityPrice(start=start_date, end=end_date, source='spl')
        gold_data_df = commodity.gold_vn()

        if gold_data_df.empty:
            logger.warning(f"No SJC Gold data returned for the period {start_date} to {end_date}.")
            return pd.DataFrame(columns=['time', 'gold_buy_price', 'gold_sell_price'])

        gold_data_df = gold_data_df.rename(columns={'buy': 'gold_buy_price', 'sell': 'gold_sell_price'})
        
        gold_data_df = gold_data_df.reset_index()
        
        logger.info(f"Successfully compiled SJC Gold data. Shape: {gold_data_df.shape}")
        return gold_data_df
    except Exception as e:
        logger.error(f"Error collecting SJC Gold data: {e}", exc_info=True)
        return pd.DataFrame(columns=['time', 'gold_buy_price', 'gold_sell_price'])