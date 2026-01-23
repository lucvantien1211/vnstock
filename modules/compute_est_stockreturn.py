import pandas as pd
import numpy as np
import sys
import os
from datetime import timedelta
import glob

FILE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(FILE_DIR)
sys.path.insert(0, ROOT_DIR)

from modules.utils import *
import logging
logger = logging.getLogger(__name__)
import pytz
from scipy.optimize import minimize
VN_tz = pytz.timezone("Asia/Ho_Chi_Minh")

data_params = load_yaml(os.path.join(ROOT_DIR, "config", "params.yaml")).get("data_params", {})

def load_labeled_data(strategy):
    file_path = os.path.join(ROOT_DIR, data_params.get("processed_dir", ""), f"labeled_data_T{strategy}.parquet")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} does not exist.")

    df = pd.read_parquet(file_path)
    df = df.sort_values(by=["ticker", "time"]).reset_index(drop=True)
    df = df[["time", "ticker", f"return_T{strategy}"]].copy()
    return df

def MaximizeSharpeRatioOptmzn(strategy: int, ticker_list: list, window: int = 126):
    """
    Trả về:
      df_weights: DataFrame với 2 cột ['ticker','weight'] (tổng =1)
      max_sharpe: float, giá trị Sharpe ratio tối đa
    """
    df = load_labeled_data(strategy)
    df = df[df["ticker"].isin(ticker_list)].copy()
    df = df.sort_values(["ticker","time"])
    
    df_tail = df.groupby("ticker", group_keys=False).tail(window)
    returns = df_tail.pivot(index="time",
                            columns="ticker",
                            values=f"return_T{strategy}")
    
    mean_returns = returns.mean().values       # shape (20,)
    cov_returns = returns.cov().values        # shape (20,20)
    
    Rf=3.43 # approx 3.43%
    annRiskFreeRate = Rf/100

    # compute daily risk free rate in percentage
    risk_free = (np.power((1 + annRiskFreeRate),  (1.0 / 360.0)) - 1.0) * 100 
    print('\nRisk free rate (daily %): ', end="")
    print ("{0:.3f}".format(risk_free)) 
    
    # Định nghĩa hàm mục tiêu (negative Sharpe)
    def neg_sharpe(w, mean_returns, cov_returns, risk_free):
        port_ret = w @ mean_returns
        port_vol = np.sqrt(w @ cov_returns @ w)
        return -(port_ret - risk_free) / port_vol
    
    # Ràng buộc
    num_assets = len(mean_returns)
    init_guess = np.ones(num_assets) / num_assets
    bounds = tuple((0,1) for _ in range(num_assets))
    constraints = ({'type':'eq',
                    'fun': lambda w: np.sum(w) - 1})
    
    # Solver SLSQP
    opt = minimize(
        neg_sharpe,
        x0=init_guess,
        args=(mean_returns, cov_returns, risk_free),
        method='SLSQP',
        bounds=bounds,
        constraints=constraints,
        tol=1e-8
    )
    
    weights = opt.x
    max_sharpe = -opt.fun
    
    df_weights = pd.DataFrame({
        "ticker": returns.columns,
        "weight":  weights
    })
    logger.info(f"Max Sharpe Ratio: {max_sharpe:.4f}")
    logger.info(f"Weights: \n{df_weights}")
    return df_weights, max_sharpe