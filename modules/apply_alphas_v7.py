# alphas gen by deepseek v4 pro
import pandas as pd
import numpy as np


def apply_alphas_ABB(df):
    df = df.copy()
    print("Applying alphas for ABB...")
    # Calculate alpha_1: volatility-scaled momentum signal with sentiment filter
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * \
        (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])

    # Calculate alpha_2: sentiment-driven trend following signal
    df['alpha_2'] = (df['close_pct_2D'] > 0).astype(int) * df['content_sent_pos_disc'] * df['close_pct_1D'] +\
        (df['close_pct_2D'] < 0).astype(int) * df['content_sent_neg_disc'] * df['close_pct_1D']

    # Calculate alpha_3: volume-weighted sentiment signal
    df['alpha_3'] = df['volume_ewm_20'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])

    # Calculate alpha_4: std deviation-scaled sentiment signal
    df['alpha_4'] = df['close_std_5'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'] - df['content_sent_neg_disc'] - df['title_sent_neg_disc'])

    # Calculate alpha_5: mean reversion with sentiment filter
    df['alpha_5'] = (df['avg_price_std_5'] > df['avg_price_std_30']).astype(int) * df['content_sent_neg_disc'] * df['close_pct_1D'] + \
        (df['avg_price_std_5'] < df['avg_price_std_30']).astype(int) * df['content_sent_pos_disc'] * df['close_pct_1D']
        
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for ABB completed.")
    return df


def apply_alphas_EIB(df):
    df = df.copy()
    print("Applying alphas for EIB...")
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * \
        (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    
    df['alpha_2'] = df['close_std_5'] * df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    
    df['alpha_3'] = df['volume_ewm_10'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    
    df['alpha_4'] = df['avg_price_std_30'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    
    df['alpha_5'] = df['volume_ewm_20'] * df['close_std_5'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for EIB completed.")
    return df


def apply_alphas_SGB(df):
    df = df.copy()
    print("Applying alphas for SGB...")
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * \
        (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    
    df['alpha_2'] = df['close_std_5'] * df['avg_price_std_30'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    
    df['alpha_3'] = df['volume_ewm_10'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    
    df['alpha_4'] = df['volume_mean_30'] * df['avg_price_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    
    df['alpha_5'] = df['close_pct_1D'] * df['avg_price_std_5'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SGB completed.")
    return df


def apply_alphas_SHB(df):
    df = df.copy()
    print("Applying alphas for SHB...")
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * \
        (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['avg_price_std_5'] * df['volume_ewm_10'] * \
        (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['close_std_5'] * df['volume_mean_30'] * (1 + df['content_sent_pos_disc'])
    df['alpha_4'] = df['close_pct_2D'] * df['volume_ewm_20'] * (1 - df['title_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_std_30'] * df['volume_std_30'] * \
        (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
        
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SHB completed.")
    return df


def apply_alphas_TCB(df):
    df = df.copy()
    print("Applying alphas for TCB...")
    df['alpha_1'] = df['close_std_5'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_2'] = df['volume_ewm_10'] * df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['close_pct_2D'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc']
    df['alpha_4'] = df['volume_std_30'] * df['close_pct_1D'] * df['title_sent_pos_disc']
    df['alpha_5'] = df['avg_price_std_30'] * df['volume_ewm_20'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for TCB completed.")
    return df


def apply_alphas_ACB(df):
    df = df.copy()
    print("Applying alphas for ACB...")
    # Alpha 1: Combines volume standard deviation, close price percentage change, and sentiment polarity
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])

    # Alpha 2: Uses exponential moving average of volume, close price standard deviation, and title sentiment polarity
    df['alpha_2'] = df['volume_ewm_10'] * df['close_std_5'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])

    # Alpha 3: Combines average price percentage change, volume mean, and content sentiment polarity
    df['alpha_3'] = df['avg_price_pct_1D'] * df['volume_mean_30'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])

    # Alpha 4: Uses moving average convergence divergence (MACD) of close price, volume standard deviation, and sentiment polarity
    df['alpha_4'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['volume_std_30'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])

    # Alpha 5: Combines exponential moving average of volume, average price standard deviation, and sentiment polarity
    df['alpha_5'] = df['volume_ewm_20'] * df['avg_price_std_5'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for ACB completed.")
    return df


def apply_alphas_BID(df):
    df = df.copy()
    print("Applying alphas for BID...")
    
    df['alpha_1'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['avg_price_pct_1D'] * (1 + df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = (df['close_pct_2D'] - df['close_pct_1D']) * df['volume_std_30'] * df['content_sent_pos_disc']
    df['alpha_4'] = df['avg_price_std_5'] * df['volume_ewm_20'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = df['close_pct_1D'] * (df['volume_mean_30'] - df['volume_std_30']) * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BID completed.")
    return df


def apply_alphas_CTG(df):
    df = df.copy()
    print("Applying alphas for CTG...")
    
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['avg_price_std_5'] * df['volume_ewm_10'] * df['title_sent_pos_disc']
    df['alpha_3'] = df['close_std_5'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_4'] = df['volume_ewm_20'] * df['avg_price_pct_1D'] * df['title_sent_pos_disc']
    df['alpha_5'] = df['volume_std_30'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for CTG completed.")
    return df


def apply_alphas_HDB(df):
    df = df.copy()
    print("Applying alphas for HDB...")

    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['volume_ewm_10'] * (df['close_std_5'] + df['avg_price_std_5']) * df['title_sent_pos_disc']
    df['alpha_3'] = (df['close_pct_1D'] + df['close_pct_2D']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = df['volume_mean_30'] * (df['close_pct_1D'] + df['avg_price_pct_1D']) * df['title_sent_neg_disc']
    df['alpha_5'] = df['volume_ewm_20'] * (df['close_std_5'] + df['avg_price_std_30']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for HDB completed.")
    return df


def apply_alphas_MBB(df):
    df = df.copy()
    print("Applying alphas for MBB...")
    
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['volume_ewm_10'] * df['close_std_5'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['avg_price_std_30'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_4'] = df['volume_ewm_20'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc'] - df['content_sent_neg_disc'])
    df['alpha_5'] = df['volume_mean_30'] * df['avg_price_std_5'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for MBB completed.")
    return df


def apply_alphas_SSB(df):
    df = df.copy()
    print("Applying alphas for SSB...")
    # Normalize inputs using time-series Z-scores
    df['close_zscore'] = (df['close'] - df['close'].rolling(window=30).mean()) / df['close'].rolling(window=30).std()
    df['volume_zscore'] = (df['volume'] - df['volume'].rolling(window=30).mean()) / df['volume'].rolling(window=30).std()

    # Handle missing data or NaNs resulting from rolling windows
    df.fillna(method='ffill', inplace=True)

    # Define alpha formulas
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_zscore'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc']) + df['close_pct_1D']
    df['alpha_3'] = df['volume_ewm_10'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc']) * df['close_pct_1D']
    df['alpha_4'] = df['avg_price_std_5'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']) + df['close_pct_2D']
    df['alpha_5'] = df['close_std_5'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc']) - df['close_pct_1D']

    # Drop temporary columns used for normalization
    df.drop(['close_zscore', 'volume_zscore'], axis=1, inplace=True)
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SSB completed.")
    return df


def apply_alphas_VCB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['avg_price_pct_1D'] * (1 + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = df['volume_ewm_10'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_4'] = df['avg_price_std_30'] * df['volume_mean_30'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'] - df['content_sent_neg_disc'])
    df['alpha_5'] = df['volume_ewm_20'] * df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VCB completed.")
    return df


def apply_alphas_LPB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_pct_2D'] + df['title_sent_pos_disc'] * df['avg_price_std_30']
    df['alpha_3'] = df['volume_ewm_20'] * df['close_std_5'] * (df['content_sent_neg_disc'] - df['title_sent_neg_disc'])
    df['alpha_4'] = df['close_pct_1D'] + df['content_sent_pos_disc'] * df['avg_price_pct_1D']
    df['alpha_5'] = df['volume_mean_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for LPB completed.")
    return df


def apply_alphas_BAB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['volume_ewm_10'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['avg_price_std_30'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_4'] = df['volume_ewm_20'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_5'] = df['avg_price_std_5'] * df['volume_mean_30'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BAB completed.")
    return df


def apply_alphas_VPB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['volume_ewm_10'] * df['close_pct_2D'] * (1 + df['title_sent_pos_disc'])
    df['alpha_3'] = df['avg_price_pct_1D'] + df['content_sent_pos_disc'] - df['content_sent_neg_disc']
    df['alpha_4'] = df['volume_ewm_20'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_5'] = df['close_std_5'] * df['volume_std_30'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VPB completed.")
    return df


def apply_alphas_NAB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['volume_ewm_10'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = df['avg_price_std_30'] * df['close_pct_2D'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc']
    df['alpha_4'] = df['volume_ewm_20'] * df['avg_price_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_5'] = df['close_pct_1D'] * df['volume_mean_30'] * df['title_sent_pos_disc'] - df['close_std_5'] * df['volume_std_30'] * df['title_sent_neg_disc']

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for NAB completed.")
    return df


def apply_alphas_TPB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['avg_price_std_30'] * df['volume_mean_30'] * df['title_sent_pos_disc']
    df['alpha_3'] = df['close_std_5'] * df['volume_ewm_20'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_4'] = df['close_pct_2D'] * df['volume_ewm_10'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_5'] = df['avg_price_std_5'] * df['volume_std_30'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for TPB completed.")
    return df


def apply_alphas_BVB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['volume_ewm_10'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['avg_price_std_30'] * df['close_pct_2D'] + df['content_sent_pos_disc'] * df['volume_ewm_20']
    df['alpha_4'] = df['volume_mean_30'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_std_5'] * df['volume_std_30'] + df['title_sent_neg_disc'] * df['close_std_5']
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BVB completed.")
    return df


def apply_alphas_STB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['avg_price_std_30'] * df['close_pct_2D'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['volume_ewm_10'] * df['close_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = df['volume_mean_30'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_std_5'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for STB completed.")
    return df


def apply_alphas_PGB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['volume_ewm_10'] * df['close_pct_2D'] + (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['close_std_5'] * np.where(df['title_sent_pos_disc'] == 1, df['close_pct_1D'], 0)
    df['alpha_4'] = df['avg_price_std_30'] * np.where(df['content_sent_pos_disc'] > 0, df['close_pct_1D'], df['close_pct_2D'])
    df['alpha_5'] = df['volume_ewm_20'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc']) + df['avg_price_pct_1D']
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for PGB completed.")
    return df


def apply_alphas_VIB(df):
    df['volume_mean_30'] = df['volume_mean_30'].fillna(df['volume_mean_30'].mean())
    df['volume_std_30'] = df['volume_std_30'].fillna(df['volume_std_30'].mean())
    df['close_std_5'] = df['close_std_5'].fillna(df['close_std_5'].mean())

    # Define alpha formulas
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['volume_ewm_10'] * (1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['avg_price_std_30'] * df['close_pct_2D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_4'] = df['volume_ewm_20'] * df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_std_5'] * df['volume_mean_30'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VIB completed.")
    return df


def apply_alphas_KLB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['avg_price_std_5'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_3'] = df['volume_ewm_10'] * df['close_pct_2D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_4'] = df['volume_mean_30'] * df['avg_price_std_30'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_5'] = df['close_pct_1D'] * df['volume_ewm_20'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for KLB completed.")
    return df


def apply_alphas_OCB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['avg_price_std_5'] * (df['close_pct_1D'] + df['close_pct_2D']) * (df['title_sent_pos_disc'] + 1)
    df['alpha_3'] = df['volume_ewm_10'] * df['close_pct_1D'] * (1 + df['content_sent_neg_disc'] + df['content_sent_pos_disc'])
    df['alpha_4'] = df['close_std_5'] * (df['volume_mean_30'] / df['volume_ewm_20']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_pct_1D'] * (df['volume_ewm_20'] - df['volume_mean_30']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for OCB completed.")
    return df


def apply_alphas_MSB(df):
    # Calculate alpha_1: Volatility-scaled momentum signal with directional sentiment filtering
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])

    # Calculate alpha_2: Sentiment-conditional EWMA volume signal
    df['alpha_2'] = df['volume_ewm_10'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])

    # Calculate alpha_3: Average price percentage shift with title sentiment adjustment
    df['alpha_3'] = df['avg_price_pct_1D'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc']

    # Calculate alpha_4: Close price percentage change with volume-weighted sentiment polarity
    df['alpha_4'] = df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'] - df['content_sent_neg_disc'] - df['title_sent_neg_disc']) * df['volume_mean_30']

    # Calculate alpha_5: Standard deviation of close price with sentiment-driven volume scaling
    df['alpha_5'] = df['close_std_5'] * df['volume_ewm_20'] * (1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for MSB completed.")
    return df


def apply_alphas_VBB(df):
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['volume_ewm_10'] * np.sign(df['close_pct_1D']) * df['title_sent_pos_disc']
    df['alpha_3'] = df['close_std_5'] * df['avg_price_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_4'] = df['volume_mean_30'] * np.sign(df['close_pct_2D']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VBB completed.")
    return df


ALPHA_FUNCTIONS = {
    'ABB': apply_alphas_ABB,
    'EIB': apply_alphas_EIB,
    'SGB': apply_alphas_SGB,
    'SHB': apply_alphas_SHB,
    'TCB': apply_alphas_TCB,
    "VCB": apply_alphas_VCB,
    # Add more mappings for other tickers as needed
    'ACB': apply_alphas_ACB,
    'BID': apply_alphas_BID,
    'CTG': apply_alphas_CTG,
    'HDB': apply_alphas_HDB,
    'MBB': apply_alphas_MBB,
    'SSB': apply_alphas_SSB,
    "LPB": apply_alphas_LPB,
    "BAB": apply_alphas_BAB,
    "VPB": apply_alphas_VPB,
    "NAB": apply_alphas_NAB,
    "TPB": apply_alphas_TPB,
    "BVB": apply_alphas_BVB,
    "STB": apply_alphas_STB,
    "PGB": apply_alphas_PGB,
    "VIB": apply_alphas_VIB,
    "KLB": apply_alphas_KLB,
    "OCB": apply_alphas_OCB,
    "MSB": apply_alphas_MSB,
    "VBB": apply_alphas_VBB,
}


def apply_alphas_company(df, ticker):
    if ticker in ALPHA_FUNCTIONS:
        return ALPHA_FUNCTIONS[ticker](df)
    else:
        print(f"No alpha function defined for {ticker}. Returning original DataFrame.")
        return df