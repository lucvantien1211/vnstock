#gen by dsv4 flash, auc threshold: 0.65 - 0.35
import pandas as pd
import numpy as np


def apply_alphas_ABB(df):
    df = df.copy()
    df['alpha_1'] = (df['close_pct_2D'] * df['avg_price_std_5'] * (1 + 0.5 * (df['content_sent_pos_disc'] + df['content_sent_neg_disc']))).fillna(0)
    df['alpha_2'] = (df['close_pct_2D'] * df['close_std_5'] * (1 + (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) + (df['content_sent_pos_disc'] + df['content_sent_neg_disc']))).fillna(0)
    df['alpha_3'] = (df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) + df['close_pct_2D'] * (1 - (df['content_sent_pos_disc'] + df['content_sent_neg_disc']))) * df['avg_price_std_5'].fillna(0)
    df['alpha_4'] = (df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) + df['avg_price_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])) * df['volume_ewm_10'] / df['volume_mean_30']
    df['alpha_5'] = (df['high'] - df['low']) / df['close'] * (df['volume'] / df['volume_mean_30']) + (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * 0.01
    print("Alpha application for ABB completed.")
    return df


def apply_alphas_EIB(df):
    df = df.copy()
    df['alpha_1'] = (df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_2'] = (df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = (df['close_pct_1D'] * (1 / (df['close_std_5'] + 1e-06)) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = ((df['close_pct_1D'] + (df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * 0.02) * (df['volume_ewm_20'] / df['volume_mean_30'])).fillna(0)
    df['alpha_5'] = (df['high'] - df['low']) / (df['close'] + 0.01) * df['close_pct_2D'] * (1 + df['content_sent_neg_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for EIB completed.")
    return df


def apply_alphas_SGB(df):
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SGB completed.")
    return df


def apply_alphas_SHB(df):
    df = df.copy()
    df['alpha_1'] = (df['close_pct_1D'] * (1 + 0.5 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) * (df['volume_ewm_10'] / df['volume_mean_30'])).fillna(0)
    df['alpha_2'] = ((df['close_pct_2D'] + 0.1 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * df['avg_price_std_5']) * (df['volume_ewm_20'] / df['volume_mean_30'])).fillna(0)
    df['alpha_3'] = (-df['close_pct_2D'] * (1 + 0.5 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) * (df['close_std_5'] / df['avg_price_std_30'])).fillna(0)
    df['alpha_4'] = ((df['close'] - df['open']) / df['open'] * df['avg_price_std_5'] + (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = (df['close_pct_1D'] * df['volume_ewm_20'] + (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SHB completed.")
    return df


def apply_alphas_TCB(df):
    df = df.copy()
    df['alpha_1'] = df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + 1 - np.abs(df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_2'] = df['close_pct_2D'] + 0.005 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_3'] = (df['volume_ewm_10'] - df['volume_mean_30']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + 1 - np.abs(df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_4'] = df['close_pct_1D'] * df['avg_price_std_5'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + 1 - np.abs(df['title_sent_pos_disc'] + df['title_sent_neg_disc']))
    df['alpha_5'] = (df['close_pct_1D'] + 0.5 * df['close_pct_2D']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + 1 - np.abs(df['content_sent_pos_disc'] + df['content_sent_neg_disc']))

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for TCB completed.")
    return df


def apply_alphas_ACB(df):
    df = df.copy()
    df['alpha_1'] = (df['close_pct_2D'] * df['avg_price_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_2'] = (-df['close_pct_2D'] * (df['volume_ewm_10'] / df['volume_mean_30']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + 1)).fillna(0)
    df['alpha_3'] = (df['avg_price_std_30'] * df['close_pct_2D'] * (1 + (df['content_sent_pos_disc'] + df['content_sent_neg_disc']))).fillna(0)
    df['alpha_4'] = df['close_pct_1D'] * (1 + 2 * (df['title_sent_neg_disc'] + df['content_sent_neg_disc'])) * df['avg_price_std_5']
    df['alpha_5'] = (df['avg_price_pct_1D'] * (1 + (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) + (df['content_sent_pos_disc'] + df['content_sent_neg_disc']))).fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for ACB completed.")
    return df


def apply_alphas_BID(df):
    df = df.copy()
    df['alpha_1'] = df['close_pct_2D'] * df['avg_price_std_30'] * (1 + 0.3 * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']))
    df['alpha_2'] = df['close_pct_2D'] * df['volume_std_30'] + (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_3'] = ((df['close'] - df['close'].rolling(5).mean()) / (df['close_std_5'] + 1e-06) * (df['volume_ewm_20'] / df['volume_mean_30']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = (df['close_std_5'] * df['close_pct_2D']).fillna(0) * (1 + 0.5 * (df['content_sent_pos_disc'] + df['title_sent_neg_disc']))
    df['alpha_5'] = df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * (df['volume_std_30'] / df['volume_mean_30'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BID completed.")
    return df


def apply_alphas_CTG(df):
    df = df.copy()
    df['alpha_1'] = -(df['close'] - df['close'].rolling(5, min_periods=1).mean()) / (df['close_std_5'] + 0.001) * (df['volume_ewm_20'] / df['volume_mean_30']) * (1 + df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_2'] = ((df['close'].rolling(5).mean() - df['close']) / df['close'].rolling(5).std().clip(lower=1e-06) * (1 + 2 * df['title_sent_pos_disc']) * (1 + 2 * df['title_sent_neg_disc']) * (1 + 2 * df['content_sent_pos_disc']) * (1 + 2 * df['content_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = (df['close_pct_1D'] * (1 - 2 * df['title_sent_neg_disc'] + 2 * df['title_sent_pos_disc']) + df['close_pct_2D'] * (1 - 2 * df['content_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = df['close_pct_2D'] * df['avg_price_std_5'] * (1 + 0.5 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = -(df['close'] - df['close'].rolling(5, min_periods=1).mean()) / df['close_std_5'].clip(lower=1e-06) * (df['volume'] / df['volume_mean_30']) * (1 + 0.5 * (df['content_sent_pos_disc'] + df['content_sent_neg_disc']))

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for CTG completed.")
    return df


def apply_alphas_HDB(df):
    df = df.copy()
    df['alpha_1'] = df['close_pct_2D'] * df['close_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = (-df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * (df['avg_price_std_30'] / (df['avg_price_std_5'] + 1e-06))).fillna(0)
    df['alpha_3'] = (df['close_pct_1D'] * (1 + 0.5 * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) * (df['volume_ewm_10'] / df['volume_mean_30'])).fillna(0)
    df['alpha_4'] = (df['close_std_5'] * df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = ((df['close_pct_1D'] * df['volume_std_30']).fillna(0) * (1 + df['title_sent_neg_disc']) + (df['close_pct_2D'] * df['volume_mean_30']).fillna(0) * (1 + df['content_sent_neg_disc'])).fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for HDB completed.")
    return df


def apply_alphas_MBB(df):
    df = df.copy()
    df['alpha_1'] = ((df['close_pct_1D'] * (1 + 0.5 * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) + df['close_pct_2D'] * (1 + 0.5 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc']))) / (df['close_std_5'] + 0.001)).fillna(0)
    df['alpha_2'] = (df['close_pct_1D'] * df['volume_ewm_10'] + df['avg_price_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = (df['close_pct_2D'] * df['volume_std_30'] * (1 + 0.5 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc']))).fillna(0)
    df['alpha_4'] = (df['avg_price_pct_1D'] * df['volume_mean_30'] + df['close_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = df['close_std_5'] * df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for MBB completed.")
    return df


def apply_alphas_SSB(df):
    df = df.copy()
    df['alpha_1'] = df['close_std_5'] * df['avg_price_pct_1D'] + (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = (df['close_std_5'] * df['volume_ewm_20'] / (df['volume_mean_30'] + 1e-09) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'])).fillna(0)
    df['alpha_3'] = (df['high'] - df['low']) * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = df['avg_price_std_5'] / df['avg_price_std_30'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc'] - df['content_sent_neg_disc'])
    df['alpha_5'] = np.where(df['content_sent_pos_disc'] + df['content_sent_neg_disc'] == 0, df['close_pct_1D'] * df['volume_std_30'], df['close_pct_1D'] * df['volume_mean_30'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SSB completed.")
    return df


def apply_alphas_VCB(df):
    df['alpha_1'] = (df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) - df['avg_price_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).replace([np.inf, -np.inf], 0).fillna(0)
    df['alpha_2'] = (np.sign(df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * df['close_pct_2D'] + (df['volume_ewm_10'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-06) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).replace([np.inf, -np.inf], 0).fillna(0)
    df['alpha_3'] = ((df['volume_ewm_10'] - df['volume_mean_30']) / df['volume_std_30'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = ((df['volume_ewm_10'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-06) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = (df['volume_ewm_10'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-06) * (df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-06)) * (1 + df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VCB completed.")
    return df


def apply_alphas_LPB(df):
    df['alpha_1'] = np.where(df['content_sent_pos_disc'] + df['content_sent_neg_disc'] != 0, (df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * df['close_pct_1D'] * df['volume_ewm_10'] / (df['close_std_5'] + 1e-09), -df['close_pct_2D'])
    df['alpha_2'] = -(df['close'] - df['close'].rolling(10).mean()) / (df['close'].rolling(10).std() + 1e-09) + 0.2 * (df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * df['close_pct_1D']
    df['alpha_3'] = (df['close_pct_2D'] * (df['avg_price_std_5'] / df['avg_price_std_30']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = (df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * (df['avg_price_std_5'] / df['avg_price_std_30'])).fillna(0)
    df['alpha_5'] = ((df['close_pct_1D'] + df['close_pct_2D']) * (1 + df['title_sent_neg_disc'] * df['content_sent_neg_disc']) * (df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-06) + 1)).fillna(0)

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for LPB completed.")
    return df


def apply_alphas_BAB(df):
    df['alpha_1'] = (df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_2'] = (-df['close_pct_1D'] * df['avg_price_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = (0.5 * (df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) + df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']))).fillna(0)
    df['alpha_4'] = (df['close_pct_2D'] - df['avg_price_pct_1D'] + 0.1 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['close_std_5']).fillna(0)
    df['alpha_5'] = np.where(df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'] > 0, df['close_pct_1D'], -df['close_pct_1D']) * (1 + df['volume_ewm_10'] / (df['volume_mean_30'] + 1e-09))

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BAB completed.")
    return df


def apply_alphas_VPB(df):
    df['alpha_1'] = (df['close_pct_2D'] * df['avg_price_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_2'] = ((df['close'] - df['open']) / df['open'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = (-df['close_pct_1D'] * df['avg_price_std_30'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = (df['close_pct_1D'] * (1 + (df['volume_ewm_20'] - df['volume_mean_30']) / np.maximum(df['volume_std_30'], 1e-06)) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = df['close_pct_1D'] * (df['volume'] / df['volume_ewm_10']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VPB completed.")
    return df


def apply_alphas_NAB(df):
    df['alpha_1'] = (df['close_pct_2D'] * (1 + 0.5 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) * (1 + df['volume_ewm_10'] / df['volume_mean_30'])).fillna(0)
    df['alpha_2'] = (df['close_pct_1D'] + 0.5 * df['close_std_5'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = (df['close_pct_2D'] * df['avg_price_std_5']).fillna(0) + (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['close_pct_1D']
    df['alpha_4'] = (df['close_pct_2D'] - df['close_pct_2D'].rolling(10, min_periods=1).mean()) / df['close_pct_2D'].rolling(10, min_periods=1).std().clip(lower=1e-06) * (df['volume'] / df['volume_mean_30']) * (1 + 0.2 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) / (1 + df['avg_price_std_30'])
    df['alpha_5'] = df['close_pct_2D'] * (df['volume_ewm_10'] / df['volume_ewm_20']) * (1 + 0.5 * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) / (1 + df['close_std_5'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for NAB completed.")
    return df


def apply_alphas_TPB(df):
    df['alpha_1'] = (df['close_pct_1D'] * df['close_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_2'] = ((df['close_pct_2D'] - df['close_pct_2D'].rolling(10).mean()) / df['close_pct_2D'].rolling(10).std() * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = ((df['high'] - df['low']) * df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * (df['volume_std_30'] / df['volume_mean_30'])).fillna(0)
    df['alpha_4'] = (df['avg_price_pct_1D'] * df['close_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-10) * (df['volume'] / (df['volume_mean_30'] + 1e-10)) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for TPB completed.")
    return df


def apply_alphas_BVB(df):
    df['alpha_1'] = (df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['volume_ewm_10']).fillna(0)
    df['alpha_2'] = (df['close_pct_2D'] * (df['volume_ewm_10'] / df['volume_mean_30']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = (df['close_pct_2D'] * (df['avg_price_std_30'] / df['avg_price_std_5']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = (df['close_pct_1D'] * (df['volume_ewm_20'] / df['volume_mean_30']) + (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_5'] = (df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30'].fillna(1)) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
  
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BVB completed.")
    return df


def apply_alphas_STB(df):
    df['alpha_1'] = df['close_pct_1D'].fillna(0) * (1 + df['content_sent_pos_disc'].fillna(0) + df['content_sent_neg_disc'].fillna(0))
    df['alpha_2'] = -df['close_pct_2D'].fillna(0) * df['avg_price_std_5'].fillna(0) * (1 + df['content_sent_pos_disc'].fillna(0) + df['content_sent_neg_disc'].fillna(0))
    df['alpha_3'] = (df['avg_price_std_5'] / df['avg_price_std_30'] * df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = ((df['close'] - df['open']) / (df['high'] - df['low']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * (df['volume_ewm_20'] / df['volume_mean_30'])).fillna(0)
    df['alpha_5'] = (df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * (df['volume_ewm_10'] / df['volume_mean_30'])).fillna(0)

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for STB completed.")
    return df


def apply_alphas_PGB(df):
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for PGB completed.")
    return df


def apply_alphas_VIB(df):
    df['alpha_1'] = (df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['avg_price_std_5']).fillna(0)
    df['alpha_2'] = (-df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['close_std_5']).fillna(0)
    df['alpha_3'] = (df['close_pct_1D'] * (df['volume_ewm_20'] / df['volume_mean_30']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_4'] = (-(df['close_pct_1D'] * (df['avg_price_std_30'] / (df['avg_price_std_5'] + 1e-06)) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']))).fillna(0)
    df['alpha_5'] = ((df['close_pct_1D'] - df['close_pct_2D']) * (df['volume'] / (df['volume_mean_30'] + 1e-06)) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VIB completed.")
    return df


def apply_alphas_KLB(df):
    df['alpha_1'] = (df['avg_price_pct_1D'] * df['close_std_5'] / (df['avg_price_std_5'] + 1e-06) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_2'] = ((df['close_pct_1D'] + df['close_pct_2D']) * (df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-06)) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])).fillna(0)
    df['alpha_3'] = df['avg_price_pct_1D'] * (1 - (df['content_sent_pos_disc'] + df['content_sent_neg_disc']).abs()) + (df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * ((df['close'] - df['open']) / df['close'])
    df['alpha_4'] = df['avg_price_pct_1D'] * df['avg_price_std_30'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_5'] = df['close_pct_2D'] * (df['volume_ewm_10'] / df['volume_mean_30']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for KLB completed.")
    return df


def apply_alphas_OCB(df):
    df['alpha_1'] = (df['avg_price_pct_1D'] * (df['volume_ewm_20'] / (df['volume_mean_30'] + 1e-06)) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    df['alpha_2'] = df['close_pct_1D'] * df['volume_ewm_10'] / df['volume_mean_30'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_3'] = (df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) + df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) * (df['volume_ewm_10'] / df['volume_mean_30']).fillna(0)
    df['alpha_4'] = (df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30']) + (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['close_std_5']).fillna(0)
    df['alpha_5'] = ((df['close_pct_1D'].rank(pct=True) - 0.5) * (1 - df['content_sent_neg_disc']) * (df['volume_ewm_10'] / df['volume_mean_30']).clip(0, 2)).fillna(0)

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for OCB completed.")
    return df


def apply_alphas_MSB(df):
    df['alpha_1'] = df['close_pct_1D'] * (1 + 2 * df['content_sent_neg_disc']) * (df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-06)) - df['close_pct_2D'] * (1 + 2 * df['title_sent_neg_disc']) * (df['volume_ewm_10'] / df['volume_mean_30'])
    df['alpha_2'] = df['close_pct_1D'] * (1 + df['content_sent_neg_disc']) * (df['volume'] / df['volume_ewm_20']) + df['close_pct_2D'] * (1 + df['title_sent_neg_disc']) * (df['volume_ewm_10'] / df['volume_ewm_20'])
    df['alpha_3'] = (df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) + df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) * (df['volume_ewm_10'] / (df['volume_mean_30'] + 1e-09)).fillna(0)
    df['alpha_4'] = df['close_pct_1D'].fillna(0) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * (df['volume_ewm_10'].fillna(0) / (df['volume_mean_30'].fillna(0) + 1e-06))
    df['alpha_5'] = (df['close_pct_2D'] - df['avg_price_pct_1D']) * df['volume_std_30'] / df['volume_mean_30'].clip(lower=1e-06) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])

    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for MSB completed.")
    return df


def apply_alphas_VBB(df):
    df['alpha_1'] = (df['avg_price_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) + df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])) / (df['avg_price_std_30'] + 1e-06)
    df['alpha_2'] = ((df['high'] - df['low']) / df['close'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['avg_price_pct_1D']).fillna(0)
    df['alpha_3'] = -df['avg_price_pct_1D'] * df['volume_std_30'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_4'] = (df['avg_price_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) + df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])) * (df['volume_ewm_10'] / (df['volume_ewm_20'] + 1e-06))
    df['alpha_5'] = -df['avg_price_pct_1D'] * df['avg_price_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])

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