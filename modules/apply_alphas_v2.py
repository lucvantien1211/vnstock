import pandas as pd
import numpy as np
#deepseek-v4-flash org prompt
def apply_alphas_ABB(df):
    df['net_sentiment'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = (df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30']) * df['net_sentiment']).fillna(0)
    df['alpha_2'] = ((df['volume'] - df['volume_mean_30']) / df['volume_mean_30'] * df['close_pct_1D'] * df['net_sentiment']).fillna(0)
    df['alpha_3'] = ((df['high'] - df['low']) / df['open'] * df['close_pct_1D'] * df['net_sentiment']).fillna(0)
    df['alpha_4'] = ((df['close_pct_1D'] - df['close_pct_2D']) * (df['volume_ewm_10'] / df['volume_mean_30']) * df['net_sentiment']).fillna(0)
    df['alpha_5'] = (-df['close_pct_1D'] * df['avg_price_std_5'] + df['net_sentiment'] * df['avg_price_std_5'] * 0.5).fillna(0)
    df.drop('net_sentiment', axis=1, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for ABB completed.')
    return df

def apply_alphas_EIB(df):

    def rolling_zscore(series, window=20, min_periods=5):
        roll_mean = series.rolling(window=window, min_periods=min_periods).mean()
        roll_std = series.rolling(window=window, min_periods=min_periods).std(ddof=0)
        roll_std = roll_std.replace(0, 1.0)
        return (series - roll_mean) / roll_std
    df['close_pct_1D_z'] = rolling_zscore(df['close_pct_1D'])
    df['close_std_5_z'] = rolling_zscore(df['close_std_5'])
    df['volume_ratio_z'] = rolling_zscore(df['volume_ewm_10'] / df['volume_mean_30'])
    df['close_pct_2D_z'] = rolling_zscore(df['close_pct_2D'])
    df['avg_price_std_5_z'] = rolling_zscore(df['avg_price_std_5'])
    df['volume_std_30_z'] = rolling_zscore(df['volume_std_30'])
    df['vol_diff_z'] = rolling_zscore((df['volume_ewm_10'] - df['volume_ewm_20']) / df['volume_mean_30'])
    df['title_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['combined_net'] = df['title_net'] + df['content_net']
    df['alpha_1'] = df['close_pct_1D_z'] * df['close_std_5_z'] * df['content_net']
    df['alpha_2'] = df['volume_ratio_z'] * df['title_net']
    df['alpha_3'] = -df['close_pct_2D_z'] * df['content_net']
    df['alpha_4'] = df['avg_price_std_5_z'] * df['volume_std_30_z'] * df['title_net']
    df['alpha_5'] = df['vol_diff_z'] * df['combined_net']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    df.drop(columns=['close_pct_1D_z', 'close_std_5_z', 'volume_ratio_z', 'close_pct_2D_z', 'avg_price_std_5_z', 'volume_std_30_z', 'vol_diff_z', 'title_net', 'content_net', 'combined_net'], inplace=True, errors='ignore')
    print('Alpha application for EIB completed.')
    return df

def apply_alphas_SGB(df):
    rolling_mean_20 = df['close_pct_1D'].rolling(window=20, min_periods=1).mean()
    rolling_std_20 = df['close_pct_1D'].rolling(window=20, min_periods=1).std()
    df['close_pct_1D_zscore_20'] = (df['close_pct_1D'] - rolling_mean_20) / rolling_std_20
    df['close_pct_1D_zscore_20'] = df['close_pct_1D_zscore_20'].replace([np.inf, -np.inf], 0).fillna(0)
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_2'] = (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * df['avg_price_pct_1D']
    volume_ratio = df['volume_ewm_10'] / df['volume_mean_30']
    df['alpha_3'] = volume_ratio * df['close_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    net_sentiment_combined = df['content_sent_pos_disc'] + df['title_sent_pos_disc'] + (df['content_sent_neg_disc'] + df['title_sent_neg_disc'])
    df['alpha_4'] = net_sentiment_combined * df['close_pct_2D']
    net_sentiment_content_title = df['content_sent_pos_disc'] + df['title_sent_pos_disc'] + df['content_sent_neg_disc'] + df['title_sent_neg_disc']
    df['alpha_5'] = df['close_pct_1D_zscore_20'] * net_sentiment_content_title * df['avg_price_std_5']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SGB completed.')
    return df

def apply_alphas_SHB(df):
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['net_content_sent'] * df['volume_ewm_10'] / df['volume_mean_30'].clip(lower=1)
    df['alpha_2'] = -df['close_pct_1D'] * df['net_title_sent'] * df['close_std_5']
    safe_vol_std = df['volume_std_30'].clip(lower=1e-06)
    df['volume_z'] = (df['volume'] - df['volume_ewm_20']) / safe_vol_std
    df['alpha_3'] = df['volume_z'] * df['net_content_sent']
    df['net_sent_sum'] = df['net_title_sent'] + df['net_content_sent']
    df['alpha_4'] = df['close_pct_1D'] * df['net_sent_sum']
    safe_avg_std = df['avg_price_std_5'].clip(lower=0.001)
    df['alpha_5'] = df['close_pct_1D'] * df['net_sent_sum'] / safe_avg_std
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SHB completed.')
    return df

def apply_alphas_TCB(df):
    epsilon = 1e-08
    df['title_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['content_net']
    df['alpha_1'] = df['alpha_1'].fillna(0)
    df['alpha_2'] = df['title_net'] * (df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon))
    df['alpha_2'] = df['alpha_2'].fillna(0)
    df['alpha_3'] = df['close_pct_2D'] * (1 + 0.5 * df['content_net']) * (df['close_std_5'] / (df['avg_price_std_5'] + epsilon))
    df['alpha_3'] = df['alpha_3'].fillna(0)
    df['alpha_4'] = (df['high'] - df['low']) / (df['close'] + epsilon) * df['title_net']
    df['alpha_4'] = df['alpha_4'].fillna(0)
    df['alpha_5'] = df['volume_std_30'] / (df['volume_mean_30'] + epsilon) * df['content_net'] * df['close_pct_1D']
    df['alpha_5'] = df['alpha_5'].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for TCB completed.')
    return df

def apply_alphas_ACB(df):
    df['alpha_1'] = df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30']) * df['content_sent_pos_disc']
    df['alpha_2'] = -df['close_pct_2D'] * df['avg_price_std_5'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_3'] = df['volume_std_30'] / df['volume_mean_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = df['avg_price_std_30'] * (df['volume_ewm_20'] / df['volume_mean_30']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_5'] = (df['close_pct_1D'] + df['avg_price_pct_1D']) / 2 * df['close_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for ACB completed.')
    return df

def apply_alphas_BID(df):
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['total_net_sent'] = df['net_content_sent'] + df['net_title_sent']
    df['alpha_1'] = (df['net_content_sent'] * df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30'])).fillna(0)
    df['alpha_2'] = (df['net_title_sent'] * df['close_pct_2D'] * (df['close_std_5'] / df['avg_price_std_5'])).fillna(0)
    df['alpha_3'] = (df['total_net_sent'] * (df['close_pct_1D'] + df['close_pct_2D']) * (df['volume_ewm_10'] / df['volume_ewm_20'])).fillna(0)
    df['alpha_4'] = (df['net_content_sent'] * df['close_std_5'] * (df['close_pct_1D'] - df['avg_price_pct_1D'])).fillna(0)
    df['alpha_5'] = (df['net_content_sent'] + df['net_title_sent']) * df['volume_std_30'] * (df['volume'] / df['volume_mean_30']).fillna(0)
    df.drop(columns=['net_content_sent', 'net_title_sent', 'total_net_sent'], inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BID completed.')
    return df

def apply_alphas_CTG(df):
    net_sent = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * net_sent
    df['alpha_2'] = (df['volume_ewm_10'] / df['volume_mean_30'] - 1) * net_sent
    df['alpha_3'] = -df['close_pct_2D'] * df['close_std_5'] * net_sent
    df['alpha_4'] = (df['high'] - df['low']) / df['close'] * net_sent
    df['alpha_5'] = (df['volume'] / df['volume_ewm_20'] - 1) * net_sent
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for CTG completed.')
    return df

def apply_alphas_HDB(df):
    df['alpha_1'] = (df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * (1 + df['volume_ewm_10'] / df['volume_mean_30'])).fillna(0)
    df['alpha_2'] = (df['avg_price_std_5'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])).fillna(0)
    cond_up = (df['close_pct_2D'] > 0).astype(int)
    cond_down = (df['close_pct_2D'] < 0).astype(int)
    df['alpha_3'] = ((cond_up * df['content_sent_pos_disc'] + cond_down * df['content_sent_neg_disc']) * df['volume_ewm_10']).fillna(0)
    abs_sentiment_count = df['title_sent_pos_disc'].abs() + df['title_sent_neg_disc'].abs() + df['content_sent_pos_disc'].abs() + df['content_sent_neg_disc'].abs()
    df['alpha_4'] = (df['close_std_5'] * df['volume_std_30'] * abs_sentiment_count).fillna(0)
    df['alpha_5'] = (df['avg_price_pct_1D'] * df['volume_ewm_20'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])).fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for HDB completed.')
    return df

def apply_alphas_MBB(df):
    df = df.fillna(0)
    df['volume_z_30'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'].replace(0, 1)
    df['vol_ratio'] = df['avg_price_std_5'] / df['avg_price_std_30'].replace(0, 1)
    df['net_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['volume_ewm_10'] * df['net_sent']
    df['alpha_2'] = df['net_sent'].apply(lambda x: -1.0 if x == -1 else 0.0) * df['close_std_5'] * df['close_pct_1D']
    df['alpha_3'] = df['volume_z_30'] * df['net_sent']
    df['alpha_4'] = df['vol_ratio'] * df['net_sent']
    df['alpha_5'] = df['close_pct_2D'] * df['volume_ewm_20'] * df['net_sent']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for MBB completed.')
    return df

def apply_alphas_SSB(df):
    df['alpha_1'] = df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30']) + (df['title_sent_pos_disc'] + df['title_sent_neg_disc']) * 0.01
    df['alpha_2'] = df['close_std_5'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_3'] = (df['volume_ewm_10'] / df['volume_mean_30'] - 1) * df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_4'] = (df['close_std_5'] / df['avg_price_std_30'] - 1) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_5'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['volume_ewm_20'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SSB completed.')
    return df

def apply_alphas_VCB(df):
    df['net_sentiment'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = (df['close_pct_1D'] * (df['volume'] / df['volume_mean_30'] - 1) * (1 + df['net_sentiment'])).fillna(0)
    df['alpha_2'] = (df['close_std_5'] * df['close_pct_1D'] * df['net_sentiment']).fillna(0)
    df['alpha_3'] = (df['avg_price_std_5'] * (df['close_pct_1D'] - df['close_pct_2D']) * df['net_sentiment']).fillna(0)
    df['alpha_4'] = (df['volume_ewm_10'] / df['volume_std_30'] * df['close_pct_1D'] * (1 + df['net_sentiment'])).fillna(0)
    df['alpha_5'] = ((df['close'] / df['open'] - 1) * df['avg_price_std_5'] * df['net_sentiment']).fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VCB completed.')
    return df

def apply_alphas_LPB(df):
    df['net_sentiment'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * (1 + df['net_sentiment'] / 2)
    df['alpha_1'] = df['alpha_1'].fillna(0)
    df['volume_surge'] = (df['volume_ewm_10'] - df['volume_mean_30']) / df['volume_mean_30']
    df['alpha_2'] = df['volume_surge'] * df['close_pct_1D'] * (1 + abs(df['net_sentiment']))
    df['alpha_2'] = df['alpha_2'].fillna(0)
    df['range_norm'] = (df['high'] - df['low']) / (df['avg_price_std_5'] + 1e-06)
    df['alpha_3'] = df['range_norm'] * (1 - df['net_sentiment'])
    df['alpha_3'] = df['alpha_3'].fillna(0)
    df['vol_weighted_mom'] = np.where(df['close_std_5'] > 1e-06, df['close_pct_1D'] / df['close_std_5'], 0)
    df['alpha_4'] = df['vol_weighted_mom'] + 0.5 * df['net_sentiment']
    df['alpha_4'] = df['alpha_4'].fillna(0)
    df['mean_rev'] = -df['close_pct_1D']
    df['alpha_5'] = df['mean_rev'] * (1 + abs(df['net_sentiment']))
    df['alpha_5'] = df['alpha_5'].fillna(0)
    df.drop('net_sentiment', axis=1, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for LPB completed.')
    return df

def apply_alphas_BAB(df):
    df['title_sent_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_sent_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['content_sent_net'] * df['volume_mean_30']
    df['alpha_1'] = df['alpha_1'].fillna(0)
    df['alpha_2'] = (df['volume'] - df['volume_mean_30']) / df['volume_mean_30'] * df['close_pct_1D'] * df['content_sent_net']
    df['alpha_2'] = df['alpha_2'].fillna(0)
    df['alpha_3'] = (df['high'] - df['low']) / df['close'] * df['close_pct_1D'] * df['title_sent_net']
    df['alpha_3'] = df['alpha_3'].fillna(0)
    df['alpha_4'] = df['close_std_5'] * df['close_pct_1D'] * df['title_sent_net']
    df['alpha_4'] = df['alpha_4'].fillna(0)
    df['alpha_5'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['close_pct_2D'] * df['content_sent_net']
    df['alpha_5'] = df['alpha_5'].fillna(0)
    del df['title_sent_net'], df['content_sent_net']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BAB completed.')
    return df

def apply_alphas_VPB(df):
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['net_content_sent']
    df['alpha_2'] = (df['volume_ewm_10'] / df['volume_mean_30'] - 1) * df['net_title_sent']
    df['alpha_3'] = df['close_pct_1D'] / (df['close_std_5'] + 1e-09) * df['net_content_sent']
    df['alpha_4'] = df['close_pct_2D'] * df['net_title_sent']
    df['alpha_5'] = df['avg_price_pct_1D'] * (df['volume_ewm_20'] / df['volume_mean_30']) * (df['net_title_sent'] + df['net_content_sent'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VPB completed.')
    return df

def apply_alphas_NAB(df):
    df = df.fillna(0)
    net_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    net_title = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_1'] = net_content * df['close_pct_1D'] * df['close_std_5']
    df['alpha_2'] = -net_title * df['close_pct_1D'] * (df['volume'] / df['volume_mean_30'])
    df['alpha_3'] = net_title * (df['volume'] - df['volume_mean_30']) / df['volume_std_30']
    df['alpha_4'] = (net_content + net_title) * df['close_std_5'] * df['close_pct_2D']
    df['alpha_5'] = (net_content - net_title) * df['avg_price_std_5'] * df['close_pct_1D']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for NAB completed.')
    return df

def apply_alphas_TPB(df):
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_total_sent'] = df['net_content_sent'] + df['net_title_sent']
    eps = 1e-10
    df['alpha_1'] = df['close_pct_1D'] * df['net_content_sent'] / (df['close_std_5'] + eps)
    df['alpha_1'] = df['alpha_1'].fillna(0)
    df['alpha_2'] = -df['close_pct_1D'] * df['net_title_sent']
    df['alpha_2'] = df['alpha_2'].fillna(0)
    df['alpha_3'] = (df['volume_ewm_10'] / (df['volume_mean_30'] + eps) - 1) * df['net_content_sent']
    df['alpha_3'] = df['alpha_3'].fillna(0)
    df['alpha_4'] = (df['close_pct_2D'] - df['close_pct_1D']) * df['net_title_sent']
    df['alpha_4'] = df['alpha_4'].fillna(0)
    roll_mom = df['close_pct_1D'].rolling(window=10, min_periods=1)
    z_mom = (df['close_pct_1D'] - roll_mom.mean()) / (roll_mom.std() + eps)
    roll_vol = df['volume_std_30'].rolling(window=10, min_periods=1)
    z_vol = (df['volume_std_30'] - roll_vol.mean()) / (roll_vol.std() + eps)
    df['alpha_5'] = (z_mom + z_vol) * df['net_total_sent']
    df['alpha_5'] = df['alpha_5'].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for TPB completed.')
    return df

def apply_alphas_BVB(df):
    df['alpha_1'] = df['close_pct_1D'] * df['close_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_1'] = df['alpha_1'].fillna(0)
    df['alpha_2'] = (df['volume'] / df['volume_ewm_10'] - 1) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['alpha_2'].fillna(0)
    df['alpha_3'] = -(df['close'] / df['open'] - 1) * df['avg_price_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_3'] = df['alpha_3'].fillna(0)
    range_vol_ratio = (df['high'] - df['low']) / (df['close_std_5'] + 1e-08)
    df['alpha_4'] = (range_vol_ratio - range_vol_ratio.rolling(10).mean()) / (range_vol_ratio.rolling(10).std() + 1e-08) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_4'] = df['alpha_4'].fillna(0)
    df['alpha_5'] = df['close_pct_2D'] * df['volume_std_30'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_5'] = df['alpha_5'].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BVB completed.')
    return df

def apply_alphas_STB(df):

    def rolling_zscore(series, window=20):
        roll_mean = series.rolling(window=window).mean()
        roll_std = series.rolling(window=window).std()
        z = (series - roll_mean) / roll_std
        return z.fillna(method='ffill').fillna(0)
    mom_z = rolling_zscore(df['close_pct_1D'], 20)
    vol_z = rolling_zscore(df['close_std_5'], 20)
    content_net = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = mom_z * vol_z * content_net
    vol_ratio = df['volume'] / df['volume_mean_30']
    mom2_z = rolling_zscore(df['close_pct_2D'], 20)
    title_net = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_2'] = vol_ratio * mom2_z * title_net
    accel = df['close_pct_1D'] - df['close_pct_2D']
    accel_z = rolling_zscore(accel, 20)
    vol5_z = rolling_zscore(df['avg_price_std_5'], 20)
    df['alpha_3'] = accel_z * vol5_z * content_net
    vol_trend = (df['volume_ewm_10'] - df['volume_ewm_20']) / df['volume_ewm_20']
    vol_trend_z = rolling_zscore(vol_trend, 20)
    pos_sent = (df['title_sent_pos_disc'] + df['content_sent_pos_disc']).clip(0, 1)
    df['alpha_4'] = vol_trend_z * pos_sent
    total_sent = df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_5'] = mom_z * vol_z * total_sent
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for STB completed.')
    return df

def apply_alphas_PGB(df):

    def zscore(ser, window=20):
        """Return rolling Z-score of series ser (pandas Series)."""
        mean = ser.rolling(window=window, min_periods=window).mean()
        std = ser.rolling(window=window, min_periods=window).std()
        z = (ser - mean) / std
        z = z.replace([np.inf, -np.inf], np.nan)
        return z.fillna(0)
    df['alpha_1'] = zscore(df['close_pct_1D']) * zscore(df['avg_price_std_5']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    volume_ratio = df['volume_ewm_10'] / df['volume_mean_30']
    volume_ratio_z = zscore(volume_ratio)
    alpha2_raw = volume_ratio_z * zscore(df['close_pct_2D']) * df['title_sent_neg_disc']
    df['alpha_2'] = alpha2_raw.fillna(0)
    net_title_sent = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_3'] = zscore(df['avg_price_std_5']) * zscore(df['avg_price_pct_1D']) * net_title_sent
    df['alpha_4'] = -zscore(df['close_pct_2D']) * zscore(df['volume_std_30']) * df['content_sent_pos_disc']
    volume_anomaly = df['volume_ewm_20'] / df['volume_std_30']
    df['alpha_5'] = zscore(volume_anomaly) * zscore(df['avg_price_std_30']) * df['title_sent_neg_disc']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for PGB completed.')
    return df

def apply_alphas_VIB(df):
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * (1 + df['net_content_sent'])
    df['alpha_2'] = df['volume_ewm_10'] / df['volume_mean_30'] * df['close_pct_2D'] * (1 + df['net_title_sent'])
    df['alpha_3'] = df['close_std_5'] * df['close_pct_2D'] * (1 + 0.5 * (df['net_content_sent'] + df['net_title_sent']))
    df['alpha_4'] = df['volume_std_30'] * df['close_pct_1D'] * (1 + df['net_title_sent'])
    df['alpha_5'] = df['avg_price_std_5'] * df['close_pct_1D'] * (1 + df['net_content_sent'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VIB completed.')
    return df

def apply_alphas_KLB(df):
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['combined_polarity'] = df['title_polarity'] + df['content_polarity']
    df = df.fillna(method='ffill').fillna(0)
    df['alpha_1'] = df['close_pct_1D'] * df['combined_polarity']
    denominator = df["volume_mean_30"].replace(0, np.nan)
    df["volume_ratio"] = (df["volume_ewm_10"] / denominator).replace([np.inf, -np.inf], np.nan).fillna(0)
    df['alpha_2'] = (df['volume_ratio'] - 1) * df['combined_polarity']
    df['alpha_3'] = -df['close_pct_1D'] * df['close_std_5'] * df['combined_polarity']
    df['alpha_4'] = df['close_pct_2D'] + df['title_polarity'] * 0.001 + df['content_polarity'] * 0.002
    df['breakout'] = (df['close_pct_1D'] > 0) & (df['volume_ewm_10'] > 1.5 * df['volume_mean_30'])
    df['alpha_5'] = df['breakout'].astype(float) * df['combined_polarity']
    df.drop(
        columns=[
            "title_polarity",
            "content_polarity",
            "combined_polarity",
            "volume_ratio",
            "breakout",
        ],
        inplace=True,
    )
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for KLB completed.')
    return df

def apply_alphas_OCB(df):
    df['title_net_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_net_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['title_net_sent']
    df['alpha_2'] = df['close_std_5'] * df['close_pct_2D'] * df['content_net_sent']
    df['alpha_3'] = (df['volume'] / df['volume_mean_30'] - 1) * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_4'] = (df['avg_price_std_5'] - df['avg_price_std_30']) * df['close_pct_1D'] * df['title_net_sent']
    df['alpha_5'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * (df['close_pct_1D'] + df['close_pct_2D']) * df['content_net_sent']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for OCB completed.')
    return df

def apply_alphas_MSB(df):
    df = df.fillna(method='ffill').fillna(0)
    df['title_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = (df['close_pct_1D'] + df['avg_price_pct_1D']) * df['title_net'] * df['volume_ewm_10']
    df['alpha_2'] = df['close_pct_1D'] * df['content_net'] * df['close_std_5']
    df['alpha_3'] = df['title_net'] * (df['volume_ewm_20'] - df['volume_mean_30']) * df['avg_price_pct_1D']
    df['alpha_4'] = df['close_pct_2D'] * (df['title_net'] + df['content_net']) * df['avg_price_std_5']
    df['alpha_5'] = df['close_pct_1D'] * df['title_net'] * df['volume_ewm_10'] + df['avg_price_pct_1D'] * df['content_net'] * df['volume_mean_30']
    for col in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        mean = df[col].mean()
        std = df[col].std()
        if std != 0:
            df[col] = (df[col] - mean) / std
        else:
            df[col] = 0.0
    df.drop(columns=['title_net', 'content_net'], inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for MSB completed.')
    return df

def apply_alphas_VBB(df):
    epsilon = 1e-06
    df['alpha_1'] = df['close_pct_1D'] * (df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon)) * (1 + df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_2'] = df['avg_price_pct_1D'] * df['volume'].rank(pct=True) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = df['close_std_5'] * df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = df['volume_std_30'] / (df['volume_mean_30'] + epsilon) * df['avg_price_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_5'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['avg_price_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VBB completed.')
    return df
ALPHA_FUNCTIONS = {'ABB': apply_alphas_ABB, 'EIB': apply_alphas_EIB, 'SGB': apply_alphas_SGB, 'SHB': apply_alphas_SHB, 'TCB': apply_alphas_TCB, 'VCB': apply_alphas_VCB, 'ACB': apply_alphas_ACB, 'BID': apply_alphas_BID, 'CTG': apply_alphas_CTG, 'HDB': apply_alphas_HDB, 'MBB': apply_alphas_MBB, 'SSB': apply_alphas_SSB, 'LPB': apply_alphas_LPB, 'BAB': apply_alphas_BAB, 'VPB': apply_alphas_VPB, 'NAB': apply_alphas_NAB, 'TPB': apply_alphas_TPB, 'BVB': apply_alphas_BVB, 'STB': apply_alphas_STB, 'PGB': apply_alphas_PGB, 'VIB': apply_alphas_VIB, 'KLB': apply_alphas_KLB, 'OCB': apply_alphas_OCB, 'MSB': apply_alphas_MSB, 'VBB': apply_alphas_VBB}

def apply_alphas_company(df, ticker):
    if ticker in ALPHA_FUNCTIONS:
        return ALPHA_FUNCTIONS[ticker](df)
    else:
        print(f'No alpha function defined for {ticker}. Returning original DataFrame.')
        return df
