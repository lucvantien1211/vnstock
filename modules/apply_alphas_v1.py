import pandas as pd
import numpy as np
#gpt-oss-120b org prompt
def apply_alphas_ABB(df):
    df = df.copy()
    df['net_sentiment'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    def rolling_z(series, window=10):
        mean = series.rolling(window).mean()
        std = series.rolling(window).std(ddof=0)
        return ((series - mean) / (std + 1e-08)).fillna(0)

    def rolling_pct_rank(series, window=20):
        def last_rank(x):
            return pd.Series(x).rank(pct=True).iloc[-1]
        return series.rolling(window).apply(last_rank, raw=False).fillna(0)
    df['z_close_pct_1D'] = rolling_z(df['close_pct_1D'])
    df['z_avg_price_pct_1D'] = rolling_z(df['avg_price_pct_1D'])
    df['z_volume_std_30'] = rolling_z(df['volume_std_30'])
    df['z_close_std_5'] = rolling_z(df['close_std_5'])
    df['rank_volume_ewm_10'] = rolling_pct_rank(df['volume_ewm_10'])
    print('Applying alphas for ABB...')
    df['alpha_1'] = df['z_volume_std_30'] * df['z_close_pct_1D'] * df['net_sentiment']
    df['alpha_2'] = (df['volume_ewm_10'] - df['volume_mean_30']) / (df['volume_mean_30'] + 1e-08) * (1 + df['net_sentiment'])
    df['alpha_3'] = df['close_pct_2D'] / (df['z_close_std_5'] + 1e-08) * df['net_sentiment']
    df['alpha_4'] = df['rank_volume_ewm_10'] * df['z_avg_price_pct_1D'] * df['net_sentiment']
    df['alpha_5'] = df['z_close_std_5'] / (df['z_volume_std_30'] + 1e-08) + df['net_sentiment']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for ABB completed.')
    return df

def apply_alphas_EIB(df):
    df = df.copy()

    def rolling_z(series, window=20):
        """Rolling Z‑score with min_periods=1 to keep the first rows."""
        roll_mean = series.rolling(window, min_periods=1).mean()
        roll_std = series.rolling(window, min_periods=1).std(ddof=0).replace(0, np.nan)
        return (series - roll_mean) / roll_std
    df['close_pct_1D_z'] = rolling_z(df['close_pct_1D'])
    df['close_std_5_z'] = rolling_z(df['close_std_5'])
    df['avg_price_pct_1D_z'] = rolling_z(df['avg_price_pct_1D'])
    df['volume_ewm_20_z'] = rolling_z(df['volume_ewm_20'])
    df['volume_std_30_z'] = rolling_z(df['volume_std_30'])
    df['range'] = df['high'] - df['low']
    df['range_z'] = rolling_z(df['range'])
    df['vol_rank'] = df['close_std_5'].rank(pct=True)
    df['price_vol_rank'] = df['avg_price_std_5'].rank(pct=True)
    df['net_sent'] = df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc']
    print('Applying alphas for EIB...')
    df['alpha_1'] = df['close_pct_1D_z'] * df['close_std_5_z'] * df['net_sent']
    df['alpha_2'] = -df['avg_price_pct_1D_z'] * df['volume_ewm_20_z'] * (1 + df['title_sent_pos_disc'])
    df['alpha_3'] = df['range_z'] * df['volume_std_30_z'] * (1 - df['content_sent_neg_disc'])
    df['alpha_4'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_5'] = (df['vol_rank'] - df['price_vol_rank']) * df['net_sent']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for EIB completed.')
    return df

def apply_alphas_SGB(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df['net_sent_title'] = df['title_sent_pos_disc'] - df['title_sent_neg_disc']
    df['net_sent_content'] = df['content_sent_pos_disc'] - df['content_sent_neg_disc']
    df['net_sent_total'] = df['net_sent_title'] + df['net_sent_content']
    df['avg_price_pct_1D_z'] = (df['avg_price_pct_1D'] - df['avg_price_pct_1D'].rolling(window=30, min_periods=1).mean()) / df['avg_price_pct_1D'].rolling(window=30, min_periods=1).std()

    def pct_rank(series):
        return pd.Series(series).rank(pct=True).iloc[-1]
    df['vol_ewm10_rank'] = df['volume_ewm_10'].rolling(window=30, min_periods=1).apply(pct_rank, raw=False)
    df[['avg_price_pct_1D_z', 'vol_ewm10_rank']] = df[['avg_price_pct_1D_z', 'vol_ewm10_rank']].fillna(0)
    print('Applying alphas for SGB...')
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * df['net_sent_content']
    df['alpha_2'] = df['avg_price_pct_1D_z'] * df['net_sent_title']
    df['alpha_3'] = (df['volume_ewm_10'] / df['volume_mean_30'] - 1) * df['net_sent_total']
    df['alpha_4'] = df['close_std_5'] * df['close_pct_2D'] * (1 + df['net_sent_total'])
    df['alpha_5'] = df['close_pct_1D'] * ((df['close'] - df['open']) / df['open']) * df['net_sent_content']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SGB completed.')
    return df

def apply_alphas_SHB(df):
    df = df.copy()
    z_vol_ewm10 = (df['volume_ewm_10'] - df['volume_ewm_10'].rolling(20).mean()) / df['volume_ewm_10'].rolling(20).std()
    z_vol_ewm20 = (df['volume_ewm_20'] - df['volume_ewm_20'].rolling(20).mean()) / df['volume_ewm_20'].rolling(20).std()
    z_close_std5 = (df['close_std_5'] - df['close_std_5'].rolling(20).mean()) / df['close_std_5'].rolling(20).std()
    z_close_price = (df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std()
    r_vol_ewm10 = df['volume_ewm_10'].rank(pct=True)
    r_close_std5 = df['close_std_5'].rank(pct=True)
    net_title = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    net_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    print('Applying alphas for SHB...')
    df['alpha_1'] = z_vol_ewm10 * df['close_pct_1D'] * net_content
    df['alpha_2'] = z_close_std5 * (1 + net_title)
    df['alpha_3'] = df['close_pct_2D'] * (df['volume_mean_30'] / df['volume_mean_30'].rolling(30).mean()) * net_content
    df['alpha_4'] = df['avg_price_pct_1D'] * z_vol_ewm20 * (1 + df['title_sent_pos_disc']) * (1 + df['content_sent_neg_disc'])
    df['alpha_5'] = z_close_price * r_close_std5 * net_title
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SHB completed.')
    return df

def apply_alphas_TCB(df):
    df = df.copy()
    print('Applying alphas for TCB...')
    df = df.sort_index()
    rw = 20
    df['z_close_pct_1D'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(rw).mean()) / df['close_pct_1D'].rolling(rw).std()
    df['z_volume'] = (df['volume'] - df['volume'].rolling(rw).mean()) / df['volume'].rolling(rw).std()
    df['z_close_std_5'] = (df['close_std_5'] - df['close_std_5'].rolling(rw).mean()) / df['close_std_5'].rolling(rw).std()
    df[['z_close_pct_1D', 'z_volume', 'z_close_std_5']] = df[['z_close_pct_1D', 'z_volume', 'z_close_std_5']].fillna(0)
    df['net_sent_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_sent_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent'] = df['net_sent_title'] + df['net_sent_content']
    df['vol_dev'] = (df['volume'] - df['volume_mean_30']) / df['volume_mean_30']
    df['alpha_1'] = df['z_close_pct_1D'] * df['close_std_5'] * df['net_sent']
    df['alpha_2'] = -df['avg_price_pct_1D'] * df['volume_ewm_10'] * (1 + df['net_sent'])
    df['alpha_3'] = df['close_pct_2D'] * df['volume_ewm_20'] * (1 + 0.5 * df['net_sent'])
    df['alpha_4'] = df['vol_dev'] * df['net_sent']
    df['alpha_5'] = df['z_close_pct_1D'] * df['close_std_5'] * (1 + 0.3 * df['net_sent'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for TCB completed.')
    return df

def apply_alphas_ACB(df):
    df = df.copy()
    print('Applying alphas for ACB...')
    df = df.fillna(method='ffill').fillna(method='bfill')
    df['z_close'] = (df['close'] - df['close'].rolling(30).mean()) / df['close'].rolling(30).std()
    df['z_volume'] = (df['volume'] - df['volume'].rolling(30).mean()) / df['volume'].rolling(30).std()
    df['z_close_std_5'] = (df['close_std_5'] - df['close_std_5'].rolling(30).mean()) / df['close_std_5'].rolling(30).std()
    df['rank_close_pct_1D'] = df['close_pct_1D'].rolling(5).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
    df['net_sent'] = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['close_std_5'] * df['net_sent']
    df['alpha_2'] = df['avg_price_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = -(df['close'] - df['close'].rolling(30).mean()) / df['avg_price_std_30'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = (df['high'] - df['low']) / df['volume'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['net_sent']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for ACB completed.')
    return df

def apply_alphas_BID(df):
    df = df.copy()
    print('Applying alphas for BID...')
    close_z = (df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std()
    vol_mean_z = (df['volume_mean_30'] - df['volume_mean_30'].rolling(20).mean()) / df['volume_mean_30'].rolling(20).std()
    rank_close = df['close'].rank(pct=True)
    rank_open = df['open'].rank(pct=True)
    rank_vol = df['volume'].rank(pct=True)
    sent_net = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc'] - df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['volume_std_30'] * sent_net
    df['alpha_2'] = df['close_std_5'] / (df['volume_ewm_10'] + 1e-06) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = (rank_close - rank_open) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']) - rank_vol * (df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = close_z * vol_mean_z * sent_net
    df['alpha_5'] = (df['close'] - df['open']) / (df['open'] + 1e-06) * (df['volume_ewm_20'] / (df['volume_mean_30'] + 1e-06)) * sent_net
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BID completed.')
    return df

def apply_alphas_CTG(df):
    df = df.copy()
    print('Applying alphas for CTG...')
    df['z_close_pct_1D'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(10).mean()) / df['close_pct_1D'].rolling(10).std()
    df['z_close_pct_2D'] = (df['close_pct_2D'] - df['close_pct_2D'].rolling(10).mean()) / df['close_pct_2D'].rolling(10).std()
    df['z_volume_ewm_10'] = (df['volume_ewm_10'] - df['volume_ewm_10'].rolling(20).mean()) / df['volume_ewm_10'].rolling(20).std()
    df['z_volume_ewm_20'] = (df['volume_ewm_20'] - df['volume_ewm_20'].rolling(20).mean()) / df['volume_ewm_20'].rolling(20).std()
    df['z_close_std_5'] = (df['close_std_5'] - df['close_std_5'].rolling(30).mean()) / df['close_std_5'].rolling(30).std()
    df['z_volume_std_30'] = (df['volume_std_30'] - df['volume_std_30'].rolling(30).mean()) / df['volume_std_30'].rolling(30).std()
    df['rank_close'] = df['close'].rank(pct=True)
    df['net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['z_close_pct_1D'] * df['z_volume_ewm_10'] * (df['net_title'] + df['net_content'])
    df['alpha_2'] = df['z_close_std_5'] * df['z_close_pct_2D'] * df['net_title']
    df['alpha_3'] = -df['z_close_pct_1D'] * (1 + df['net_content'])
    df['alpha_4'] = (df['rank_close'] - df['open'].rank(pct=True)) * df['net_title']
    df['alpha_5'] = (df['z_volume_ewm_20'] - df['z_volume_ewm_10']) * (df['net_title'] + df['net_content'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for CTG completed.')
    return df

def apply_alphas_HDB(df):
    df = df.copy()
    print('Applying alphas for HDB...')
    close_ret_z = (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean()) / df['close_pct_1D'].rolling(5).std()
    close_ret_z = close_ret_z.fillna(0)
    vol_z_10 = (df['volume'] - df['volume'].rolling(10).mean()) / df['volume'].rolling(10).std()
    vol_z_10 = vol_z_10.fillna(0)
    vol_ewm10_rank = df['volume_ewm_10'].rank(pct=True) * 2 - 1
    close_ewm5 = df['close'].ewm(span=5, adjust=False).mean()
    net_sent = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc'] - df['content_sent_neg_disc']
    net_sent = net_sent.replace(0, 0)
    net_sent = net_sent.fillna(0)
    df['alpha_1'] = close_ret_z * df['close_std_5'] * net_sent
    df['alpha_2'] = -df['close_pct_2D'] * vol_ewm10_rank * (1 - net_sent)
    price_gap = df['close'] - close_ewm5
    df['alpha_3'] = -price_gap * net_sent
    vol_spike = (df['volume'] - df['volume_mean_30']) / df['volume_std_30']
    df['alpha_4'] = vol_spike * net_sent
    title_neg_bias = df['title_sent_neg_disc']
    df['alpha_5'] = df['close_std_5'] * df['close_pct_1D'] * (1 + net_sent) + title_neg_bias
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for HDB completed.')
    return df

def apply_alphas_MBB(df):
    df = df.copy()
    print('Applying alphas for MBB...')
    df['close_pct_1D_z'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean()) / df['close_pct_1D'].rolling(5).std()
    df['close_pct_1D_rank'] = df['close_pct_1D'].rolling(10).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
    df['volume_ewm_10_z'] = (df['volume_ewm_10'] - df['volume_ewm_10'].rolling(20).mean()) / df['volume_ewm_10'].rolling(20).std()
    sentiment_cols = ['title_sent_pos_disc', 'title_sent_neg_disc', 'content_sent_pos_disc', 'content_sent_neg_disc']
    df['sentiment_net'] = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']
    df['sentiment_net'] = df['sentiment_net'].apply(lambda x: 1 if x > 0 else -1 if x < 0 else 0)
    df.fillna(0, inplace=True)
    df['alpha_1'] = df['close_std_5'] * df['close_pct_1D'] * df['sentiment_net']
    df['alpha_2'] = df['volume'] * df['close_pct_1D'] * (1 + df['title_sent_pos_disc']) * (1 + df['content_sent_neg_disc'])
    df['alpha_3'] = -df['close_pct_1D_z'] * (1 - df['sentiment_net'])
    df['alpha_4'] = df['volume_ewm_10_z'] + df['sentiment_net']
    df['alpha_5'] = df['close_std_5'] * df['close_pct_2D'] + df['sentiment_net']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for MBB completed.')
    return df

def apply_alphas_SSB(df):
    df = df.copy()
    print('Applying alphas for SSB...')
    df['net_sent'] = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc'] - df['content_sent_neg_disc']
    df['close_z'] = (df['close'] - df['close'].rolling(window=10).mean()) / df['close'].rolling(window=10).std()

    def _rank_last(x):
        return pd.Series(x).rank(pct=True).iloc[-1]
    df['vol_ewm20_rank'] = df['volume_ewm_20'].rolling(window=20).apply(_rank_last, raw=False)
    df[['close_z', 'vol_ewm20_rank']] = df[['close_z', 'vol_ewm20_rank']].fillna(0)
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] / df['volume_ewm_10'] * df['net_sent']
    df['alpha_3'] = df['close_z'] * (1 + df['net_sent'])
    df['alpha_4'] = df['vol_ewm20_rank'] * df['close_pct_2D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_pct_1D'] * df['net_sent']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SSB completed.')
    return df

def apply_alphas_VCB(df):

    def rolling_zscore(s, window):
        """z‑score of a series over a rolling window."""
        mu = s.rolling(window, min_periods=1).mean()
        sigma = s.rolling(window, min_periods=1).std(ddof=0).replace(0, np.nan)
        return (s - mu) / sigma

    def rank_pct(s):
        """Percent‑rank (0‑1) of the current value within the full series."""
        return s.rank(pct=True)
    df = df.copy()
    df = df.sort_index()
    df = df.fillna(method='ffill')
    df = df.fillna(method='bfill')
    net_sent_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * net_sent_content
    net_sent_title = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    price_accel = df['close_pct_2D'] - df['close_pct_1D']
    vol_ratio = df['volume_ewm_10'] / df['volume_mean_30']
    df['alpha_2'] = price_accel * net_sent_title * vol_ratio
    title_polarity = df['title_sent_pos_disc'] - df['title_sent_neg_disc']
    df['alpha_3'] = df['avg_price_pct_1D'] * df['close_std_5'] * title_polarity
    net_sent_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    price_rank = rank_pct(df['close'])
    df['alpha_4'] = price_rank * net_sent_content
    net_sent_overall = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']
    vol_ewm20_rel = (df['volume_ewm_20'] - df['volume_mean_30']) / df['volume_mean_30']
    df['alpha_5'] = vol_ewm20_rel * net_sent_overall
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VCB completed.')
    return df

def apply_alphas_LPB(df):
    numeric_cols = ['close_std_5', 'close_pct_1D', 'close_pct_2D', 'avg_price_pct_1D', 'avg_price_std_5', 'volume_ewm_10', 'volume_ewm_20', 'volume_std_30', 'rel_vol']
    df['rel_vol'] = df['volume'] / df['volume_mean_30']
    for col in numeric_cols:
        df[f'{col}_z'] = (df[col] - df[col].mean()) / df[col].std()
    df['pol_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['pol_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D_z'] * df['volume_ewm_10_z'] * df['pol_content']
    df['alpha_2'] = df['close_std_5_z'] * df['avg_price_pct_1D_z'] * df['pol_title']
    df['alpha_3'] = df['rel_vol_z'] * (1 + 0.5 * df['title_sent_pos_disc']) * (1 - 0.5 * df['title_sent_neg_disc'])
    df['alpha_4'] = df['close_pct_2D_z'] * df['volume_ewm_20_z'] * df['pol_content']
    df['alpha_5'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-06) * df['pol_title'] * df['avg_price_std_5_z']
    df.fillna(method='ffill', inplace=True)
    df.fillna(0, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for LPB completed.')
    return df

def apply_alphas_BAB(df):
    df = df.ffill().fillna(0)
    numeric_cols = ['close_pct_1D', 'close_pct_2D', 'close_std_5', 'avg_price_pct_1D', 'volume_ewm_10', 'volume_ewm_20', 'volume_mean_30', 'volume_std_30']
    for col in numeric_cols:
        roll_mean = df[col].rolling(window=5, min_periods=1).mean()
        roll_std = df[col].rolling(window=5, min_periods=1).std().replace(0, 1e-06)
        df[f'z_{col}'] = (df[col] - roll_mean) / roll_std
    df['sentiment_net'] = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']
    df['rank_close_pct_2D'] = df['close_pct_2D'].rank(pct=True)
    df['rank_z_close_pct_1D'] = df['z_close_pct_1D'].rank(pct=True)
    df['alpha_1'] = df['z_close_pct_1D'] * df['z_volume_ewm_10'] * df['sentiment_net']
    df['alpha_2'] = (df['z_avg_price_pct_1D'] - df['z_close_pct_1D']) * (df['z_volume_mean_30'] + 1e-06) ** (-1) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = df['rank_close_pct_2D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']) - df['rank_close_pct_2D'] * (df['title_sent_neg_disc'].abs() + df['content_sent_neg_disc'].abs())
    df['alpha_4'] = (df['z_avg_price_pct_1D'] - df['z_close_pct_1D']) * (1 + df['title_sent_pos_disc']) * (1 + df['content_sent_neg_disc'])
    df['alpha_5'] = (df['z_volume_ewm_20'] - df['z_volume_ewm_10']) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BAB completed.')
    return df

def apply_alphas_VPB(df):
    df = df.copy()
    df = df.ffill().bfill()
    z_close_pct_1D = (df['close_pct_1D'] - df['close_pct_1D'].rolling(10).mean()) / df['close_pct_1D'].rolling(10).std()
    z_volume_ewm_10 = (df['volume_ewm_10'] - df['volume_ewm_10'].rolling(10).mean()) / df['volume_ewm_10'].rolling(10).std()
    rank_close_pct_2D = df['close_pct_2D'].rank(pct=True)
    net_sent = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - (df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_1'] = df['close_std_5'] * z_close_pct_1D * net_sent
    df['alpha_2'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = (df['avg_price_pct_1D'] - df['avg_price_pct_1D'].rolling(10).mean()) / (df['avg_price_pct_1D'].rolling(10).std() + 1e-08) * net_sent
    df['alpha_4'] = rank_close_pct_2D * (1 + net_sent)
    df['alpha_5'] = df['volume_std_30'] / (df['volume_mean_30'] + 1e-08) * net_sent
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VPB completed.')
    return df

def apply_alphas_NAB(df):
    vol_z = (df['volume'] - df['volume'].rolling(20).mean()) / df['volume'].rolling(20).std()
    vol_z = vol_z.fillna(0)
    close_z = (df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std()
    close_z = close_z.fillna(0)
    avgprice_rank_10 = df['avg_price_pct_1D'].rolling(10).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
    avgprice_rank_10 = avgprice_rank_10.fillna(0)
    net_sent = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']
    net_sent = net_sent.fillna(0)
    df['alpha_1'] = df['close_pct_1D'] * net_sent
    df['alpha_2'] = df['close_std_5'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc']).fillna(0)
    df['alpha_3'] = vol_z * (df['title_sent_pos_disc'] + df['title_sent_neg_disc']).fillna(0)
    vol_ewm10_chg = df['volume_ewm_10'].pct_change().fillna(0)
    df['alpha_4'] = vol_ewm10_chg * (df['content_sent_pos_disc'] - df['content_sent_neg_disc']).fillna(0)
    df['alpha_5'] = avgprice_rank_10 * net_sent
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for NAB completed.')
    return df

def apply_alphas_TPB(df):
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    def zscore(series: pd.Series, window: int=20) -> pd.Series:
        """Return (x - μ) / σ computed over a rolling window."""
        mu = series.rolling(window, min_periods=1).mean()
        sigma = series.rolling(window, min_periods=1).std(ddof=0)
        sigma = sigma.replace(0, np.nan)
        return (series - mu) / sigma
    df['close_pct_1D_z'] = zscore(df['close_pct_1D'])
    df['volume_ewm_10_z'] = zscore(df['volume_ewm_10'])
    df['close_std_5_z'] = zscore(df['close_std_5'])
    df['avg_price_pct_1D_z'] = zscore(df['avg_price_pct_1D'])
    df['close_pct_2D_z'] = zscore(df['close_pct_2D'])
    df['volume_mean_30_z'] = zscore(df['volume_mean_30'])
    df['vol_ewm20_z'] = zscore(df['volume_ewm_20'])
    df['net_sent_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_sent_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent_total'] = df['net_sent_title'] + df['net_sent_content']
    df['alpha_1'] = df['close_pct_1D_z'] * df['volume_ewm_10_z'] * df['net_sent_total']
    vol_ratio = df['close_std_5_z'] / df['volume_mean_30_z'].replace(0, np.nan)
    df['alpha_2'] = vol_ratio * (1 + df['net_sent_title'])
    df['alpha_3'] = (df['avg_price_pct_1D_z'] - df['close_pct_2D_z']) * df['net_sent_total']
    df['rank_close_1d'] = df['close_pct_1D'].rank(pct=True)
    df['alpha_4'] = df['rank_close_1d'] * (1 + 2 * df['title_sent_neg_disc'])
    df['alpha_5'] = (df['vol_ewm20_z'] - df['volume_mean_30_z']) * df['net_sent_total']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for TPB completed.')
    return df

def apply_alphas_BVB(df):
    df['net_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['z_close_pct_1D'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean()) / df['close_pct_1D'].rolling(5).std()
    df['z_volume'] = (df['volume'] - df['volume'].rolling(5).mean()) / df['volume'].rolling(5).std()
    df[['z_close_pct_1D', 'z_volume']] = df[['z_close_pct_1D', 'z_volume']].fillna(0)
    df['vol_mom'] = df['close_pct_1D'] * df['close_std_5']
    df['rel_vol_ewm10'] = (df['volume'] - df['volume_ewm_10']) / df['volume_ewm_10']
    df['rel_vol_ewm10'] = df['rel_vol_ewm10'].replace([np.inf, -np.inf], 0).fillna(0)
    df['alpha_1'] = df['vol_mom'] * df['net_sent']
    df['alpha_2'] = df['rel_vol_ewm10'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = df['close_pct_2D'] * (df['volume'] / df['volume_mean_30']).replace([np.inf, -np.inf], 0) * (1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['volume_rank'] = df['volume'].rank(pct=True)
    df['alpha_4'] = df['z_close_pct_1D'] * df['volume_rank'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = df['avg_price_pct_1D'] * (1 + df['avg_price_std_5']) * df['net_sent']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BVB completed.')
    return df

def apply_alphas_STB(df):
    df = df.sort_index()
    lookback = 20
    df['close_pct_1D_z'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(lookback).mean()) / df['close_pct_1D'].rolling(lookback).std()
    df['volume_ewm_10_z'] = (df['volume_ewm_10'] - df['volume_ewm_10'].rolling(lookback).mean()) / df['volume_ewm_10'].rolling(lookback).std()
    df['avg_price_std_5_z'] = (df['avg_price_std_5'] - df['avg_price_std_5'].rolling(lookback).mean()) / df['avg_price_std_5'].rolling(lookback).std()
    df['close_std_5_z'] = (df['close_std_5'] - df['close_std_5'].rolling(lookback).mean()) / df['close_std_5'].rolling(lookback).std()
    df[['close_pct_1D_z', 'volume_ewm_10_z', 'avg_price_std_5_z', 'close_std_5_z']] = df[['close_pct_1D_z', 'volume_ewm_10_z', 'avg_price_std_5_z', 'close_std_5_z']].fillna(0)
    df['net_sent'] = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - (df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_1'] = df['close_pct_1D_z'] * df['volume_std_30'] * df['net_sent']
    df['alpha_2'] = df['close_std_5_z'] * df['volume_ewm_10_z'] * (1 + 0.5 * (df['content_sent_pos_disc'] + df['title_sent_pos_disc']))
    df['alpha_3'] = df['close_pct_2D'] * df['avg_price_std_5_z'] * (1 - 0.7 * df['title_sent_neg_disc'])
    df['alpha_4'] = (df['volume_ewm_10'] - df['volume_ewm_20']) / df['volume_ewm_20'].replace(0, np.nan) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_5'] = ((df['close'] - df['open']) / df['close']).replace([np.inf, -np.inf], np.nan).fillna(0) * (1 + df['title_sent_neg_disc'] * -0.8)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for STB completed.')
    return df

def apply_alphas_PGB(df):
    df['z_close_pct_1D'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(30).mean()) / df['close_pct_1D'].rolling(30).std()
    df['rank_vol_ewm10'] = df['volume_ewm_10'].rank(pct=True)
    df['net_sentiment'] = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']
    df['any_neg_sent'] = df[['title_sent_neg_disc', 'content_sent_neg_disc']].max(axis=1)
    df = df.fillna(0)
    df['alpha_1'] = df['close_std_5'] * df['close_pct_2D'] * df['net_sentiment']
    df['alpha_2'] = df['rank_vol_ewm10'] * df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = df['z_close_pct_1D'] * df['net_sentiment'] + df['avg_price_std_5']
    df['alpha_4'] = df['volume_std_30'] * np.sign(df['close_pct_2D'] - df['close_pct_2D'].shift(1)) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_5'] = df['volume_ewm_20'] * df['close_std_5'] * df['any_neg_sent']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for PGB completed.')
    return df

def apply_alphas_VIB(df):
    df['z_close_pct_1D'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean()) / df['close_pct_1D'].rolling(5).std()
    df['z_close_pct_1D'] = df['z_close_pct_1D'].fillna(0)
    df['r_close_std_5'] = df['close_std_5'].rolling(5).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) else np.nan, raw=False)
    df['r_close_std_5'] = df['r_close_std_5'].fillna(0)
    net_sent_1 = df['content_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_1'] = df['z_close_pct_1D'] * df['volume_ewm_10'] * net_sent_1
    df['alpha_1'] = df['alpha_1'].fillna(0)
    title_net = df['title_sent_pos_disc'] - df['title_sent_neg_disc']
    df['alpha_2'] = df['close_std_5'] / (df['volume_std_30'] + 1e-06) * title_net
    df['alpha_2'] = df['alpha_2'].fillna(0)
    range_squeeze = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-06)
    net_sent_3 = df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - df['title_sent_neg_disc'] - df['content_sent_neg_disc']
    df['alpha_3'] = range_squeeze * net_sent_3
    df['alpha_3'] = df['alpha_3'].fillna(0)
    price_diff = df['avg_price_pct_1D'] - df['close_pct_1D']
    rank_price_diff = price_diff.rolling(5).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1] if len(x) else np.nan, raw=False)
    rank_price_diff = rank_price_diff.fillna(0)
    title_dir = df['title_sent_pos_disc'] - df['title_sent_neg_disc']
    df['alpha_4'] = rank_price_diff * title_dir
    df['alpha_4'] = df['alpha_4'].fillna(0)
    vol_momentum = (df['volume_ewm_20'] - df['volume_mean_30']) / (df['volume_mean_30'] + 1e-06)
    net_sent_5 = df['content_sent_pos_disc'] + df['title_sent_pos_disc'] - df['content_sent_neg_disc'] - df['title_sent_neg_disc']
    df['alpha_5'] = vol_momentum * net_sent_5
    df['alpha_5'] = df['alpha_5'].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VIB completed.')
    return df

def apply_alphas_KLB(df):

    def rolling_z(series, window=30):
        """Rolling Z‑score; returns 0 for NaNs."""
        z = (series - series.rolling(window).mean()) / series.rolling(window).std()
        return z.fillna(0)

    def rolling_rank(series, window=10):
        """Rolling percentile rank (0‑1) of the latest value."""

        def _rank(x):
            return pd.Series(x).rank(pct=True).iloc[-1]
        return series.rolling(window).apply(_rank, raw=False).fillna(0)
    net_sent_1 = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['volume_ewm_10'] * net_sent_1
    df['alpha_1'] = df['alpha_1'].fillna(0)
    title_polarity = df['title_sent_pos_disc'] - df['title_sent_neg_disc']
    vol_ratio = df['close_std_5'] / (df['volume_std_30'] + 1e-09)
    df['alpha_2'] = vol_ratio * title_polarity
    df['alpha_2'] = df['alpha_2'].fillna(0)
    title_w_up = 1 + 0.5 * df['title_sent_pos_disc']
    title_w_down = 1 - 0.5 * df['title_sent_neg_disc']
    df['alpha_3'] = (df['avg_price_pct_1D'] - df['close_pct_2D']) * title_w_up * title_w_down
    df['alpha_3'] = df['alpha_3'].fillna(0)
    price_spread = df['close'] - df['open']
    sent_filter = 1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc']
    spread_adj = price_spread * sent_filter
    df['alpha_4'] = rolling_rank(spread_adj, window=10)
    z_vol = rolling_z(df['volume'], window=30)
    net_sent_5 = df['content_sent_pos_disc'] + df['title_sent_neg_disc']
    df['alpha_5'] = z_vol * net_sent_5
    df['alpha_5'] = df['alpha_5'].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for KLB completed.')
    return df

def apply_alphas_OCB(df):
    df = df.sort_index()
    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc', 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0)
    df = df.ffill().bfill()
    df['close_z_30'] = (df['close'] - df['close'].rolling(30).mean()) / df['close'].rolling(30).std()
    df['open_z_30'] = (df['open'] - df['open'].rolling(30).mean()) / df['open'].rolling(30).std()
    df['close_rank'] = df['close'].rank(method='average')
    df['open_rank'] = df['open'].rank(method='average')
    sent_pos = df['title_sent_pos_disc'] + df['content_sent_pos_disc']
    sent_neg = df['title_sent_neg_disc'].abs() + df['content_sent_neg_disc'].abs()
    df['sent_net'] = sent_pos - sent_neg
    epsilon = 1e-09
    df['alpha_1'] = df['close_pct_1D'] * df['volume_ewm_10'] / (df['volume_std_30'] + epsilon) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] / (df['avg_price_std_5'] + epsilon) * (1 + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = (df['close_pct_2D'] - df['close_pct_1D']) * (df['volume_mean_30'] / (df['volume_ewm_20'] + epsilon)) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = df['avg_price_pct_1D'] * df['volume'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = (df['close_rank'] - df['open_rank']) * df['sent_net']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for OCB completed.')
    return df

def apply_alphas_MSB(df):

    def rolling_z(series, window=20):
        """Rolling Z‑score: (x‑μ)/σ over a moving window."""
        mu = series.rolling(window, min_periods=1).mean()
        sigma = series.rolling(window, min_periods=1).std(ddof=0).replace(0, np.nan)
        return (series - mu) / sigma

    def pct_rank(series):
        """Percentile rank of each observation within the whole series."""
        return series.rank(pct=True)
    df['close_pct_1D_z'] = rolling_z(df['close_pct_1D'])
    df['close_std_5_z'] = rolling_z(df['close_std_5'])
    df['avg_price_pct_1D_z'] = rolling_z(df['avg_price_pct_1D'])
    df['volume_ewm_10_z'] = rolling_z(df['volume_ewm_10'])
    df['volume_ewm_20_z'] = rolling_z(df['volume_ewm_20'])
    df['volume_std_30_z'] = rolling_z(df['volume_std_30'])
    df['close_pct_2D_z'] = rolling_z(df['close_pct_2D'])
    df['close_rank'] = pct_rank(df['close'])
    df['open_rank'] = pct_rank(df['open'])
    df['pos_polarity'] = (df['title_sent_pos_disc'] + df['content_sent_pos_disc']).clip(0, 1)
    df['neg_polarity'] = (df['title_sent_neg_disc'] + df['content_sent_neg_disc']).clip(-1, 0)
    df['net_polarity'] = df['pos_polarity'] + df['neg_polarity']
    df['alpha_1'] = df['close_pct_1D_z'] * df['close_std_5_z'] * df['net_polarity']
    df['alpha_2'] = (df['avg_price_pct_1D_z'] - df['close_std_5_z']) * (1 + df['title_sent_neg_disc'])
    df['alpha_3'] = df['volume_ewm_10_z'] * (1 + df['content_sent_pos_disc']) - df['volume_ewm_20_z'] * (1 + df['content_sent_neg_disc'])
    df['alpha_4'] = (df['close_rank'] - df['open_rank']) * df['net_polarity']
    df['alpha_5'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-06) * (df['pos_polarity'] - df['neg_polarity'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for MSB completed.')
    return df

def apply_alphas_VBB(df):

    def zscore(series, window=20):
        """Rolling Z‑score."""
        return (series - series.rolling(window).mean()) / series.rolling(window).std()

    def rank(series, window=10):
        """Rolling percentile rank (0‑1)."""
        return series.rolling(window).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    net_sent = (df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc']).fillna(0)
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * net_sent
    df['alpha_2'] = df['avg_price_pct_1D'] * (1 + net_sent) * zscore(df['close_std_5'], window=10)
    title_pos = df['title_sent_pos_disc'].replace(0, np.nan)
    df['alpha_3'] = df['volume_ewm_10'] / df['volume_mean_30'] * df['close_pct_2D'] * title_pos
    df['alpha_3'] = df['alpha_3'].fillna(0)
    df['alpha_4'] = rank(df['close'], window=10) * net_sent
    pos_sent = (df['title_sent_pos_disc'] + df['content_sent_pos_disc']).clip(upper=1)
    vol_factor = df['close_std_5'] / df['close_std_5'].rolling(5).mean()
    df['alpha_5'] = (df['close_pct_1D'] - df['close_pct_2D']) * vol_factor * pos_sent
    df['alpha_5'] = df['alpha_5'].replace([np.inf, -np.inf], np.nan).fillna(0)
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
