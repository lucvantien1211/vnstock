import pandas as pd
import numpy as np


def apply_alphas_ABB(df):
    df = df.copy()
    print('Applying alphas for ABB...')

    def rolling_mean(series, window, min_periods=1):
        return series.rolling(window=window, min_periods=min_periods).mean()

    def rolling_std(series, window, min_periods=2):
        return series.rolling(window=window, min_periods=min_periods).std()

    def zscore(series, window):
        mean = rolling_mean(series, window)
        std = rolling_std(series, window)
        return (series - mean) / (std + 1e-10)
    df['avg_price'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4.0
    df['net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_total'] = df['net_title'] + df['net_content']
    df['close_ma_5'] = rolling_mean(df['close'], 5)
    df['close_ma_10'] = rolling_mean(df['close'], 10)
    df['close_ma_20'] = rolling_mean(df['close'], 20)
    df['avg_price_ma_5'] = rolling_mean(df['avg_price'], 5)
    df['avg_price_ma_10'] = rolling_mean(df['avg_price'], 10)
    df['avg_price_ma_20'] = rolling_mean(df['avg_price'], 20)
    df['z_close_5'] = zscore(df['close'], 5)
    df['z_close_10'] = zscore(df['close'], 10)
    df['z_close_20'] = zscore(df['close'], 20)
    df['z_volume_5'] = zscore(df['volume'], 5)
    df['z_volume_10'] = zscore(df['volume'], 10)
    df['z_volume_20'] = zscore(df['volume'], 20)
    df['z_close_pct_1D_5'] = zscore(df['close_pct_1D'], 5)
    df['z_close_pct_1D_10'] = zscore(df['close_pct_1D'], 10)
    df['z_avg_price_pct_1D_5'] = zscore(df['avg_price_pct_1D'], 5)
    df['z_avg_price_pct_1D_10'] = zscore(df['avg_price_pct_1D'], 10)
    epsilon = 1e-10
    df['alpha_1'] = df['close_pct_1D'] * df['volume_ewm_10'] * df['net_total']
    df['alpha_2'] = df['close_pct_1D'] * df['volume_ewm_20'] * df['net_total']
    df['alpha_3'] = df['close_pct_1D'] * df['volume_mean_30'] * df['net_total']
    df['alpha_4'] = df['avg_price_pct_1D'] * df['volume_ewm_10'] * df['net_title']
    df['alpha_5'] = df['avg_price_pct_1D'] * df['volume_ewm_20'] * df['net_title']
    df['alpha_6'] = df['avg_price_pct_1D'] * df['volume_mean_30'] * df['net_title']
    df['alpha_7'] = df['close_pct_2D'] * df['volume_ewm_10'] * df['net_content']
    df['alpha_8'] = df['close_pct_2D'] * df['volume_ewm_20'] * df['net_content']
    df['alpha_9'] = df['close_pct_2D'] * df['volume_mean_30'] * df['net_content']
    df['alpha_10'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['volume_std_30'] * df['net_total']
    df['alpha_11'] = df['close_pct_1D'] * (df['volume_ewm_10'] - df['volume_mean_30']) * df['net_total']
    df['alpha_12'] = df['avg_price_pct_1D'] * (df['volume_ewm_20'] - df['volume_mean_30']) * df['net_title']
    df['alpha_13'] = df['close_pct_1D'] * (df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon)) * df['net_total']
    df['alpha_14'] = df['avg_price_pct_1D'] * (df['volume_ewm_20'] / (df['volume_mean_30'] + epsilon)) * df['net_title']
    df['alpha_15'] = df['close_pct_2D'] * (df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon)) * df['net_content']
    df['alpha_16'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['volume_ewm_10'] * df['net_total']
    df['alpha_17'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['volume_ewm_20'] * df['net_title']
    df['alpha_18'] = df['close_pct_1D'] * (df['volume_ewm_10'] - df['volume_ewm_20']) * df['net_content']
    df['alpha_19'] = df['avg_price_pct_1D'] * (df['volume_ewm_10'] - df['volume_ewm_20']) * df['net_total']
    df['alpha_20'] = df['close_pct_1D'] * (df['volume_ewm_20'] - df['volume_ewm_10']) * df['net_total']
    df['alpha_21'] = df['close_pct_1D'] / (df['close_std_5'] + epsilon) * df['net_total']
    df['alpha_22'] = df['close_pct_2D'] / (df['close_std_5'] + epsilon) * df['net_total']
    df['alpha_23'] = df['avg_price_pct_1D'] / (df['avg_price_std_5'] + epsilon) * df['net_title']
    df['alpha_24'] = df['close_pct_1D'] / (df['avg_price_std_5'] + epsilon) * df['net_content']
    df['alpha_25'] = df['close_pct_1D'] / (df['avg_price_std_30'] + epsilon) * df['net_total']
    df['alpha_26'] = df['close_pct_2D'] / (df['avg_price_std_30'] + epsilon) * df['net_title']
    df['alpha_27'] = df['avg_price_pct_1D'] / (df['close_std_5'] + epsilon) * df['net_content']
    df['alpha_28'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) / (df['close_std_5'] + epsilon) * df['net_total']
    df['alpha_29'] = df['close_pct_1D'] / (df['volume_std_30'] + epsilon) * df['net_total']
    df['alpha_30'] = df['avg_price_pct_1D'] / (df['volume_std_30'] + epsilon) * df['net_title']
    df['alpha_31'] = (df['close'] - df['close_ma_5']) * df['net_total']
    df['alpha_32'] = (df['close'] - df['close_ma_10']) * df['net_title']
    df['alpha_33'] = (df['close'] - df['close_ma_20']) * df['net_content']
    df['alpha_34'] = (df['avg_price'] - df['avg_price_ma_5']) * df['net_total']
    df['alpha_35'] = (df['avg_price'] - df['avg_price_ma_10']) * df['net_title']
    df['alpha_36'] = (df['avg_price'] - df['avg_price_ma_20']) * df['net_content']
    df['alpha_37'] = (df['close'] - df['close_ma_5']) / (df['close_std_5'] + epsilon) * df['net_total']
    df['alpha_38'] = (df['avg_price'] - df['avg_price_ma_5']) / (df['avg_price_std_5'] + epsilon) * df['net_title']
    df['alpha_39'] = (df['close'] - df['close_ma_10']) / (df['avg_price_std_30'] + epsilon) * df['net_content']
    df['alpha_40'] = (df['avg_price'] - df['avg_price_ma_20']) / (df['volume_std_30'] + epsilon) * df['net_total']
    df['alpha_41'] = (df['close_pct_1D'] - (df['volume_ewm_10'] - df['volume_ewm_20']) / (df['volume_mean_30'] + epsilon)) * df['net_total']
    df['alpha_42'] = (df['avg_price_pct_1D'] - df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon)) * df['net_title']
    df['alpha_43'] = (df['close_pct_2D'] - df['volume_ewm_20'] / (df['volume_mean_30'] + epsilon)) * df['net_content']
    df['alpha_44'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * (df['volume_ewm_10'] - df['volume_mean_30']) * df['net_total']
    df['alpha_45'] = (df['close_pct_1D'] * df['volume_ewm_10'] - df['close_pct_2D'] * df['volume_ewm_20']) * df['net_title']
    df['alpha_46'] = (df['close_pct_1D'] - df['close_std_5']) * df['volume_ewm_10'] * df['net_content']
    df['alpha_47'] = (df['avg_price_pct_1D'] - df['avg_price_std_5']) * df['volume_ewm_20'] * df['net_total']
    df['alpha_48'] = (df['close_pct_1D'] - df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon)) * df['net_total']
    df['alpha_49'] = (df['avg_price_pct_1D'] - df['volume_ewm_20'] / (df['volume_mean_30'] + epsilon)) * df['net_title']
    df['alpha_50'] = (df['close_pct_2D'] - df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon)) * df['net_content']
    df['alpha_51'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['net_total']
    df['alpha_52'] = (df['avg_price_pct_1D'] - df['close_pct_2D']) * df['net_title']
    df['alpha_53'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['volume_ewm_10'] * df['net_content']
    df['alpha_54'] = (df['avg_price_pct_1D'] - df['close_pct_2D']) * df['volume_ewm_20'] * df['net_total']
    df['alpha_55'] = (df['close_pct_1D'] * df['volume_ewm_10'] - df['close_pct_2D'] * df['volume_ewm_20']) * df['net_title']
    df['alpha_56'] = (df['close_std_5'] - df['avg_price_std_5']) * df['net_content']
    df['alpha_57'] = (df['close_std_5'] - df['avg_price_std_30']) * df['net_total']
    df['alpha_58'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['close_pct_1D'] * df['net_title']
    df['alpha_59'] = (df['volume_ewm_20'] - df['volume_mean_30']) * df['avg_price_pct_1D'] * df['net_content']
    df['alpha_60'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['net_total']
    df['alpha_61'] = df['z_close_5'] * df['net_total']
    df['alpha_62'] = df['z_close_10'] * df['net_title']
    df['alpha_63'] = df['z_close_20'] * df['net_content']
    df['alpha_64'] = df['z_volume_5'] * df['net_total']
    df['alpha_65'] = df['z_volume_10'] * df['net_title']
    df['alpha_66'] = df['z_volume_20'] * df['net_content']
    df['alpha_67'] = df['z_close_pct_1D_5'] * df['net_total']
    df['alpha_68'] = df['z_close_pct_1D_10'] * df['net_title']
    df['alpha_69'] = df['z_avg_price_pct_1D_5'] * df['net_content']
    df['alpha_70'] = df['z_avg_price_pct_1D_10'] * df['net_total']
    df['alpha_71'] = df['net_total'] * df['close_pct_1D']
    df['alpha_72'] = df['net_title'] * df['avg_price_pct_1D']
    df['alpha_73'] = df['net_content'] * df['close_pct_2D']
    df['alpha_74'] = (df['net_title'] + df['net_content']) * df['close_std_5']
    df['alpha_75'] = df['net_total'] * df['volume_ewm_10'] / (df['volume_mean_30'] + epsilon)
    df['alpha_76'] = df['net_title'] * (df['close_pct_1D'] - df['avg_price_pct_1D'])
    df['alpha_77'] = df['net_content'] * (df['avg_price_pct_1D'] - df['close_pct_1D'])
    df['alpha_78'] = df['net_total'] * (df['close_pct_1D'] / (df['close_std_5'] + epsilon))
    df['alpha_79'] = df['net_title'] * (df['avg_price_pct_1D'] / (df['avg_price_std_5'] + epsilon))
    df['alpha_80'] = df['net_content'] * (df['close_pct_2D'] / (df['avg_price_std_30'] + epsilon))
    df['alpha_81'] = (df['net_total'] != 0).astype(float) * df['close_pct_1D']
    df['alpha_82'] = (df['net_title'] != 0).astype(float) * df['avg_price_pct_1D']
    df['alpha_83'] = (df['net_content'] != 0).astype(float) * df['close_pct_2D']
    df['alpha_84'] = (df['net_total'] != 0).astype(float) * (df['close'] - df['close_ma_5'])
    df['alpha_85'] = (df['net_title'] != 0).astype(float) * (df['volume_ewm_10'] - df['volume_mean_30'])
    df['alpha_86'] = (df['net_content'] != 0).astype(float) * df['close_std_5']
    df['alpha_87'] = (df['net_total'] != 0).astype(float) * df['z_close_5']
    df['alpha_88'] = (df['net_title'] != 0).astype(float) * df['z_volume_10']
    df['alpha_89'] = (df['net_content'] != 0).astype(float) * (df['close_pct_1D'] / (df['close_std_5'] + epsilon))
    df['alpha_90'] = (df['net_total'] != 0).astype(float) * (df['avg_price_pct_1D'] / (df['avg_price_std_5'] + epsilon))
    df['alpha_91'] = np.sign(df['close_pct_1D']) * df['volume_ewm_10'] * df['net_total']
    df['alpha_92'] = np.sign(df['avg_price_pct_1D']) * df['volume_ewm_20'] * df['net_title']
    df['alpha_93'] = df['close_pct_1D'] ** 2 * df['net_content']
    df['alpha_94'] = df['avg_price_pct_1D'] ** 2 * df['net_total']
    df['alpha_95'] = df['close_std_5'] ** 2 * df['net_title']
    df['alpha_96'] = np.sqrt(df['volume_ewm_10'] + epsilon) * df['close_pct_1D'] * df['net_content']
    df['alpha_97'] = np.sqrt(df['volume_ewm_20'] + epsilon) * df['avg_price_pct_1D'] * df['net_total']
    df['alpha_98'] = (df['close_pct_1D'] > 0).astype(float) * df['volume_ewm_10'] * df['net_title']
    df['alpha_99'] = (df['close_pct_1D'] < 0).astype(float) * df['volume_ewm_10'] * df['net_content']
    df['alpha_100'] = (np.abs(df['close_pct_1D']) > df['close_std_5']).astype(float) * df['net_total'] * df['close_pct_1D']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for ABB completed.')
    return df


def apply_alphas_ACB(df):
    df = df.copy()
    print('Applying alphas for ACB...')
    df = df.ffill().fillna(0)

    def rolling_zscore(series, window=20):
        mean = series.rolling(window, min_periods=1).mean()
        std = series.rolling(window, min_periods=1).std()
        return (series - mean) / std.replace(0, np.nan)

    def rolling_rank(series, window=20):
        return series.rolling(window, min_periods=1).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    df['net_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['net_sent'] * df['close_pct_1D'] * df['close_std_5']
    df['alpha_2'] = df['net_sent'] * (df['volume'] / df['volume_mean_30'].replace(0, np.nan)).fillna(0)
    df['alpha_3'] = df['net_sent'] * rolling_rank(df['close'], 20)
    df['alpha_4'] = df['net_sent'] * (df['high'] - df['low'])
    df['alpha_5'] = df['net_sent'] * df['volume_ewm_10']
    df['alpha_6'] = df['net_sent'] * (df['close_pct_1D'] > 0).astype(int)
    df['alpha_7'] = df['net_sent'] / df['close_std_5'].replace(0, np.nan).fillna(0)
    df['alpha_8'] = df['net_sent'] + rolling_zscore(df['close_pct_1D'], 20)
    df['alpha_9'] = df['net_sent'] * df['volume'] * df['close_pct_1D']
    df['alpha_10'] = df['net_sent'] * (df['volume'] > df['volume_ewm_10']).astype(int)
    df['alpha_11'] = df['net_sent'].shift(1) * df['close_pct_1D']
    df['alpha_12'] = df['net_sent'] * (df['close'] - df['open'])
    df['alpha_13'] = df['net_sent'] * df['close_pct_1D'].rolling(5).corr(df['volume'].rolling(5).mean())
    df['alpha_14'] = df['net_sent'] * (df['volume'] / df['volume_mean_30'].replace(0, np.nan)).fillna(0)
    df['alpha_15'] = df['net_sent'] * -df['close_pct_1D']
    df['alpha_16'] = df['net_sent'] + rolling_rank(df['close_pct_1D'], 20)
    df['alpha_17'] = df['net_sent'] * df['avg_price_std_5']
    df['alpha_18'] = df['net_sent'] * df['close_pct_2D']
    df['alpha_19'] = df['net_sent'] * (df['volume_ewm_10'] - df['volume_ewm_20'])
    df['alpha_20'] = df['net_sent'] - rolling_zscore(df['volume'], 20)
    df['alpha_21'] = df['net_sent'] * df['close_std_5']
    df['alpha_22'] = df['net_sent'] + 0.5 * df['close_pct_1D'] + 0.5 * df['volume_std_30']
    df['alpha_23'] = df['net_sent'] * (df['close'] > df['open']).astype(int)
    df['alpha_24'] = df['net_sent'] * rolling_rank(df['volume'], 20)
    df['alpha_25'] = df['net_sent'] * (df['close'].rolling(5).mean() - df['close'].rolling(20).mean())
    df['alpha_26'] = df['net_sent'] * (df['volume_ewm_10'] - df['volume_ewm_10'].shift(1))
    df['alpha_27'] = df['net_sent'] + (df['high'] - df['low']) / df['close'].replace(0, np.nan).fillna(0)
    df['alpha_28'] = df['net_sent'] / df['avg_price_std_30'].replace(0, np.nan).fillna(0)
    df['alpha_29'] = df['net_sent'] + df['close_pct_2D'] * (df['net_sent'] != 0).astype(int)
    df['alpha_30'] = df['net_sent'] * (df['close'] - df['close'].rolling(5).mean())
    df['alpha_31'] = df['net_sent'] * ((df['volume'] - df['volume_mean_30']) ** 3).fillna(0)
    df['alpha_32'] = df['net_sent'] + rolling_rank(df['avg_price_pct_1D'], 20)
    df['alpha_33'] = df['net_sent'] * (rolling_zscore(df['volume'], 20) > 1).astype(int)
    df['alpha_34'] = df['net_sent'] * rolling_rank(df['close'], 20)
    df['alpha_35'] = df['net_sent'] + (df['close_pct_1D'] / df['close_std_5'].replace(0, np.nan)).fillna(0)
    df['alpha_36'] = df['net_sent'] + (df['volume'] - df['volume'].rolling(20).median())
    df['alpha_37'] = df['net_sent'] * np.sign(df['close_pct_1D'])
    df['alpha_38'] = df['net_sent'] * (df['volume'] / df['volume_ewm_20'].replace(0, np.nan)).fillna(0)
    df['alpha_39'] = df['net_sent'] + rolling_zscore(df['close'], 20)
    df['alpha_40'] = df['net_sent'] * df['avg_price_std_5']
    df['alpha_41'] = df['net_sent'] * -df['close_pct_1D']
    df['alpha_42'] = df['net_sent'] + (df['volume_ewm_10'] - df['volume_ewm_20'])
    df['alpha_43'] = df['net_sent'] * (df['close'] - df['open'])
    df['alpha_44'] = df['net_sent'] * rolling_rank(df['volume'], 20)
    df['alpha_45'] = df['net_sent'] * df['avg_price_std_30'] ** 2
    df['alpha_46'] = df['net_sent'] + rolling_zscore(df['volume_std_30'], 20)
    df['alpha_47'] = df['net_sent'] * df['close_pct_2D']
    df['alpha_48'] = df['net_sent'] + (df['close'] - df['open']).rolling(5).mean()
    df['alpha_49'] = df['net_sent'] * (df['volume'] - df['volume_mean_30'])
    df['alpha_50'] = df['net_sent'] * (df['avg_price_std_5'] / df['avg_price_std_30'].replace(0, np.nan)).fillna(0)
    df['alpha_51'] = df['net_sent'] + rolling_rank(df['high'] - df['low'], 20)
    df['alpha_52'] = df['net_sent'] * df['close'].rolling(10).corr(df['volume'].rolling(10).mean())
    df['alpha_53'] = df['net_sent'] + 0.5 * df['close_pct_2D']
    df['alpha_54'] = df['net_sent'] * np.sqrt(df['volume'])
    df['alpha_55'] = df['net_sent'] + (df['close'] - df['close'].ewm(span=5, adjust=False).mean())
    df['alpha_56'] = df['net_sent'] * ((df['close'] - df['close'].shift(1)) * (df['volume'] - df['volume'].shift(1)) > 0).astype(int)
    df['alpha_57'] = df['net_sent'] * df['avg_price_std_30']
    df['alpha_58'] = df['net_sent'] + rolling_zscore(df['volume'], 20)
    df['alpha_59'] = df['net_sent'] * (df['high'] / df['low'] - 1)
    df['alpha_60'] = df['net_sent'] + rolling_rank(df['avg_price_pct_1D'], 20)
    df['alpha_61'] = df['net_sent'] * (df['volume'] * df['close'])
    df['alpha_62'] = df['net_sent'] + df['close_pct_1D'].rolling(20).median()
    df['alpha_63'] = df['net_sent'] / df['volume'].rolling(20).mean().replace(0, np.nan).fillna(0)
    df['alpha_64'] = df['net_sent'] * (df['close'].rolling(5).mean() > df['close'].rolling(20).mean()).astype(int)
    df['alpha_65'] = df['net_sent'] * (df['close'] - df['close'].rolling(5).mean())
    df['alpha_66'] = df['net_sent'] + rolling_rank(df['close_std_5'], 20)
    df['alpha_67'] = df['net_sent'] * (df['volume_ewm_10'] / df['volume_ewm_20'].replace(0, np.nan)).fillna(0)
    df['alpha_68'] = df['net_sent'] + ((df['volume'] - df['volume_mean_30']) ** 3).fillna(0)
    df['alpha_69'] = df['net_sent'] * df['close_pct_1D'] * df['volume_std_30']
    df['alpha_70'] = df['net_sent'] + rolling_zscore(df['high'] - df['low'], 20)
    df['alpha_71'] = df['net_sent'] * np.sign(df['volume'] - df['volume_mean_30'])
    df['alpha_72'] = df['net_sent'] + df['close'].rolling(10).corr(df['volume'].rolling(10).mean()).fillna(0)
    df['alpha_73'] = df['net_sent'] * (df['avg_price_std_5'] / df['avg_price_std_30'].replace(0, np.nan)).fillna(0)
    df['alpha_74'] = df['net_sent'] + rolling_rank(df['close_pct_2D'], 20)
    df['alpha_75'] = df['net_sent'] * (df['volume_ewm_10'] - df['volume_ewm_10'].shift(1))
    df['alpha_76'] = df['net_sent'] + (df['close'] - df['close'].ewm(span=10, adjust=False).mean())
    df['alpha_77'] = df['net_sent'] * df['volume_ewm_20']
    df['alpha_78'] = df['net_sent'] + rolling_zscore(df['close'] - df['open'], 20)
    df['alpha_79'] = df['net_sent'] * (df['volume_std_30'] / df['volume_mean_30'].replace(0, np.nan)).fillna(0)
    df['alpha_80'] = df['net_sent'] + rolling_rank(df['avg_price_std_5'], 20)
    df['alpha_81'] = df['net_sent'] * df['close_pct_1D'] * df['close_pct_2D']
    df['alpha_82'] = df['net_sent'] + df['close'].rolling(20).median()
    df['alpha_83'] = df['net_sent'] * abs(df['volume_ewm_20'] - df['volume_ewm_20'].shift(1))
    df['alpha_84'] = df['net_sent'] + rolling_rank(df['volume_std_30'], 20)
    df['alpha_85'] = df['net_sent'] * (df['high'] - df['low']).rolling(5).mean()
    df['alpha_86'] = df['net_sent'] + rolling_zscore(df['avg_price_pct_1D'], 20)
    df['alpha_87'] = df['net_sent'] * (df['volume'] / df['volume_ewm_10'].replace(0, np.nan)).fillna(0)
    df['alpha_88'] = df['net_sent'] - rolling_rank(df['close_std_5'], 20)
    df['alpha_89'] = df['net_sent'] * (df['volume_ewm_10'] - df['volume_mean_30'])
    df['alpha_90'] = df['net_sent'] + rolling_zscore((df['high'] + df['low']) / 2, 20)
    df['alpha_91'] = df['net_sent'] * df['close_pct_1D'] ** 2
    df['alpha_92'] = df['net_sent'] + rolling_rank(df['volume_ewm_20'], 20)
    df['alpha_93'] = df['net_sent'] * np.sign(df['close'] - df['open'])
    df['alpha_94'] = df['net_sent'] + rolling_zscore(df['volume_std_30'], 20)
    df['alpha_95'] = df['net_sent'] * df['volume_std_30'] * df['close_std_5']
    df['alpha_96'] = df['net_sent'] + rolling_rank(df['avg_price_std_30'], 20)
    df['alpha_97'] = df['net_sent'] * (df['volume'] / df['volume'].rolling(5).mean().replace(0, np.nan)).fillna(0)
    df['alpha_98'] = df['net_sent'] + rolling_zscore(df['close'], 20)
    df['alpha_99'] = df['net_sent'] * (df['volume_ewm_20'] - df['volume_ewm_10'])
    df['alpha_100'] = df['net_sent']
    for col in [c for c in df.columns if c.startswith('alpha_')]:
        df[col] = df[col].replace([np.inf, -np.inf], 0).fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for ACB completed.')
    return df


def apply_alphas_BAB(df):
    df = df.copy()
    print('Applying alphas for BAB...')

    def zscore(series):
        mean = series.mean()
        std = series.std()
        return (series - mean) / std

    def rank(series):
        return series.rank(pct=True)
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['any_neg_sent'] = ((df['title_sent_neg_disc'] < 0) | (df['content_sent_neg_disc'] < 0)).astype(float)
    df['any_pos_sent'] = ((df['title_sent_pos_disc'] > 0) | (df['content_sent_pos_disc'] > 0)).astype(float)
    df['all_neg_sent'] = ((df['title_sent_neg_disc'] < 0) & (df['content_sent_neg_disc'] < 0)).astype(float)
    df['all_pos_sent'] = ((df['title_sent_pos_disc'] > 0) & (df['content_sent_pos_disc'] > 0)).astype(float)
    df['sent_polarity'] = df['net_title_sent'] + df['net_content_sent']
    df['alpha_1'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + 1e-08)
    df['alpha_2'] = -df['avg_price_std_5'] * df['avg_price_pct_1D'] * (df['title_sent_neg_disc'] + 1e-08)
    df['alpha_3'] = df['close_pct_2D'] * (df['volume'] / df['volume_mean_30']) * df['net_content_sent']
    df['alpha_4'] = (df['high'] - df['low']) * df['content_sent_neg_disc'] * -1
    df['alpha_5'] = (df['volume'] - df['volume_ewm_20']) * df['title_sent_pos_disc']
    df['alpha_6'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['any_neg_sent']
    df['alpha_7'] = zscore(df['close']) * (df['sent_polarity'] + 0.1)
    df['alpha_8'] = rank(df['volume'] / df['avg_price_std_30']) * df['net_title_sent']
    df['alpha_9'] = (df['close'] - df['open']) * df['net_content_sent']
    df['alpha_10'] = 1 / (df['close_std_5'] + 0.001) * df['all_pos_sent']
    df['alpha_11'] = df['close_pct_1D'] * (df['title_sent_neg_disc'] == -1).astype(float)
    df['alpha_12'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['content_sent_pos_disc']
    df['alpha_13'] = -df['close_pct_1D'] * (df['sent_polarity'] == 0).astype(float)
    df['alpha_14'] = (df['high'] - df['open']) * df['title_sent_pos_disc']
    df['alpha_15'] = (df['low'] - df['close']) * df['content_sent_neg_disc'].abs()
    df['alpha_16'] = df['avg_price_std_5'] * (df['volume'] / df['volume_mean_30']) * df['net_title_sent']
    df['alpha_17'] = (df['close'] < df['open']).astype(float) * df['content_sent_pos_disc']
    df['alpha_18'] = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 0.1) * df['title_sent_neg_disc']
    df['alpha_19'] = df['avg_price_pct_1D'] * df['all_neg_sent']
    df['alpha_20'] = zscore(df['close_pct_1D'].fillna(0)) * (df['net_content_sent'] + 0.1)
    df['alpha_21'] = df['open'] / (df['close'] + 0.001) * df['volume_mean_30'] * df['any_pos_sent']
    df['alpha_22'] = -df['close_pct_2D'] * df['title_sent_pos_disc']
    df['alpha_23'] = rank(df['volume']) * df['content_sent_neg_disc']
    df['alpha_24'] = df['close_std_5'] * (df['volume'] / df['volume_ewm_10']) * df['net_title_sent']
    df['alpha_25'] = (df['high'] - df['low']) * df['any_neg_sent']
    df['alpha_26'] = 1 / (df['avg_price_std_30'] + 0.001) * (1 - df['volume'] / (df['volume_mean_30'] + 0.1)) * df['all_pos_sent']
    df['alpha_27'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['sent_polarity']
    df['alpha_28'] = df['open'].diff() * df['title_sent_pos_disc']
    df['alpha_29'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * (df['net_content_sent'] + 0.1)
    df['alpha_30'] = (df['close'] < df['open']).astype(float) * df['any_neg_sent']
    df['alpha_31'] = df['volume_std_30'] * df['close_pct_1D'] * df['title_sent_neg_disc']
    df['alpha_32'] = rank(df['close']) * df['content_sent_pos_disc']
    df['alpha_33'] = df['avg_price_pct_1D'] * (1 / (df['avg_price_std_30'] + 0.001)) * df['net_title_sent']
    df['alpha_34'] = df['high'].diff() * df['content_sent_neg_disc']
    df['alpha_35'] = (df['volume'] < df['volume_mean_30']).astype(float) * df['title_sent_pos_disc']
    df['alpha_36'] = df['close_std_5'] * df['close_pct_1D'] * (df['any_pos_sent'] + df['any_neg_sent'])
    df['alpha_37'] = df['volume'] / (df['volume_mean_30'] + 0.1) * df['net_content_sent']
    df['alpha_38'] = df['close_pct_2D'] * (1 - df['volume_std_30'] / (df['volume_mean_30'] + 0.1)) * df['net_title_sent']
    df['alpha_39'] = (df['low'] - df['open']) * df['all_neg_sent']
    df['alpha_40'] = (df['volume'] > df['volume_mean_30']).astype(float) * df['title_sent_neg_disc']
    df['alpha_41'] = df['close_std_5'] * df['open'].diff() * (df['net_content_sent'] + 0.1)
    df['alpha_42'] = rank(df['close_pct_1D'].fillna(0)) * rank(df['volume']) * df['any_pos_sent']
    df['alpha_43'] = (df['high'] - df['close']) * df['content_sent_pos_disc']
    df['alpha_44'] = -df['close_pct_2D'] * df['all_neg_sent']
    df['alpha_45'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['title_sent_pos_disc']
    df['alpha_46'] = df['avg_price_std_5'] * (df['close'] < df['open']).astype(float) * df['net_title_sent']
    df['alpha_47'] = df['close_pct_1D'] / (df['avg_price_std_30'] + 0.001) * df['content_sent_neg_disc']
    df['alpha_48'] = (1 - rank(df['volume'])) * df['any_neg_sent']
    df['alpha_49'] = df['high'].diff() * df['title_sent_neg_disc']
    df['alpha_50'] = df['close'] / (df['open'] + 0.001) * df['volume_std_30'] * df['net_content_sent']
    df['alpha_51'] = df['avg_price_std_5'] * (1 - zscore(df['volume'])) * df['any_pos_sent']
    df['alpha_52'] = (df['close'] - df['open']) * (df['volume'] / df['volume_mean_30']) * df['title_sent_pos_disc']
    df['alpha_53'] = -df['avg_price_pct_1D'] * df['all_pos_sent']
    df['alpha_54'] = (df['volume_ewm_20'] - df['volume_mean_30']) * df['content_sent_neg_disc']
    df['alpha_55'] = df['low'].diff() * df['title_sent_pos_disc']
    df['alpha_56'] = df['close_std_5'] * df['close_pct_2D'] * df['any_neg_sent']
    df['alpha_57'] = df['volume_mean_30'] * (df['high'] - df['low']) / (df['close'] + 0.001) * df['net_title_sent']
    df['alpha_58'] = zscore(df['volume']) * df['any_pos_sent']
    df['alpha_59'] = df['volume_std_30'] * (df['close'] - df['open']) * df['all_neg_sent']
    df['alpha_60'] = rank(df['close']) * rank(df['volume_mean_30']) * df['net_content_sent']
    df['alpha_61'] = (df['open'] - df['low']) * df['title_sent_neg_disc']
    df['alpha_62'] = df['avg_price_pct_1D'] * (df['volume_ewm_10'] / (df['volume_mean_30'] + 0.1)) * df['net_title_sent']
    df['alpha_63'] = df['close'].diff() * df['content_sent_pos_disc']
    df['alpha_64'] = df['avg_price_std_30'] * (df['close'] < df['low'] + (df['high'] - df['low']) / 2).astype(float) * df['any_neg_sent']
    df['alpha_65'] = (df['volume'] / (df['volume_mean_30'] + 0.1)) ** 2 * df['net_content_sent']
    df['alpha_66'] = df['close_std_5'] * (1 - rank(df['volume'])) * df['all_pos_sent']
    df['alpha_67'] = (df['open'] - df['close']) * df['content_sent_neg_disc']
    df['alpha_68'] = df['close_pct_1D'] * (df['volume'] > df['volume_mean_30']).astype(float) * df['title_sent_pos_disc']
    df['alpha_69'] = (df['high'] - df['low']) / (df['close'] + 0.001) * df['volume_std_30'] * df['any_neg_sent']
    df['alpha_70'] = rank(df['avg_price_pct_1D'].fillna(0)) * rank(df['volume_ewm_20']) * df['net_title_sent']
    df['alpha_71'] = (df['open'] < df['open'].shift(1)).astype(float) * df['title_sent_neg_disc']
    df['alpha_72'] = df['close_pct_2D'] * (df['volume_std_30'] / (df['volume_mean_30'] + 0.1)) * df['any_pos_sent']
    df['alpha_73'] = df['low'].diff() * df['content_sent_pos_disc']
    df['alpha_74'] = df['volume_ewm_20'] / (df['volume_mean_30'] + 0.1) * df['net_content_sent']
    df['alpha_75'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 0.001) * df['any_neg_sent'] * df['net_title_sent']
    df['alpha_76'] = df['avg_price_std_5'] * zscore(df['volume']) * df['title_sent_pos_disc']
    df['alpha_77'] = -df['avg_price_pct_1D'] * df['content_sent_neg_disc']
    df['alpha_78'] = df['high'].diff() * df['content_sent_pos_disc']
    df['alpha_79'] = (df['volume'] < df['volume_ewm_10']).astype(float) * df['title_sent_neg_disc']
    df['alpha_80'] = df['close_std_5'] * np.sign(df['close_pct_1D'].fillna(0)) * df['any_pos_sent']
    df['alpha_81'] = (df['high'] - df['open']) * df['content_sent_neg_disc']
    df['alpha_82'] = (df['volume_mean_30'] - df['volume']) * df['any_pos_sent']
    df['alpha_83'] = rank(df['close_std_5']) * rank(df['volume_ewm_10']) * df['net_title_sent']
    df['alpha_84'] = (df['close'] > df['open']).astype(float) * df['title_sent_pos_disc']
    df['alpha_85'] = (df['high'] - df['low']) * df['volume_std_30'] * df['any_neg_sent']
    df['alpha_86'] = df['close_pct_2D'] * (1 - rank(df['volume'])) * df['all_neg_sent']
    df['alpha_87'] = df['open'].diff() * df['content_sent_pos_disc']
    df['alpha_88'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['all_pos_sent']
    df['alpha_89'] = (df['close'] - df['open']) / (df['avg_price_std_5'] + 0.001) * df['net_content_sent']
    df['alpha_90'] = df['close_pct_1D'] * (df['volume'] < df['volume_mean_30']).astype(float) * df['title_sent_neg_disc']
    df['alpha_91'] = (df['high'] - df['close']) * (df['volume_std_30'] / (df['volume_mean_30'] + 0.1)) * df['any_pos_sent']
    df['alpha_92'] = df['avg_price_std_5'] * (df['close'] > df['close'].shift(1)).astype(float) * df['all_neg_sent']
    df['alpha_93'] = df['low'].diff() * df['title_sent_pos_disc']
    df['alpha_94'] = df['volume_mean_30'] * (df['open'] - df['low']) / (df['close'] + 0.001) * df['net_content_sent']
    df['alpha_95'] = rank(df['close_pct_2D'].fillna(0)) * rank(df['volume_std_30']) * df['any_neg_sent']
    df['alpha_96'] = (df['high'] - df['low']) * zscore(df['volume']) * df['all_pos_sent']
    df['alpha_97'] = df['close_pct_1D'] * (df['volume_ewm_10'] / (df['volume_mean_30'] + 0.1)) * df['net_title_sent']
    df['alpha_98'] = (df['open'] - df['close'].shift(1)) * df['content_sent_neg_disc']
    df['alpha_99'] = df['avg_price_std_30'] * (df['volume'] / (df['volume_mean_30'] + 0.1)) * df['all_neg_sent']
    df['alpha_100'] = (0.5 * df['close_pct_1D'] + 0.5 * -df['close_pct_2D']) * df['volume_ewm_20'] * df['sent_polarity']
    df.drop(columns=['net_title_sent', 'net_content_sent', 'any_neg_sent', 'any_pos_sent', 'all_neg_sent', 'all_pos_sent', 'sent_polarity'], inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BAB completed.')
    return df


def apply_alphas_BID(df):
    df = df.copy()
    print('Applying alphas for BID...')
    df['price_range'] = df['high'] - df['low']
    df['mid_price'] = (df['high'] + df['low']) / 2
    df['daily_direction'] = df['close'] - df['open']
    df['volume_anomaly'] = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-10)
    df['close_ma5'] = df['close'].rolling(5).mean().fillna(0)
    df['close_ma10'] = df['close'].rolling(10).mean().fillna(0)
    df['volume_ma10'] = df['volume'].rolling(10).mean().fillna(0)
    df['close_ratio_ma5'] = (df['close'] / df['close_ma5'].replace(0, np.nan)).fillna(1) - 1
    df['volume_ratio_ma10'] = (df['volume'] / df['volume_ma10'].replace(0, np.nan)).fillna(1) - 1
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['combined_sent'] = df['net_title_sent'] + df['net_content_sent']

    def safe(series):
        return series.fillna(0)
    df['alpha_1'] = safe(df['close_pct_1D'] * df['combined_sent'])
    df['alpha_2'] = safe(df['close_pct_2D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']))
    df['alpha_3'] = safe(df['avg_price_pct_1D'] * (df['title_sent_neg_disc'] + df['content_sent_neg_disc']))
    df['alpha_4'] = safe(df['volume'] * df['close_pct_1D'] * df['net_content_sent'])
    df['alpha_5'] = safe(df['volume_ewm_10'] * df['close_pct_2D'] * df['net_title_sent'])
    df['alpha_6'] = safe(df['volume_mean_30'] * df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_7'] = safe(df['close_std_5'] * df['close_pct_1D'] * df['net_title_sent'])
    df['alpha_8'] = safe(df['avg_price_std_5'] * df['close_pct_1D'] * df['net_content_sent'])
    df['alpha_9'] = safe(df['price_range'] * df['close_pct_1D'] * df['combined_sent'])
    df['alpha_10'] = safe((df['high'] - df['low']) / df['close'].replace(0, np.nan) * df['volume_anomaly'] * df['combined_sent']).fillna(0)
    df['alpha_11'] = safe(df['close_pct_1D'] * df['volume_ewm_20'] * df['net_content_sent'])
    df['alpha_12'] = safe(df['close_pct_2D'] * df['volume_std_30'] * df['net_title_sent'])
    df['alpha_13'] = safe((df['close'] - df['open']) * df['net_title_sent'])
    df['alpha_14'] = safe((df['close'] - df['open']) * df['volume'] * df['net_content_sent'])
    df['alpha_15'] = safe(df['close_ratio_ma5'] * df['net_content_sent'])
    df['alpha_16'] = safe(df['volume_ratio_ma10'] * df['net_title_sent'])
    df['alpha_17'] = safe(df['close_std_5'] * df['close_ratio_ma5'] * df['combined_sent'])
    df['alpha_18'] = safe(df['avg_price_std_30'] * df['volume_anomaly'] * df['net_content_sent'])
    df['alpha_19'] = safe(df['close_pct_1D'] * df['close_std_5'] * df['title_sent_pos_disc'])
    df['alpha_20'] = safe(df['close_pct_2D'] * df['avg_price_std_5'] * df['content_sent_neg_disc'])
    df['alpha_21'] = safe(df['volume'] / df['volume_mean_30'].replace(0, np.nan) * df['close_pct_1D'] * df['combined_sent']).fillna(0)
    df['alpha_22'] = safe(df['volume_ewm_10'] / df['volume_ewm_20'].replace(0, np.nan) * df['avg_price_pct_1D'] * df['net_title_sent']).fillna(0)
    df['alpha_23'] = safe((df['close'] - df['mid_price']) * df['net_content_sent'])
    df['alpha_24'] = safe((df['high'] - df['close']) * df['net_title_sent'])
    df['alpha_25'] = safe((df['close'] - df['low']) * df['volume_anomaly'] * df['combined_sent'])
    df['alpha_26'] = safe(df['daily_direction'] * df['volume_std_30'] * df['net_content_sent'])
    df['alpha_27'] = safe(df['close_pct_1D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc']) + df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc']))
    df['alpha_28'] = safe((df['close'] - df['close_ma5']) / df['close_ma5'].replace(0, np.nan) * df['net_title_sent']).fillna(0)
    df['alpha_29'] = safe((df['close'] - df['close_ma10']) / df['close_ma10'].replace(0, np.nan) * df['net_content_sent']).fillna(0)
    df['alpha_30'] = safe((df['volume'] - df['volume_ma10']) / df['volume_ma10'].replace(0, np.nan) * df['close_pct_1D'] * df['combined_sent']).fillna(0)
    df['alpha_31'] = safe(df['price_range'] / df['close'].replace(0, np.nan) * df['volume_ewm_10'] * df['net_title_sent']).fillna(0)
    df['alpha_32'] = safe(df['close_std_5'] * df['volume_anomaly'] * df['net_content_sent'])
    df['alpha_33'] = safe(df['avg_price_std_5'] * df['daily_direction'] * df['combined_sent'])
    df['alpha_34'] = safe(df['close_pct_1D'] * df['close_std_5'] * df['title_sent_neg_disc'])
    df['alpha_35'] = safe(df['close_pct_2D'] * df['avg_price_std_30'] * df['content_sent_pos_disc'])
    df['alpha_36'] = safe(df['volume_mean_30'] * df['avg_price_pct_1D'] * df['title_sent_pos_disc'])
    df['alpha_37'] = safe(df['volume_ewm_20'] * df['close_pct_1D'] * df['content_sent_neg_disc'])
    df['alpha_38'] = safe((df['high'] - df['low']) * df['volume'] * df['net_content_sent'])
    df['alpha_39'] = safe(df['close_pct_1D'] * df['combined_sent'] + df['close_pct_2D'] * (1 - abs(df['combined_sent'])))
    df['alpha_40'] = safe(df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']) - df['close_pct_2D'] * (df['title_sent_neg_disc'] + df['content_sent_neg_disc']))
    df['alpha_41'] = safe(df['volume_anomaly'] * df['close_pct_1D'] * df['net_title_sent'])
    df['alpha_42'] = safe((df['close'] - df['mid_price']) / df['price_range'].replace(0, np.nan) * df['net_content_sent']).fillna(0)
    df['alpha_43'] = safe((df['close'] - df['open']) / df['open'].replace(0, np.nan) * df['volume_ewm_10'] * df['combined_sent']).fillna(0)
    df['alpha_44'] = safe(df['close_ratio_ma5'] * df['volume_ratio_ma10'] * df['net_title_sent'])
    df['alpha_45'] = safe(df['close_std_5'] * df['avg_price_std_5'] * df['net_content_sent'])
    df['alpha_46'] = safe(df['price_range'] * df['close_std_5'] * df['title_sent_pos_disc'])
    df['alpha_47'] = safe((df['volume_ewm_10'] - df['volume_ewm_20']) * df['close_pct_1D'] * df['combined_sent'])
    df['alpha_48'] = safe((df['volume_ewm_20'] - df['volume_mean_30']) * df['avg_price_pct_1D'] * df['net_title_sent'])
    df['alpha_49'] = safe(df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_50'] = safe(df['close_pct_2D'] * (df['title_sent_neg_disc'] + df['content_sent_pos_disc']))
    df['alpha_51'] = safe((df['close'] - df['close_ma5']) * df['volume'] * df['net_content_sent'])
    df['alpha_52'] = safe((df['close'] - df['close_ma10']) * df['volume_ewm_10'] * df['net_title_sent'])
    df['alpha_53'] = safe((df['high'] - df['low']) / df['close'].replace(0, np.nan) * df['close_pct_1D'] * df['combined_sent']).fillna(0)
    df['alpha_54'] = safe(df['volume_anomaly'] * (df['high'] - df['low']) * df['net_content_sent'])
    df['alpha_55'] = safe(df['close_std_5'] * df['close_pct_2D'] * df['title_sent_pos_disc'])
    df['alpha_56'] = safe(df['avg_price_std_5'] * df['close_pct_1D'] * df['content_sent_neg_disc'])
    df['alpha_57'] = safe(df['volume_mean_30'] * (df['close'] - df['open']) * df['combined_sent'])
    df['alpha_58'] = safe(df['volume_ewm_10'] * (df['high'] - df['low']) * df['net_title_sent'])
    df['alpha_59'] = safe(df['close_pct_1D'] * df['close_std_5'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']))
    df['alpha_60'] = safe(df['close_pct_2D'] * df['avg_price_std_30'] * (df['title_sent_neg_disc'] + df['content_sent_neg_disc']))
    df['alpha_61'] = safe(df['close_ratio_ma5'] * df['volume_anomaly'] * df['net_content_sent'])
    df['alpha_62'] = safe((df['volume'] - df['volume_ma10']) * df['close_pct_1D'] * df['net_title_sent'])
    df['alpha_63'] = safe((df['close'] - df['mid_price']) * df['volume_std_30'] * df['combined_sent'])
    df['alpha_64'] = safe(df['price_range'] * df['close_ratio_ma5'] * df['title_sent_pos_disc'])
    df['alpha_65'] = safe(df['close_pct_1D'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc']))
    df['alpha_66'] = safe(df['close_pct_2D'] * (df['title_sent_neg_disc'] - df['content_sent_pos_disc']))
    df['alpha_67'] = safe(df['volume_ewm_10'] * df['close_std_5'] * df['net_content_sent'])
    df['alpha_68'] = safe(df['volume_ewm_20'] * df['avg_price_std_5'] * df['net_title_sent'])
    df['alpha_69'] = safe((df['high'] - df['close']) / df['price_range'].replace(0, np.nan) * df['volume'] * df['combined_sent']).fillna(0)
    df['alpha_70'] = safe((df['close'] - df['low']) / df['price_range'].replace(0, np.nan) * df['volume_anomaly'] * df['net_content_sent']).fillna(0)
    df['alpha_71'] = safe(df['close_pct_1D'] * df['close_pct_2D'] * df['combined_sent'])
    df['alpha_72'] = safe((df['close_ma5'] - df['close_ma10']) / df['close_ma10'].replace(0, np.nan) * df['net_title_sent']).fillna(0)
    df['alpha_73'] = safe(df['volume_ma10'] - df['volume_mean_30'] * df['close_pct_1D'] * df['net_content_sent'])
    df['alpha_74'] = safe(df['close_std_5'] * df['volume_std_30'] * df['title_sent_pos_disc'])
    df['alpha_75'] = safe(df['avg_price_std_5'] * df['volume_ewm_10'] * df['content_sent_neg_disc'])
    df['alpha_76'] = safe(df['daily_direction'] * df['close'] * df['combined_sent'])
    df['alpha_77'] = safe((df['close'] - df['close_ma5']) * df['volume_anomaly'] * df['net_title_sent'])
    df['alpha_78'] = safe((df['close'] - df['close_ma10']) * df['volume_ewm_20'] * df['net_content_sent'])
    df['alpha_79'] = safe(df['price_range'] * df['volume_ratio_ma10'] * df['combined_sent'])
    df['alpha_80'] = safe(df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_81'] = safe(df['close'] / df['mid_price'].replace(0, np.nan) * df['volume'] * df['net_content_sent']).fillna(0)
    df['alpha_82'] = safe((df['high'] - df['low']) / df['open'].replace(0, np.nan) * df['volume_ewm_10'] * df['net_title_sent']).fillna(0)
    df['alpha_83'] = safe(df['close_pct_1D'].rolling(3).sum() * df['combined_sent']).fillna(0)
    df['alpha_84'] = safe(df['close_pct_2D'].rolling(3).mean() * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])).fillna(0)
    df['alpha_85'] = safe(df['avg_price_pct_1D'].rolling(2).mean() * df['volume_anomaly'] * df['net_content_sent']).fillna(0)
    df['alpha_86'] = safe((df['volume'] - df['volume_ma10']) / df['volume_ma10'].replace(0, np.nan) * df['close_std_5'] * df['net_title_sent']).fillna(0)
    df['alpha_87'] = safe(df['close_std_5'] * df['volume_std_30'] * df['close_pct_1D'] * df['combined_sent'])
    df['alpha_88'] = safe((df['close'] - df['open']) * df['volume_ewm_20'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']))
    df['alpha_89'] = safe(df['close_ratio_ma5'] * df['close_std_5'] * df['net_content_sent'])
    df['alpha_90'] = safe(df['volume_ratio_ma10'] * df['avg_price_std_5'] * df['net_title_sent'])
    df['alpha_91'] = safe(df['close_pct_1D'] * df['volume_ewm_10'] / (df['volume_mean_30'] + 1e-10) * df['combined_sent'])
    df['alpha_92'] = safe((df['close'] - df['close_ma5']) / (df['close_std_5'] + 1e-10) * df['net_content_sent'])
    df['alpha_93'] = safe((df['volume'] - df['volume_ewm_20']) / (df['volume_std_30'] + 1e-10) * df['close_pct_1D'] * df['net_title_sent'])
    df['alpha_94'] = safe(df['price_range'] * df['close_pct_2D'] / df['close'].replace(0, np.nan) * df['combined_sent']).fillna(0)
    df['alpha_95'] = safe(df['daily_direction'] * df['volume_anomaly'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_96'] = safe((df['close'] - df['mid_price']) / df['close_std_5'].replace(0, np.nan) * df['volume_ewm_10'] * df['net_content_sent']).fillna(0)
    df['alpha_97'] = safe(df['close_ma5'] / df['close_ma10'].replace(0, np.nan) * df['volume'] * df['net_title_sent']).fillna(0)
    df['alpha_98'] = safe((df['high'] - df['low']) * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_99'] = safe(df['close_pct_1D'] * (df['title_sent_pos_disc'] * 2 + df['content_sent_neg_disc'] * -1) + df['close_pct_2D'] * (df['title_sent_neg_disc'] * -1 + df['content_sent_pos_disc'] * 2))
    df['alpha_100'] = safe((df['volume_ewm_10'] - df['volume_ewm_20']) / (df['volume_mean_30'] + 1e-10) * df['close_pct_1D'] * df['combined_sent'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BID completed.')
    return df


def apply_alphas_BVB(df):
    df = df.copy()
    print('Applying alphas for BVB...')
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent'] = df['net_title_sent'] + df['net_content_sent']
    df['sent_abs'] = df['net_sent'].abs()

    def rolling_zscore(series, window=20, min_periods=5):
        mean = series.rolling(window, min_periods=min_periods).mean()
        std = series.rolling(window, min_periods=min_periods).std(ddof=0)
        return (series - mean) / std.replace(0, np.nan)

    def rolling_rank(series, window=20, min_periods=5):
        return series.rolling(window, min_periods=min_periods).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])

    def safe_fill(series, method='ffill'):
        return series.fillna(method=method).fillna(0)
    df['alpha_1'] = safe_fill(rolling_zscore(df['close_pct_1D'])) * safe_fill(rolling_zscore(df['close_std_5'])) * df['net_title_sent']
    df['alpha_2'] = safe_fill(rolling_zscore(df['volume'] / df['volume_mean_30'])) * df['net_content_sent']
    df['alpha_3'] = safe_fill(rolling_zscore(df['avg_price_pct_1D'])) + 0.5 * df['net_sent']
    df['alpha_4'] = -safe_fill(rolling_zscore(df['close_std_5'])) * (df['net_sent'] < 0).astype(int)
    df['alpha_5'] = safe_fill(rolling_zscore(df['volume_ewm_10'] - df['volume_mean_30'])) * df['sent_abs']
    df['alpha_6'] = safe_fill(rolling_zscore(df['close_pct_2D'])) * df['net_sent']
    df['alpha_7'] = safe_fill(rolling_zscore(df['avg_price_std_5'])) * (df['net_sent'] > 0).astype(int)
    df['alpha_8'] = safe_fill(rolling_zscore(df['volume'] / df['volume_ewm_20'])) * df['net_title_sent']
    df['alpha_9'] = safe_fill(rolling_zscore(df['avg_price_pct_1D'] - df['close_pct_1D'])) * df['net_content_sent']
    df['alpha_10'] = safe_fill(rolling_zscore(df['close_std_5'] / df['avg_price_std_5'].replace(0, np.nan))) * df['sent_abs']
    df['alpha_11'] = safe_fill(rolling_zscore(df['close_pct_1D'] / df['close_std_5'].replace(0, np.nan))) * df['net_sent']
    df['alpha_12'] = safe_fill(rolling_zscore((df['volume'] - df['volume_mean_30']) / df['volume_std_30'].replace(0, np.nan))) * (df['net_sent'] > 0).astype(int)
    df['alpha_13'] = -safe_fill(rolling_zscore(df['avg_price_std_30'])) * (df['net_sent'] < 0).astype(int)
    df['alpha_14'] = safe_fill(rolling_rank(df['close_pct_1D'])) * df['net_sent']
    df['alpha_15'] = safe_fill(rolling_rank(df['volume'] / df['volume_mean_30'])) * df['sent_abs']
    df['alpha_16'] = safe_fill(rolling_zscore((df['high'] - df['low']) / df['close'])) * df['net_title_sent']
    df['alpha_17'] = safe_fill(rolling_zscore((df['close'] - df['low']) / (df['high'] - df['low'] + 1e-08))) * df['net_content_sent']
    df['alpha_18'] = safe_fill(rolling_zscore(df['volume_ewm_10'] - df['volume_mean_30'])) * df['net_sent']
    df['alpha_19'] = safe_fill(rolling_zscore(df['close_pct_1D'] * df['close_pct_2D'])) * df['net_sent']
    df['alpha_20'] = -safe_fill(rolling_zscore(df['close_std_5'])) * (df['net_sent'] == 0).astype(int)
    df['alpha_21'] = safe_fill(rolling_zscore(df['volume']) ** 2) * np.sign(df['net_sent'].replace(0, np.nan)).fillna(0)
    df['alpha_22'] = safe_fill(rolling_zscore(df['avg_price_pct_1D'])) * safe_fill(rolling_rank(df['volume_ewm_20']))
    df['alpha_23'] = safe_fill(rolling_zscore(df['close_pct_2D'] * (df['volume_std_30'] / df['volume_mean_30']))) * df['net_title_sent']
    df['alpha_24'] = safe_fill(rolling_zscore(df['volume_std_30'])) * df['sent_abs'] * (df['volume'] > df['volume'].shift(1)).astype(int)
    df['alpha_25'] = safe_fill(rolling_zscore((df['close'] - df['open']) / df['open'])) * df['net_sent']
    df['alpha_26'] = safe_fill(rolling_zscore(df['volume_ewm_10'] - df['volume_ewm_20'])) * df['net_content_sent']
    df['alpha_27'] = -safe_fill(rolling_zscore(df['close_pct_1D'])) * safe_fill(rolling_rank(df['avg_price_std_5']))
    df['alpha_28'] = safe_fill(rolling_zscore(df['close_pct_1D'] / df['avg_price_pct_1D'].replace(0, np.nan))) * df['net_sent']
    df['alpha_29'] = safe_fill(rolling_zscore(df['volume'] / df['volume_ewm_10'])) * (df['net_sent'] != 0).astype(int)
    df['alpha_30'] = safe_fill(rolling_zscore(df['close_std_5'] / df['close_pct_1D'].replace(0, np.nan))) + 0.3 * df['net_sent']
    df['alpha_31'] = safe_fill(rolling_zscore(df['avg_price_pct_1D'])) * df['sent_abs'] * (df['close'] > df['open']).astype(int)
    df['alpha_32'] = safe_fill(rolling_zscore(df['avg_price_std_30'])) * df['net_title_sent']
    df['alpha_33'] = safe_fill(rolling_zscore(df['volume'])) * safe_fill(rolling_rank(df['close_pct_1D'])) * df['net_sent']
    df['alpha_34'] = safe_fill(rolling_zscore((df['low'] - df['close']) / df['close'])) * df['net_content_sent']
    df['alpha_35'] = -safe_fill(rolling_zscore(df['close'])) * df['sent_abs']
    df['alpha_36'] = safe_fill(rolling_zscore(df['close_pct_2D'] - df['avg_price_pct_1D'])) * df['net_title_sent']
    df['alpha_37'] = safe_fill(rolling_zscore(df['volume_std_30'] / df['volume_mean_30'])) * df['net_sent']
    df['alpha_38'] = safe_fill(rolling_zscore(df['close_pct_1D'])) * (1 + df['sent_abs'])
    df['alpha_39'] = safe_fill(rolling_zscore((df['high'] - df['open']) * df['volume'])) * df['net_content_sent']
    df['alpha_40'] = (safe_fill(rolling_rank(df['close_pct_1D'])) - safe_fill(rolling_rank(df['volume']))) * df['net_sent']
    df['alpha_41'] = safe_fill(df['close_pct_1D'].rolling(10).corr(df['volume']).fillna(0)) * df['net_sent']
    df['alpha_42'] = safe_fill(rolling_zscore(df['volume_ewm_10'] / df['volume_ewm_20'])) * df['net_title_sent']
    df['alpha_43'] = safe_fill(rolling_zscore((df['close'] - df['open']) / (df['high'] - df['low'] + 1e-08))) * df['net_sent']
    df['alpha_44'] = -safe_fill(rolling_zscore(df['avg_price_pct_1D'])) * ((df['volume'] > df['volume_mean_30']) & (df['net_sent'] < 0)).astype(int)
    df['alpha_45'] = safe_fill(rolling_zscore(df['close_std_5'] / df['avg_price_std_5'].replace(0, np.nan))) + 0.2 * df['net_content_sent']
    df['alpha_46'] = safe_fill(rolling_zscore((df['volume'] - df['volume_mean_30']) / df['volume_std_30'].replace(0, np.nan))) * df['net_sent']
    df['alpha_47'] = safe_fill(rolling_zscore(df['close_pct_1D'])) * (df['sent_abs'] > 0).astype(int)
    df['alpha_48'] = safe_fill(rolling_zscore((df['close'] - df['low']) / (df['high'] - df['low'] + 1e-08))) * df['net_title_sent']
    df['alpha_49'] = safe_fill(rolling_zscore(df['close'].rolling(10).max() - df['close'])) * df['net_sent']
    df['alpha_50'] = -safe_fill(rolling_zscore(df['volume_ewm_10'])) * (df['net_sent'] < 0).astype(int)
    df['alpha_51'] = safe_fill(rolling_zscore((df['close_pct_1D'] + df['close_pct_2D']) / 2)) * df['sent_abs']
    df['alpha_52'] = safe_fill(rolling_zscore(df['high'] - df['low'])) * df['net_content_sent']
    df['alpha_53'] = safe_fill(rolling_zscore(df['volume'] / df['volume_ewm_20'] - 1)) * df['net_title_sent']
    df['alpha_54'] = safe_fill(rolling_zscore((df['open'] - df['close']) / df['open'])) * df['net_sent']
    df['alpha_55'] = safe_fill(rolling_zscore(df['avg_price_std_5'])) * df['sent_abs']
    df['alpha_56'] = safe_fill(rolling_zscore(df['close_pct_1D'])) * ((df['volume_ewm_10'] > df['volume_mean_30']) & (df['net_sent'] > 0)).astype(int)
    df['alpha_57'] = 1 / (safe_fill(rolling_zscore(df['close_std_5'])).abs().clip(lower=0.01) + 1) * df['net_sent']
    df['alpha_58'] = safe_fill(df['close'].rolling(10).skew().fillna(0)) * df['net_sent']
    df['alpha_59'] = safe_fill(rolling_zscore(df['volume'] / df['volume_std_30'].replace(0, np.nan))) * df['net_title_sent']
    df['alpha_60'] = safe_fill(rolling_zscore(df['avg_price_pct_1D'] * df['close_pct_1D'])) * df['net_sent']
    df['alpha_61'] = -safe_fill(rolling_rank(df['volume'])) * (df['net_sent'] > 0).astype(int)
    df['alpha_62'] = safe_fill(rolling_zscore(df['close'] / df['open'] - 1)) * df['net_sent']
    df['alpha_63'] = safe_fill(rolling_zscore((df['volume_ewm_10'] - df['volume_mean_30']) / df['volume_std_30'].replace(0, np.nan))) * df['net_content_sent']
    df['alpha_64'] = safe_fill(rolling_zscore(df['close_pct_2D'])) * ((df['close'] > df['high'].shift(1) * 0.95) & (df['net_sent'] > 0)).astype(int)
    df['alpha_65'] = np.sign(safe_fill(rolling_zscore(df['volume']))) * safe_fill(rolling_zscore(df['volume'])) ** 2 * df['net_sent']
    df['alpha_66'] = safe_fill(rolling_zscore(df['avg_price_std_30'] / df['close_pct_1D'].replace(0, np.nan))) * df['net_title_sent']
    df['alpha_67'] = safe_fill(rolling_zscore((df['high'] - df['close']) / (df['high'] - df['low'] + 1e-08))) * df['net_sent']
    df['alpha_68'] = safe_fill(rolling_zscore((df['close_pct_1D'] + df['avg_price_pct_1D']) / 2)) * df['sent_abs']
    df['alpha_69'] = safe_fill(rolling_zscore(df['volume_ewm_20'] - df['volume_ewm_10'])) * df['net_sent']
    df['alpha_70'] = safe_fill(rolling_zscore((2 * df['close'] - df['high'] - df['low']) / (df['high'] - df['low'] + 1e-08))) * df['net_sent']
    df['alpha_71'] = (safe_fill(rolling_rank(df['volume'])) - safe_fill(rolling_rank(df['close_pct_1D']))) * df['net_title_sent']
    df['alpha_72'] = safe_fill(df['close'].pct_change().rolling(10).corr(df['volume'].pct_change()).fillna(0)) * df['net_sent']
    df['alpha_73'] = safe_fill(rolling_zscore(df['avg_price_std_5'] - df['close_std_5'])) * df['net_content_sent']
    df['alpha_74'] = safe_fill(rolling_zscore(df['close_pct_1D'] * df['volume'] / df['volume_mean_30'])) * df['net_sent']
    df['alpha_75'] = -safe_fill(rolling_zscore(df['close_pct_2D'])) * ((safe_fill(rolling_rank(df['avg_price_std_5'])) > 0.7) & (df['net_sent'] < 0)).astype(int)
    df['alpha_76'] = safe_fill(rolling_zscore(df['volume_ewm_10'] / df['volume_ewm_20'] - 1)) * df['net_sent']
    df['alpha_77'] = safe_fill(rolling_zscore((df['close'] - df['open']) / (df['high'] - df['low'] + 1e-08))) * df['net_title_sent']
    df['alpha_78'] = safe_fill(rolling_zscore(df['volume'] * df['close_pct_1D'])) * df['net_sent']
    df['alpha_79'] = safe_fill(rolling_zscore((df['high'] - df['low']) / df['close'] / df['avg_price_std_5'].replace(0, np.nan))) * df['sent_abs']
    df['alpha_80'] = (safe_fill(rolling_rank(df['close_std_5'])) - safe_fill(rolling_rank(df['volume_std_30']))) * df['net_sent']
    df['alpha_81'] = safe_fill(rolling_zscore(df['volume_std_30'] / df['volume_mean_30'] - df['avg_price_std_30'] / df['close'])) * df['net_sent']
    df['alpha_82'] = safe_fill(rolling_zscore(df['close_pct_1D'])) * ((df['volume'] > df['volume_ewm_20']) & (df['net_sent'] > 0)).astype(int)
    df['alpha_83'] = safe_fill(rolling_zscore((df['close'] - df['low']) / (df['close_pct_1D'].abs() + 1e-08))) * df['net_content_sent']
    df['alpha_84'] = -safe_fill(rolling_rank(df['avg_price_pct_1D'])) * (df['net_sent'] < 0).astype(int)
    df['alpha_85'] = safe_fill(rolling_zscore((df['open'] - df['low']) / (df['high'] - df['low'] + 1e-08))) * df['net_sent']
    df['alpha_86'] = safe_fill(rolling_zscore(df['volume_ewm_10'])) * np.sign(df['close_pct_1D'].replace(0, np.nan)).fillna(0) * df['net_sent']
    df['alpha_87'] = safe_fill(rolling_zscore(df['close_std_5'] / df['close'])) * df['net_title_sent']
    df['alpha_88'] = safe_fill(df['close'].rolling(10).apply(lambda x: (x / x.cummax() - 1).min()).fillna(0)) * df['net_sent']
    df['alpha_89'] = safe_fill(rolling_zscore((df['volume_ewm_10'] - df['volume_ewm_20']) / df['volume_mean_30'])) * df['net_content_sent']
    df['alpha_90'] = safe_fill(rolling_zscore(df['close_pct_1D'] * df['close_std_5'])) * df['sent_abs']
    df['alpha_91'] = safe_fill(rolling_zscore((df['high'] - df['low']) / df['volume'].replace(0, np.nan))) * df['net_sent']
    df['alpha_92'] = safe_fill(df['close'].rolling(10).apply(lambda x: (x.iloc[-1] - x.min()) / (x.max() - x.min() + 1e-08))) * df['net_sent']
    df['alpha_93'] = safe_fill(rolling_zscore(df['volume_std_30'] / df['volume_mean_30'] - df['avg_price_std_30'] / df['avg_price_std_5'].replace(0, np.nan))) * df['net_sent']
    df['alpha_94'] = -safe_fill(rolling_zscore(df['close_pct_1D'] ** 3)) * df['net_content_sent']
    df['alpha_95'] = safe_fill(rolling_zscore(df['volume'] / df['volume_ewm_10'] - df['volume'] / df['volume_ewm_20'])) * df['net_title_sent']
    df['alpha_96'] = safe_fill(rolling_zscore((2 * df['close'] - df['high'] - df['low']) / (df['high'] - df['low'] + 1e-08))) * df['sent_abs']
    df['alpha_97'] = safe_fill(rolling_zscore(df['volume_ewm_20'] / df['volume_std_30'].replace(0, np.nan))) * df['net_sent']
    df['alpha_98'] = safe_fill(rolling_zscore(df['close_pct_1D'])) * (df['net_sent'] == 0).astype(int)
    df['alpha_99'] = safe_fill(rolling_zscore(df['avg_price_std_5'] - df['avg_price_std_30'])) * safe_fill(rolling_rank(df['volume']))
    df['alpha_100'] = df['net_sent']
    df.drop(columns=['net_title_sent', 'net_content_sent', 'net_sent', 'sent_abs'], inplace=True, errors='ignore')
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for BVB completed.')
    return df


def apply_alphas_CTG(df):
    df = df.copy()
    print('Applying alphas for CTG...')
    df['net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent'] = df['net_title'] + df['net_content']

    def zscore(series, window=5):
        return (series - series.rolling(window).mean()) / series.rolling(window).std().clip(lower=1e-08)

    def rank_norm(series):
        return series.rank(pct=True)
    df['alpha_1'] = df['close_pct_1D'] * df['net_sent']
    df['alpha_2'] = df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_3'] = df['close_pct_1D'] * rank_norm(df['volume']) * df['net_sent']
    df['alpha_4'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-06) * df['net_content']
    df['alpha_5'] = df['close_std_5'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_6'] = df['volume_ewm_10'] / df['volume_mean_30'].clip(lower=1e-06) * df['close_pct_1D'] * df['net_sent']
    df['alpha_7'] = df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_8'] = (df['high'] - df['low']) / df['close'] * df['volume_std_30'] * df['net_title']
    df['alpha_9'] = df['close_pct_1D'] * df['close_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_10'] = df['volume'] * df['close_pct_2D'] * df['net_sent'].shift(1).fillna(0)
    df['alpha_11'] = zscore(df['close_pct_1D']) * df['net_content'].fillna(0)
    df['alpha_12'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['net_sent']
    df['alpha_13'] = df['volume_ewm_20'] / df['volume_mean_30'].clip(lower=1e-06) * df['close_std_5'] * df['net_title']
    df['alpha_14'] = df['avg_price_std_5'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_15'] = df['close'] * df['close_pct_1D'] * df['net_content'] * 0.01
    df['alpha_16'] = (df['high'] - df['low']).rolling(5).mean() / df['close'] * df['net_sent']
    df['alpha_17'] = (df['close'] - df['open']) * df['volume'] * df['net_sent'] * 1e-06
    df['alpha_18'] = df['avg_price_pct_1D'].rank(pct=True) * df['net_sent']
    df['alpha_19'] = (df['close_pct_1D'] + df['close_pct_2D']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_20'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_21'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-06) * df['net_sent']
    df['alpha_22'] = df['close_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30'].clip(lower=1e-06) - 1) * df['net_content']
    df['alpha_23'] = df['avg_price_std_30'] * df['net_title'] * df['close_pct_1D'].align(df['close_pct_1D'], method='ffill')[0]
    df['alpha_24'] = (df['open'] - df['close']) / df['close'] * df['volume_std_30'] * df['net_sent']
    df['alpha_25'] = df['close_pct_2D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_26'] = (df['close'] - df['close'].rolling(3).mean()) * df['net_sent'] * 0.1
    df['alpha_27'] = df['volume'] * df['avg_price_pct_1D'] * df['net_content'] * 1e-05
    df['alpha_28'] = zscore(df['volume_ewm_10']) * df['close_pct_1D'] * df['net_title']
    df['alpha_29'] = df['close_std_5'] * (df['high'] - df['low']) / df['close'] * df['net_sent']
    df['alpha_30'] = (df['close_pct_1D'] > 0).astype(int) * df['net_content'] - (df['close_pct_1D'] < 0).astype(int) * abs(df['net_title'])
    df['alpha_31'] = df['avg_price_std_5'] * df['volume_ewm_20'] * df['net_sent'] * 1e-06
    df['alpha_32'] = df['close_pct_1D'] * (1 + df['net_sent'])
    df['alpha_33'] = (df['volume'] - df['volume_mean_30']) / df['volume_mean_30'].clip(lower=1e-06) * df['close_pct_2D'] * df['net_content']
    df['alpha_34'] = df['close'] * df['volume_std_30'] * df['net_title'] * 1e-06
    df['alpha_35'] = df['close_pct_1D'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_36'] = (df['high'].rolling(5).max() - df['low'].rolling(5).min()) / df['close'] * df['net_sent']
    df['alpha_37'] = df['volume_ewm_10'] * df['avg_price_pct_1D'] * df['net_content'] * 1e-06
    df['alpha_38'] = df['close_pct_1D'] / df['close_std_5'].clip(lower=1e-06) * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_39'] = (df['close'] - df['open']) * df['volume'] * df['net_sent'].shift(1).fillna(0) * 1e-06
    df['alpha_40'] = df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_41'] = (df['close'] - df['close'].rolling(10).mean()) * df['net_sent'] * 0.1
    df['alpha_42'] = zscore(df['close_pct_1D'], window=10) * df['net_title']
    df['alpha_43'] = df['volume'] * df['close_std_5'] * df['net_content'] * 1e-06
    df['alpha_44'] = df['close_pct_1D'] * (df['volume_ewm_20'] / df['volume_mean_30'].clip(lower=1e-06)) * df['net_sent']
    df['alpha_45'] = (df['high'] - df['low']) * df['close_pct_2D'] * df['net_sent'] * 0.01
    df['alpha_46'] = df['avg_price_std_30'] / df['avg_price_pct_1D'].abs().clip(lower=1e-06) * df['net_content']
    df['alpha_47'] = (df['close'] - df['low']) * df['volume_std_30'] * df['net_title'] * 1e-06
    df['alpha_48'] = df['close_pct_1D'].rank(pct=True) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_49'] = (df['open'] - df['low']) / (df['high'] - df['low'] + 1e-06) * df['net_sent']
    df['alpha_50'] = df['close_pct_2D'] * (1 + df['net_content'])
    df['alpha_51'] = df['volume_ewm_10'] / df['volume_ewm_20'].clip(lower=1e-06) * df['close_pct_1D'] * df['net_title']
    df['alpha_52'] = (df['close'] - df['open']) * df['avg_price_std_5'] * df['net_sent'] * 0.01
    df['alpha_53'] = (df['close_pct_1D'] > 0.005).astype(int) * df['net_content'] - (df['close_pct_1D'] < -0.005).astype(int) * abs(df['net_title'])
    df['alpha_54'] = (df['volume'] - df['volume_ewm_10']) / df['volume_ewm_10'].clip(lower=1e-06) * df['close_pct_1D'] * df['net_sent']
    df['alpha_55'] = df['high'] / df['low'] * df['net_sent'] - 1
    df['alpha_56'] = (df['close'] - df['close'].shift(1)) / df['close'].shift(1) * df['volume_std_30'] * df['net_content'] * 0.0001
    df['alpha_57'] = zscore(df['close_pct_2D']) * df['net_sent']
    df['alpha_58'] = df['volume_ewm_20'] * df['avg_price_pct_1D'] * df['net_title'] * 1e-06
    df['alpha_59'] = df['close_pct_1D'] * (df['high'] - df['low']).rolling(3).mean() / df['close'] * df['net_sent']
    df['alpha_60'] = (df['close'] > df['open']).astype(int) * df['net_content'] - (df['close'] < df['open']).astype(int) * abs(df['net_title'])
    df['alpha_61'] = df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * df['avg_price_std_5']
    df['alpha_62'] = df['volume'] / df['volume_mean_30'].clip(lower=1e-06) * df['close_pct_1D'] * df['net_sent'].shift(2).fillna(0)
    df['alpha_63'] = (df['close'] - df['low']) / (df['close'] + 1e-06) * df['net_sent']
    df['alpha_64'] = df['avg_price_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * df['volume_std_30']
    df['alpha_65'] = (df['high'] - df['close']) / (df['high'] - df['low'] + 1e-06) * df['net_sent']
    df['alpha_66'] = df['close_pct_1D'] * df['net_sent'] * (df['volume_ewm_10'] / df['volume_mean_30'].clip(lower=1e-06))
    df['alpha_67'] = (df['close'] - df['close'].shift(5)) / df['close'].shift(5) * df['net_sent'] * 0.1
    df['alpha_68'] = df['close_std_5'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc']) * df['volume_ewm_20'] * 1e-07
    df['alpha_69'] = (df['volume'] - df['volume_std_30']) / df['volume_std_30'].clip(lower=1e-06) * df['close_pct_1D'] * df['net_content']
    df['alpha_70'] = df['avg_price_std_30'] * df['net_title'] * df['close_pct_2D']
    df['alpha_71'] = df['close_pct_1D'] * (df['open'] - df['close']) / df['close'] * df['net_sent']
    df['alpha_72'] = rank_norm(df['close_std_5']) * df['net_content']
    df['alpha_73'] = (df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std().clip(lower=1e-06) * df['net_sent']
    df['alpha_74'] = df['volume_ewm_10'] * df['close_pct_2D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc']) * 1e-06
    df['alpha_75'] = (df['high'] - df['low']).rolling(3).std() * df['close_pct_1D'] * df['net_sent']
    df['alpha_76'] = df['close'] * df['volume'] * df['net_sent'] * 1e-07
    df['alpha_77'] = (df['close_pct_1D'] + df['avg_price_pct_1D']) / 2 * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_78'] = df['volume_std_30'] * df['avg_price_std_5'] * df['net_sent'] * 1e-07
    df['alpha_79'] = (df['close'] > df['close'].shift(1)).astype(int) * df['net_content'] - (df['close'] < df['close'].shift(1)).astype(int) * abs(df['net_title'])
    df['alpha_80'] = df['close_pct_1D'] * (df['volume_ewm_20'] / df['volume_mean_30'].clip(lower=1e-06) - 1) * df['net_sent']
    df['alpha_81'] = (df['close'] - df['low']) * df['net_sent'] / (df['high'] - df['low'] + 1e-06)
    df['alpha_82'] = df['close_pct_2D'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_83'] = (df['volume'] - df['volume_mean_30'].shift(1)) / df['volume_mean_30'].clip(lower=1e-06) * df['close_pct_1D'] * df['net_content']
    df['alpha_84'] = df['avg_price_pct_1D'] * df['volume_ewm_10'] * df['net_sent'] * 1e-06
    df['alpha_85'] = (df['close'] - df['open']).rolling(3).mean() * df['net_sent'] * 0.1
    df['alpha_86'] = df['close_pct_1D'] * df['net_sent'] * (1 - df['close_std_5'] / df['avg_price_std_30'].clip(lower=1e-06))
    df['alpha_87'] = (df['high'] - df['low']) * df['net_sent'] / df['close'] * 10.0
    df['alpha_88'] = rank_norm(df['volume_ewm_10']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_89'] = (df['close_pct_1D'] < 0).astype(int) * df['net_content'] - (df['close_pct_1D'] > 0).astype(int) * abs(df['net_title'])
    df['alpha_90'] = df['volume_std_30'] / df['volume_mean_30'].clip(lower=1e-06) * df['close_pct_2D'] * df['net_sent']
    df['alpha_91'] = df['close'] * df['close_pct_2D'] * df['net_content'] * 0.01
    df['alpha_92'] = zscore(df['avg_price_pct_1D'], window=5) * df['net_title']
    df['alpha_93'] = (df['volume'] - df['volume_ewm_20']) / df['volume_ewm_20'].clip(lower=1e-06) * df['close_pct_1D'] * df['net_sent']
    df['alpha_94'] = df['close_std_5'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc']) * df['volume_ewm_10'] * 1e-07
    df['alpha_95'] = (df['close'] - df['open']) * df['net_sent'] * df['volume_std_30'] * 1e-06
    df['alpha_96'] = df['close_pct_1D'] * (df['high'] - df['low']).rolling(5).mean() * df['net_content'] * 0.01
    df['alpha_97'] = (df['close'] - df['close'].shift(1)).rolling(3).std() * df['net_sent'] * 0.1
    df['alpha_98'] = df['avg_price_pct_1D'] * df['volume_ewm_20'] / (df['close_std_5'] + 1e-06) * df['net_title']
    df['alpha_99'] = df['close_pct_1D'] * (1 + 0.5 * df['net_content'] + 0.3 * df['net_title'])
    df['alpha_100'] = (df['close'] - df['open']).rolling(10).mean() * df['net_sent'] * 0.1
    for col in df.columns:
        if col.startswith('alpha_'):
            df[col] = df[col].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for CTG completed.')
    return df


def apply_alphas_EIB(df):
    df = df.copy()
    print('Applying alphas for EIB...')
    df['net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent'] = df['net_title'] + df['net_content']
    df['volume_z'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30']
    df['close_z'] = (df['close'] - df['close'].rolling(5).mean()) / df['close_std_5']
    df['avg_price_z'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    df['avg_price_z'] = (df['avg_price_z'] - df['avg_price_z'].rolling(30).mean()) / df['avg_price_std_30']
    df['return_rank'] = df['close_pct_1D'].rank(pct=True)
    df['alpha_1'] = df['close_pct_1D'] * df['net_title']
    df['alpha_2'] = df['close_pct_2D'] * df['net_content']
    df['alpha_3'] = df['close_pct_1D'] * df['net_sent']
    df['alpha_4'] = df['avg_price_pct_1D'] * df['net_title']
    df['alpha_5'] = df['avg_price_pct_1D'] * df['net_content']
    df['alpha_6'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['net_sent']
    df['alpha_7'] = df['close_pct_1D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_8'] = df['close_pct_2D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_9'] = df['close_pct_1D'] * (df['net_title'] > 0)
    df['alpha_10'] = df['close_pct_2D'] * (df['net_content'] < 0)
    df['alpha_11'] = df['volume'] / df['volume_mean_30'] * df['net_title']
    df['alpha_12'] = df['volume'] / df['volume_ewm_10'] * df['net_content']
    df['alpha_13'] = df['volume_z'] * df['net_sent']
    df['alpha_14'] = (df['volume'] - df['volume_mean_30']) * df['net_title'] / 1000000.0
    df['alpha_15'] = df['volume'] / df['volume_ewm_20'] * df['net_content']
    df['alpha_16'] = df['volume_z'] * (df['close_pct_1D'] * df['net_sent'])
    df['alpha_17'] = df['volume_std_30'] / df['volume_mean_30'] * df['net_title']
    df['alpha_18'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['net_content'] / 1000000.0
    df['alpha_19'] = df['volume_z'] * (df['net_title'] + df['net_content'])
    df['alpha_20'] = (df['volume'] * df['net_sent']).pct_change()
    df['alpha_21'] = df['close_std_5'] * df['net_title']
    df['alpha_22'] = df['avg_price_std_5'] * df['net_content']
    df['alpha_23'] = (df['high'] - df['low']) / df['close'] * df['net_sent']
    df['alpha_24'] = (df['high'] - df['open']) * df['net_title']
    df['alpha_25'] = (df['open'] - df['low']) * df['net_content']
    df['alpha_26'] = df['close_std_5'] * df['close_pct_1D'] * df['net_sent']
    df['alpha_27'] = df['avg_price_std_30'] * df['net_title']
    df['alpha_28'] = df['avg_price_std_5'] * df['close_pct_2D'] * df['net_content']
    df['alpha_29'] = (df['high'] - df['low']).rolling(5).mean() / df['close'] * df['net_sent']
    df['alpha_30'] = df['close_std_5'] * df['volume_z'] * df['net_title']
    df['alpha_31'] = -df['close_pct_1D'] * df['net_title']
    df['alpha_32'] = -df['avg_price_pct_1D'] * df['net_content']
    df['alpha_33'] = -df['close_pct_2D'] * df['net_sent']
    df['alpha_34'] = -df['close_pct_1D'] * (df['net_title'] + 1)
    df['alpha_35'] = -df['close_pct_1D'] * (df['net_content'] > 0)
    df['alpha_36'] = -df['avg_price_pct_1D'] * (df['net_title'] < 0)
    df['alpha_37'] = -(df['close_pct_1D'] + df['avg_price_pct_1D']) * df['net_sent']
    df['alpha_38'] = -(df['close_pct_1D'] * df['volume_z']) * df['net_title']
    df['alpha_39'] = -(df['close_pct_2D'] * df['volume_z']) * df['net_content']
    df['alpha_40'] = -df['close_std_5'] * df['close_pct_1D'] * df['net_sent']
    df['alpha_41'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['net_title']
    df['alpha_42'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['net_content']
    df['alpha_43'] = (df['volume_ewm_20'] - df['volume_mean_30']) * df['net_sent']
    df['alpha_44'] = df['volume_ewm_10'] / df['volume_ewm_20'] * df['net_title']
    df['alpha_45'] = df['volume_ewm_10'] / df['volume_mean_30'] * df['net_content']
    df['alpha_46'] = df['volume_ewm_10'].pct_change() * df['net_sent']
    df['alpha_47'] = (df['volume_ewm_10'] - df['volume']) * df['net_title'] / 1000000.0
    df['alpha_48'] = (df['volume_ewm_20'] - df['volume']) * df['net_content'] / 1000000.0
    df['alpha_49'] = (df['volume_ewm_10'] - df['volume_ewm_20']).rank() * df['net_sent']
    df['alpha_50'] = (df['volume_ewm_10'] / df['volume']).pct_change() * df['net_title']
    df['alpha_51'] = df['return_rank'] * df['net_content']
    df['alpha_52'] = df['close_pct_1D'].rank(pct=True) * df['net_title']
    df['alpha_53'] = df['volume'].rank(pct=True) * df['net_sent']
    df['alpha_54'] = df['close_std_5'].rank(pct=True) * df['net_title']
    df['alpha_55'] = (df['high'] - df['low']).rank(pct=True) * df['net_content']
    df['alpha_56'] = (df['close'] / df['open'] - 1).rank() * df['net_sent']
    df['alpha_57'] = (df['avg_price_pct_1D'].rank(pct=True) - 0.5) * df['net_title']
    df['alpha_58'] = (df['close_z'].rank(pct=True) - 0.5) * df['net_content']
    df['alpha_59'] = df['volume_z'].rank(pct=True) * (df['net_title'] + df['net_content'])
    df['alpha_60'] = df['close_pct_2D'].rank(pct=True) * (df['net_sent'] > 0)
    df['alpha_61'] = df['close_z'] * df['net_title']
    df['alpha_62'] = df['volume_z'] * df['close_z'] * df['net_content']
    df['alpha_63'] = (df['close_z'] + df['volume_z']) * df['net_sent']
    df['alpha_64'] = df['avg_price_z'] * df['net_title']
    df['alpha_65'] = (df['close_z'] - df['avg_price_z']) * df['net_content']
    df['alpha_66'] = df['close_z'] * df['volume_z'] * df['net_sent']
    df['alpha_67'] = df['close_z'] * df['close_std_5'] * df['net_title']
    df['alpha_68'] = df['volume_z'] * df['close_std_5'] * df['net_content']
    df['alpha_69'] = df['close_z'] * df['volume_ewm_10'] / df['volume_mean_30'] * df['net_sent']
    df['alpha_70'] = df['close_z'] * df['close_pct_1D'] * (df['net_title'] + 0.1)
    df['alpha_71'] = df['close_pct_1D'] + 0.01 * df['net_title']
    df['alpha_72'] = df['close_pct_2D'] + 0.01 * df['net_content']
    df['alpha_73'] = df['close_pct_1D'] + 0.02 * (df['net_title'] + df['net_content'])
    df['alpha_74'] = df['volume_z'] + 0.5 * df['net_sent']
    df['alpha_75'] = (df['close'] - df['open']) / df['open'] + 0.01 * df['net_title']
    df['alpha_76'] = df['close_std_5'] + 0.1 * df['net_content']
    df['alpha_77'] = (df['high'] - df['low']) / df['close'] + 0.05 * df['net_sent']
    df['alpha_78'] = df['avg_price_pct_1D'] + 0.01 * (df['net_title'] - df['net_content'])
    df['alpha_79'] = df['close_pct_1D'] * (1 + 0.5 * df['net_sent'])
    df['alpha_80'] = df['volume'] / df['volume_mean_30'] + 0.2 * df['net_title']
    df['alpha_81'] = df['close_pct_1D'] * df['net_title'] * (df['net_content'] + 1)
    df['alpha_82'] = df['close_pct_2D'] * (df['net_title'] - df['net_content'])
    df['alpha_83'] = df['close_pct_1D'] * df['net_title'] + df['close_pct_2D'] * df['net_content']
    df['alpha_84'] = df['close_pct_1D'] * df['title_sent_pos_disc'] + df['close_pct_2D'] * df['content_sent_pos_disc']
    df['alpha_85'] = df['close_pct_1D'] * df['title_sent_neg_disc'] + df['close_pct_2D'] * df['content_sent_neg_disc']
    df['alpha_86'] = df['volume_z'] * (df['net_title'] + 1) * (df['net_content'] + 1)
    df['alpha_87'] = (df['close'] - df['open']) * df['net_title'] * df['net_content']
    df['alpha_88'] = df['close_std_5'] * df['net_title'] * (df['avg_price_std_5'] * df['net_content'])
    df['alpha_89'] = df['close_pct_1D'] * df['net_sent'] + df['volume_z']
    df['alpha_90'] = (df['close_pct_1D'] + df['avg_price_pct_1D']) * (df['net_title'] + df['net_content'])
    df['alpha_91'] = df['close_pct_1D'].abs() * df['net_sent']
    df['alpha_92'] = (df['close'] - df['low']) / (df['high'] - df['low']) * df['net_title']
    df['alpha_93'] = df['close_pct_1D'] * (df['volume'] - df['volume_mean_30']) * df['net_content'] / 1000000.0
    df['alpha_94'] = df['close_std_5'] * (df['close_pct_1D'].rank(pct=True) - 0.5) * df['net_sent']
    df['alpha_95'] = (df['close_z'] > 0) * df['close_pct_1D'] * df['net_title']
    df['alpha_96'] = (df['volume_z'] > 0) * df['close_pct_1D'] * df['net_content']
    df['alpha_97'] = df['close_pct_1D'] * (df['net_title'] + df['net_content']) ** 2
    df['alpha_98'] = df['close_pct_2D'] * df['net_sent'].clip(-1, 1)
    df['alpha_99'] = (df['close_pct_1D'] * df['net_sent']).rolling(3).mean()
    df['alpha_100'] = (df['close_pct_2D'] * df['net_sent']).rolling(5).mean()
    for col in [c for c in df.columns if 'alpha_' in c]:
        df[col] = df[col].fillna(method='ffill').fillna(method='bfill').fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for EIB completed.')
    return df


def apply_alphas_HDB(df):
    df = df.copy()
    print('Applying alphas for HDB...')
    df['alpha_1'] = df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_2'] = (df['volume'] / df['volume_mean_30'] - 1) * df['title_sent_neg_disc']
    df['alpha_3'] = np.where(df['title_sent_neg_disc'] == -1, -df['close_std_5'] * df['close_pct_1D'], df['close_std_5'] * df['close_pct_1D'])
    net_sent = df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_4'] = df['close_pct_2D'] * net_sent
    df['alpha_5'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['content_sent_neg_disc']
    df['alpha_6'] = (df['close'] - df['close'].rolling(5).mean()) / df['close_std_5'] * df['title_sent_pos_disc']
    df['alpha_7'] = df['volume_ewm_10'] / df['volume_ewm_20'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_8'] = -df['avg_price_std_5'] * df['close_pct_1D'] * df['title_sent_neg_disc']
    high_vol = (df['volume'] > 1.5 * df['volume_mean_30']).astype(int)
    df['alpha_9'] = high_vol * df['close_pct_1D'] * df['content_sent_pos_disc']
    df['alpha_10'] = df['close'].rolling(5).corr(df['volume']) * net_sent
    close_pct_z = (df['close_pct_1D'] - df['close_pct_1D'].rolling(10).mean()) / df['close_pct_1D'].rolling(10).std()
    df['alpha_11'] = close_pct_z * df['title_sent_neg_disc']
    df['alpha_12'] = df['volume'] / df['volume_mean_30'] * df['close_pct_1D'] * -df['title_sent_neg_disc']
    df['alpha_13'] = df['close_pct_2D'] / df['close_std_5'] * df['content_sent_pos_disc']
    df['alpha_14'] = df['avg_price_std_5'] / df['avg_price_std_30'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_15'] = (df['volume_ewm_10'] / df['volume_mean_30'] - 1) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_16'] = df['close'].rolling(10).rank(pct=True) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_17'] = df['close_pct_1D'] * df['close_pct_2D'] * net_sent
    df['alpha_18'] = df['close_std_5'] / df['avg_price_std_30'] * df['content_sent_neg_disc']
    price_up = (df['close_pct_1D'] > 0).astype(float)
    vol_down = (df['volume'] < df['volume_mean_30']).astype(float)
    df['alpha_19'] = price_up * vol_down * df['title_sent_pos_disc']
    mr_signal = (df['close'].rolling(5).mean() - df['close']) / df['close_std_5']
    df['alpha_20'] = mr_signal * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_21'] = df['volume'] * df['close_pct_1D'] * net_sent
    df['alpha_22'] = np.sign(df['close_pct_1D']) * df['content_sent_neg_disc']
    vol_quant = df['volume'].rolling(10).rank(pct=True)
    df['alpha_23'] = vol_quant * df['close_pct_1D'] * df['title_sent_pos_disc']
    df['alpha_24'] = df['volume'].pct_change() * net_sent
    df['alpha_25'] = -df['close_std_5'] * df['close_pct_1D'] * df['title_sent_neg_disc']
    df['alpha_26'] = df['close_pct_1D'] * (df['content_sent_neg_disc'] == -1)
    df['alpha_27'] = (df['close_pct_1D'] + df['volume'].pct_change() * 0.01) * net_sent
    df['alpha_28'] = df['close_pct_1D'].rolling(10).rank(pct=True) * df['content_sent_pos_disc']
    df['alpha_29'] = df['close'] * df['volume'] / (1 + df['close_std_5']) * df['title_sent_neg_disc']
    df['alpha_30'] = np.where(net_sent != 0, df['close_pct_1D'] / df['close_std_5'], 0)
    df['alpha_31'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_32'] = (df['high'] - df['low']) / df['close'] * df['title_sent_neg_disc']
    df['alpha_33'] = -df['close_pct_1D'] * (abs(df['close_pct_1D']) > df['close_std_5']) * net_sent
    df['alpha_34'] = (df['volume'] - df['volume_ewm_10']) * df['content_sent_pos_disc']
    df['alpha_35'] = np.sign(df['close_pct_1D']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_36'] = df['close'].rolling(5).corr(df['volume']) * net_sent
    df['alpha_37'] = (df['close_pct_2D'] - df['close_pct_1D']) * net_sent
    vol_z = (df['volume'] - df['volume_mean_30']) / df['volume_std_30']
    df['alpha_38'] = vol_z * df['close_pct_1D'] * df['title_sent_neg_disc']
    df['alpha_39'] = (df['close'] - df['low'].rolling(5).min()) / (df['high'].rolling(5).max() - df['low'].rolling(5).min()) * df['content_sent_pos_disc']
    df['alpha_40'] = (df['close'] * df['volume']).rolling(5).mean() / df['close'] * net_sent
    df['alpha_41'] = df['close_pct_1D'] / df['close_std_5'] * df['content_sent_pos_disc']
    df['alpha_42'] = df['avg_price_std_5'] * (df['content_sent_neg_disc'] == -1)
    df['alpha_43'] = (df['volume'] > df['volume_mean_30'] + df['volume_std_30']) * df['title_sent_neg_disc']
    df['alpha_44'] = df['close_pct_1D'].ewm(span=5).mean() * net_sent
    df['alpha_45'] = (df['close'] / df['close'].rolling(10).mean() - 1) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_46'] = df['close_std_5'] / df['avg_price_std_30'] * df['title_sent_neg_disc']
    both_neg = (df['title_sent_neg_disc'] == -1) & (df['content_sent_neg_disc'] == -1)
    df['alpha_47'] = df['close_pct_1D'] * both_neg.astype(int)
    vol_change_30 = df['volume'].pct_change(periods=5).rolling(30).mean()
    df['alpha_48'] = vol_change_30 * df['content_sent_pos_disc']
    df['alpha_49'] = (df['close'] - df['open']) / df['open'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_50'] = df['avg_price_std_5'] * net_sent
    turnover = df['volume'] * df['close']
    df['alpha_51'] = (turnover / turnover.rolling(10).mean() - 1) * df['title_sent_pos_disc']
    df['alpha_52'] = df['close_pct_1D'].rolling(5).min() * df['content_sent_neg_disc']
    df['alpha_53'] = df['close_pct_1D'].rolling(5).max() * df['title_sent_pos_disc']
    df['alpha_54'] = df['close_pct_1D'].diff() * net_sent
    vol_med = df['volume'].rolling(20).median()
    df['alpha_55'] = (df['volume'] - vol_med) / df['volume_std_30'] * df['close_pct_1D'] * df['content_sent_neg_disc']
    df['alpha_56'] = (df['close_pct_1D'] + df['volume'].pct_change()) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_57'] = df['close'] * df['volume'] * net_sent
    vol_rank = df['close_std_5'].rank(pct=True)
    df['alpha_58'] = df['close_pct_1D'] * vol_rank * df['content_sent_pos_disc']
    df['alpha_59'] = df['volume'].pct_change() * df['close_pct_1D'] * net_sent
    df['alpha_60'] = (df['high'] - df['low']) * df['title_sent_neg_disc']
    df['alpha_61'] = (df['close_pct_1D'].rolling(3).mean() - df['close_pct_1D'].rolling(20).mean()) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_62'] = -df['volume'] * df['close_pct_1D'] * df['title_sent_neg_disc']
    df['alpha_63'] = df['close_pct_2D'] / df['avg_price_std_30'] * net_sent
    df['alpha_64'] = df['volume'] * df['close_pct_1D'] * (1 - 2 * (df['content_sent_neg_disc'] == -1))
    df['alpha_65'] = df['volume'].rolling(10).corr(df['close']) * net_sent
    df['alpha_66'] = df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] != 0)
    df['alpha_67'] = vol_z * df['close_pct_1D'] * df['content_sent_pos_disc']
    df['alpha_68'] = (df['open'] - df['close'].shift(1)) / df['close'].shift(1) * df['title_sent_neg_disc']
    df['alpha_69'] = df['volume'] * (df['high'] - df['low']) / df['close'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_70'] = (df['close_pct_1D'].ewm(span=10).mean() - df['volume'].pct_change().ewm(span=10).mean()) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    vwap = (df['close'] * df['volume']).cumsum() / df['volume'].cumsum()
    df['alpha_71'] = (df['close'] - vwap) / df['close'] * df['title_sent_pos_disc']
    df['alpha_72'] = (df['close_std_5'] - df['avg_price_std_30']) * net_sent
    df['alpha_73'] = np.sign(df['close_pct_1D']) * vol_rank * (df['content_sent_neg_disc'] == -1)
    df['alpha_74'] = df['volume'].pct_change(5) * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_75'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-08) * df['content_sent_pos_disc']
    df['alpha_76'] = df['close'].rolling(5).skew() * net_sent
    df['alpha_77'] = df['close'].rolling(5).kurt() * df['title_sent_neg_disc']
    avg_price = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    df['alpha_78'] = avg_price.pct_change() * df['content_sent_neg_disc']
    df['alpha_79'] = df['volume'] * df['close_pct_1D'] * net_sent
    df['alpha_80'] = (df['close'] - df['close'].shift(2)) / df['close'].shift(2) * df['title_sent_pos_disc']
    df['alpha_81'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_82'] = -((df['title_sent_neg_disc'] == -1) & (df['close_pct_1D'] > 0))
    df['alpha_83'] = df['volume'].rolling(5).min() * df['close_pct_1D'] * df['content_sent_neg_disc']
    df['alpha_84'] = df['volume'].rolling(5).max() * df['close_pct_1D'] * df['title_sent_pos_disc']
    df['alpha_85'] = df['close_pct_1D'] / (df['close_pct_1D'].abs().rolling(5).sum() + 1e-08) * net_sent
    df['alpha_86'] = df['close_pct_1D'] * (df['volume'] / df['volume_ewm_10']) * df['title_sent_neg_disc']
    df['alpha_87'] = df['avg_price_std_5'] ** 2 * net_sent
    df['alpha_88'] = (df['volume'] > df['volume_mean_30']) * (df['close_pct_1D'] < 0) * df['content_sent_pos_disc']
    df['alpha_89'] = (df['close_pct_2D'] - df['close_pct_1D']) * df['content_sent_neg_disc']
    df['alpha_90'] = df['close_pct_1D'] / (df['volume'] + 1) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    agree_pos = (df['title_sent_pos_disc'] == 1) & (df['content_sent_pos_disc'] == 1)
    agree_neg = (df['title_sent_neg_disc'] == -1) & (df['content_sent_neg_disc'] == -1)
    df['alpha_91'] = df['close_pct_1D'] * (agree_pos.astype(int) - agree_neg.astype(int))
    df['alpha_92'] = df['close'] * df['volume'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_93'] = df['close_pct_1D'].rolling(5).sum() * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_94'] = df['volume'].pct_change() / df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    extreme_up = df['close'] > df['close'].rolling(10).mean() + 2 * df['close'].rolling(10).std()
    df['alpha_95'] = -df['close_pct_1D'] * extreme_up.astype(int) * df['title_sent_pos_disc']
    sma5 = df['close'].rolling(5).mean()
    sma20 = df['close'].rolling(20).mean()
    df['alpha_96'] = (sma5 - sma20) / df['close_std_5'] * df['content_sent_pos_disc']
    df['alpha_97'] = df['volume'] * (df['close'] - df['high'].shift(1)) / df['high'] * df['title_sent_neg_disc']
    df['alpha_98'] = df['close_pct_1D'].rolling(10).corr(df['volume'].pct_change()) * net_sent
    df['alpha_99'] = (df['close'] / df['open'] - 1) * (df['volume'] / df['volume_ewm_10']) * df['content_sent_neg_disc']
    df['alpha_100'] = df['close_pct_1D'] / (df['close_std_5'] + 1e-08) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] - df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for HDB completed.')
    return df


def apply_alphas_KLB(df):
    df = df.copy()
    print('Applying alphas for KLB...')
    df['net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_total'] = df['net_title'] + df['net_content']
    df['close_ma_5'] = df['close'].rolling(5).mean()
    df['close_ma_10'] = df['close'].rolling(10).mean()
    df['close_ma_20'] = df['close'].rolling(20).mean()
    df['close_ma_30'] = df['close'].rolling(30).mean()
    df['close_max_10'] = df['close'].rolling(10).max()
    df['close_min_10'] = df['close'].rolling(10).min()
    df['close_max_20'] = df['close'].rolling(20).max()
    df['close_min_20'] = df['close'].rolling(20).min()
    df['volume_ma_5'] = df['volume'].rolling(5).mean()
    df['volume_ma_10'] = df['volume'].rolling(10).mean()
    df['volume_ma_20'] = df['volume'].rolling(20).mean()
    df['volume_std_5'] = df['volume'].rolling(5).std()
    df['volume_std_10'] = df['volume'].rolling(10).std()
    df['volume_std_20'] = df['volume'].rolling(20).std()
    df['high_low_range'] = (df['high'] - df['low']) / df['close']
    df['close_open_chg'] = (df['close'] - df['open']) / df['open']
    df['ret_3D'] = df['close'].pct_change(3)
    df['ret_5D'] = df['close'].pct_change(5)
    df['close_rank_20'] = df['close'].rolling(20).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    df.fillna(method='ffill', inplace=True)
    df.fillna(0, inplace=True)
    df['alpha_1'] = (df['close'] - df['close_ma_10']) * df['net_title']
    df['alpha_2'] = df['close_pct_1D'] * df['net_content']
    df['alpha_3'] = (df['volume'] - df['volume_ewm_20']) / df['volume_ewm_20'] * df['net_title']
    df['alpha_4'] = df['close_std_5'] * df['net_content']
    df['alpha_5'] = df['volume_std_30'] * df['close_pct_1D'] * df['net_total']
    df['alpha_6'] = df['avg_price_std_30'] * df['close_pct_2D'] * df['net_title']
    df['alpha_7'] = df['volume_mean_30'] * df['close_pct_1D'] * df['net_content']
    df['alpha_8'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['net_title']
    df['alpha_9'] = df['volume_ewm_10'] / df['volume_mean_30'] * df['net_content']
    df['alpha_10'] = df['avg_price_std_5'] * df['avg_price_pct_1D'] * df['net_total']
    df['alpha_11'] = df['close_rank_20'] * df['net_content']
    df['alpha_12'] = df['volume'].rolling(30).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1]) * df['net_title']
    df['alpha_13'] = (df['close'] - df['close_min_10']) / (df['close_max_10'] - df['close_min_10'] + 1e-09) * df['net_total']
    df['alpha_14'] = (df['close'] - df['close_max_20']) / df['close_max_20'] * df['net_title']
    df['alpha_15'] = (df['close'] - df['close_min_20']) / df['close_min_20'] * df['net_content']
    df['alpha_16'] = df['volume_std_5'] * df['avg_price_std_5'] * df['net_title']
    df['alpha_17'] = df['volume_ewm_10'] * df['close_pct_1D'] * df['net_content']
    df['alpha_18'] = (df['volume_mean_30'] - df['volume_ma_10']) / (df['volume_mean_30'] + 1e-09) * df['net_total']
    df['alpha_19'] = df['close'].rolling(10).var() * df['net_title']
    df['alpha_20'] = (df['volume_ewm_20'] - df['volume_ma_5']) / (df['volume_ma_5'] + 1e-09) * df['net_content']
    df['alpha_21'] = df['ret_3D'] * df['volume_std_10'] * df['net_title']
    df['alpha_22'] = df['ret_5D'] * df['volume_mean_30'] * df['net_content']
    df['alpha_23'] = df['high_low_range'] * df['net_total']
    df['alpha_24'] = df['close_open_chg'] * df['net_title']
    df['alpha_25'] = (df['close_ma_10'] - df['close_ma_30']) / (df['close_ma_30'] + 1e-09) * df['net_content']
    df['alpha_26'] = df['volume'] * df['close_pct_1D'] * df['net_title']
    df['alpha_27'] = df['volume_std_5'] * df['close_std_5'] * df['net_total']
    df['alpha_28'] = df['avg_price_pct_1D'] * df['net_content']
    df['alpha_29'] = df['close_pct_2D'] * df['volume_ewm_10'] * df['net_title']
    df['alpha_30'] = df['avg_price_std_30'] * df['volume_std_30'] * df['net_content']
    df['alpha_31'] = df['avg_price_std_5'] * df['close_pct_1D'] * df['net_total']
    df['alpha_32'] = (df['close_ma_10'] - df['close']) / (df['close'] + 1e-09) * df['net_title']
    df['alpha_33'] = (df['close_ma_20'] - df['close']) / (df['close'] + 1e-09) * df['net_content']
    df['alpha_34'] = df['volume'] * df['ret_5D'] * df['net_total']
    df['alpha_35'] = df['volume_ewm_10'] / (df['volume_ewm_20'] + 1e-09) * df['net_title']
    df['alpha_36'] = (df['close'] - df['close_ma_5']) / (df['close_ma_5'] + 1e-09) * df['net_content']
    df['alpha_37'] = df['avg_price_std_30'] * df['volume_std_5'] * df['net_title']
    df['alpha_38'] = df['close_pct_1D'] * (df['volume'] > df['volume_mean_30']).astype(int) * df['net_total']
    df['alpha_39'] = df['close_pct_2D'] * (df['volume'] < df['volume_ewm_10']).astype(int) * df['net_content']
    df['alpha_40'] = df['close_std_5'] * (df['close'] > df['close_ma_20']).astype(int) * df['net_title']
    df['alpha_41'] = df['volume_ewm_10'] * (df['close'] < df['close_ma_10']).astype(int) * df['net_content']
    df['alpha_42'] = df['volume_std_30'] * (df['close_pct_1D'] > 0).astype(int) * df['net_total']
    df['alpha_43'] = df['avg_price_std_5'] * (df['volume_ewm_10'] > df['volume_ewm_20']).astype(int) * df['net_title']
    df['alpha_44'] = df['avg_price_std_30'] * (df['high_low_range'] > 0.02).astype(int) * df['net_content']
    df['alpha_45'] = df['close_pct_1D'] * df['net_title'] ** 2
    df['alpha_46'] = df['close_pct_2D'] * df['net_content'] ** 2
    df['alpha_47'] = df['volume'] * df['net_content'] ** 2
    df['alpha_48'] = (df['close'] - df['close_ma_10']) * df['net_title'] * df['net_content']
    df['alpha_49'] = df['close_pct_1D'] * df['net_title'] * df['net_content']
    df['alpha_50'] = df['volume_std_30'] * df['net_title'] * df['net_content']
    df['alpha_51'] = df['ret_5D'] * df['volume_ma_20'] * df['net_content']
    df['alpha_52'] = df['ret_3D'] * df['close'].rolling(10).std() * df['net_title']
    df['alpha_53'] = df['close_pct_1D'] * df['volume_std_30'] * (df['net_title'] + df['net_content'])
    df['alpha_54'] = (df['volume'] - df['volume_ma_5']) / (df['volume_ma_5'] + 1e-09) * df['net_total']
    df['alpha_55'] = (df['close'] - df['close_min_20']) / (df['close_max_20'] - df['close_min_20'] + 1e-09) * df['net_title']
    df['alpha_56'] = df['volume_ewm_20'] * df['close_pct_1D'] * df['net_content']
    df['alpha_57'] = df['volume_mean_30'] * df['close_pct_2D'] * df['net_total']
    df['alpha_58'] = df['volume_std_5'] * df['close_std_5'] * (df['net_title'] + df['net_content'])
    df['alpha_59'] = df['volume_ewm_10'] * df['close'].rolling(10).std() * df['net_title']
    df['alpha_60'] = (df['close_ma_5'] - df['close']) / (df['close'] + 1e-09) * df['net_content']
    df['alpha_61'] = df['high_low_range'] * df['volume'] * df['net_total']
    df['alpha_62'] = df['close_pct_1D'] * (df['volume'] / (df['volume_mean_30'] + 1e-09)) * df['net_title']
    df['alpha_63'] = df['avg_price_std_30'] * df['close_pct_1D'] / (df['close'] + 1e-09) * df['net_content']
    df['alpha_64'] = df['close_pct_1D'].rolling(20).rank(pct=True) * df['net_title']
    df['alpha_65'] = df['volume'].rolling(20).rank(pct=True) * df['net_content']
    df['alpha_66'] = (df['close'] - df['close_ma_10']) * df['volume'].rolling(20).rank(pct=True) * df['net_total']
    df['alpha_67'] = (df['volume'] - df['volume_ma_10']) * df['close'].rolling(20).rank(pct=True) * df['net_title']
    df['alpha_68'] = df['close_pct_1D'] * df['close_rank_20'] * df['net_content']
    df['alpha_69'] = (df['volume_ewm_10'] / (df['volume_ewm_20'] + 1e-09) - 1) * df['net_total']
    df['alpha_70'] = (df['close'] - df['close_ma_5']) / (df['close_ma_5'] + 1e-09) * (df['volume'] / (df['volume_ma_5'] + 1e-09)) * df['net_title']
    df['alpha_71'] = df['close_pct_1D'] * df['volume_std_5'] * df['net_content']
    df['alpha_72'] = df['close_pct_2D'] * df['volume_std_20'] * df['net_title']
    df['alpha_73'] = df['avg_price_std_30'] * df['volume_std_10'] * df['net_total']
    df['alpha_74'] = (df['close'] - df['close_ma_20']) / (df['close_ma_20'] + 1e-09) * df['volume'] * df['net_content']
    df['alpha_75'] = df['volume_ewm_20'] * ((df['close'] - df['close_ma_10']) / (df['close_ma_10'] + 1e-09)) * df['net_title']
    df['alpha_76'] = df['volume_std_30'] / (df['volume_mean_30'] + 1e-09) * df['close_pct_1D'] * df['net_total']
    df['alpha_77'] = df['high_low_range'] / (df['close_ma_10'] + 1e-09) * df['net_content']
    df['alpha_78'] = df['close_open_chg'] * (df['volume'] / 1000000.0) * df['net_title']
    df['alpha_79'] = df['close_pct_1D'] * df['ret_5D'] * df['net_content']
    df['alpha_80'] = df['close_pct_2D'] * df['ret_3D'] * df['net_title']
    df['alpha_81'] = df['volume'] * ((df['close'] - df['close_ma_10']) / (df['close_ma_10'] + 1e-09)) * df['net_total']
    df['alpha_82'] = df['volume_mean_30'] * ((df['close'] - df['close_ma_20']) / (df['close_ma_20'] + 1e-09)) * df['net_title']
    df['alpha_83'] = df['volume_std_5'] * df['high_low_range'] * df['net_content']
    df['alpha_84'] = df['volume_ewm_10'] * ((df['close'] - df['close_min_10']) / (df['close_max_10'] - df['close_min_10'] + 1e-09)) * df['net_total']
    df['alpha_85'] = df['close_pct_1D'] * (df['volume'] / (df['volume_ma_5'] + 1e-09)) * df['net_title']
    df['alpha_86'] = df['close_pct_2D'] * (df['volume'] / (df['volume_ma_20'] + 1e-09)) * df['net_content']
    df['alpha_87'] = df['avg_price_std_30'] / (df['close_ma_30'] + 1e-09) * df['net_total']
    df['alpha_88'] = df['avg_price_std_5'] / (df['close_ma_5'] + 1e-09) * df['net_title']
    df['alpha_89'] = df['volume_ewm_10'] / (df['volume_ewm_20'] + 1e-09) * df['close_pct_1D'] * df['net_content']
    df['alpha_90'] = (df['close'] - df['close_ma_10']) / (df['close_ma_10'] + 1e-09) * ((df['volume'] - df['volume_ma_10']) / (df['volume_ma_10'] + 1e-09)) * df['net_title']
    df['alpha_91'] = (df['close'] - df['close_ma_20']) / (df['close_ma_20'] + 1e-09) * ((df['volume'] - df['volume_ma_20']) / (df['volume_ma_20'] + 1e-09)) * df['net_content']
    df['alpha_92'] = df['close_pct_1D'] * df['volume_std_5'] * df['close_std_5'] * df['net_total']
    df['alpha_93'] = df['close_pct_2D'] * df['volume_std_10'] * df['close'].rolling(10).std() * df['net_title']
    df['alpha_94'] = df['volume_ewm_20'] * ((df['close'] - df['close_ma_5']) / (df['close_ma_5'] + 1e-09)) * df['net_content']
    df['alpha_95'] = df['volume_mean_30'] * df['ret_5D'] * df['net_title']
    df['alpha_96'] = df['volume_ewm_10'] * df['ret_3D'] * df['net_content']
    df['alpha_97'] = (df['high'] - df['low']) / (df['open'] + 1e-09) * (df['volume'] / 1000000.0) * df['net_total']
    df['alpha_98'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-09) * df['net_title']
    df['alpha_99'] = df['close_pct_1D'] * (df['close'] > df['close_ma_10']).astype(int) * df['net_content']
    df['alpha_100'] = df['close_pct_2D'] * (df['volume'] > df['volume_ma_20']).astype(int) * df['net_title']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for KLB completed.')
    return df


def apply_alphas_LPB(df):
    df = df.copy()
    print('Applying alphas for LPB...')
    df['cont_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['combined_sent'] = df['cont_sent'] + df['title_sent']

    def rolling_zscore(series, window=20):
        return (series - series.rolling(window).mean()) / series.rolling(window).std()

    def rolling_rank(series, window=20):
        return series.rolling(window).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    df['close_pct_1D_z'] = rolling_zscore(df['close_pct_1D'], 20)
    df['close_pct_2D_z'] = rolling_zscore(df['close_pct_2D'], 20)
    df['avg_price_pct_1D_z'] = rolling_zscore(df['avg_price_pct_1D'], 20)
    df['volume_z'] = rolling_zscore(df['volume'], 20)
    df['volume_ewm_10_z'] = rolling_zscore(df['volume_ewm_10'], 20)
    df['volume_ewm_20_z'] = rolling_zscore(df['volume_ewm_20'], 20)
    df['close_std_5_z'] = rolling_zscore(df['close_std_5'], 20)
    df['avg_price_std_5_z'] = rolling_zscore(df['avg_price_std_5'], 20)
    df['avg_price_std_30_z'] = rolling_zscore(df['avg_price_std_30'], 20)
    df['volume_std_30_z'] = rolling_zscore(df['volume_std_30'], 20)
    df['volume_mean_30_z'] = rolling_zscore(df['volume_mean_30'], 20)
    df['range_pct'] = (df['high'] - df['low']) / df['close']
    df['intraday_ret'] = (df['close'] - df['open']) / df['open']
    df['vol_ratio'] = df['volume'] / df['volume_ewm_20']
    df_filled = df.fillna(0)
    df['alpha_1'] = df_filled['close_pct_1D'] * df_filled['combined_sent']
    df['alpha_2'] = df_filled['close_pct_2D'] * df_filled['cont_sent']
    df['alpha_3'] = df_filled['avg_price_pct_1D'] * df_filled['title_sent']
    df['alpha_4'] = df_filled['close_pct_1D'] * df_filled['cont_sent'] * df_filled['volume_std_30_z']
    df['alpha_5'] = df_filled['close_pct_1D'] * df_filled['title_sent'] * df_filled['close_std_5_z']
    df['alpha_6'] = (df_filled['close_pct_1D'] + df_filled['close_pct_2D']) * df_filled['cont_sent']
    df['alpha_7'] = (df_filled['close_pct_1D'] - df_filled['avg_price_pct_1D']) * df_filled['title_sent']
    df['alpha_8'] = df_filled['close_pct_1D'] * (df_filled['cont_sent'] + 1) * df_filled['volume_z']
    df['alpha_9'] = df_filled['close_pct_2D'] * (df_filled['title_sent'] + 0.5) * df_filled['close_std_5_z']
    df['alpha_10'] = df_filled['avg_price_pct_1D'] * (df_filled['combined_sent'] + 1) * df_filled['vol_ratio']
    df['alpha_11'] = df_filled['close_pct_1D_z'] * df_filled['cont_sent']
    df['alpha_12'] = df_filled['close_pct_2D_z'] * df_filled['title_sent']
    df['alpha_13'] = df_filled['avg_price_pct_1D_z'] * df_filled['combined_sent']
    df['alpha_14'] = df_filled['close_pct_1D_z'] * df_filled['cont_sent'] * df_filled['volume_z']
    df['alpha_15'] = df_filled['close_pct_2D_z'] * df_filled['title_sent'] * df_filled['close_std_5_z']
    df['alpha_16'] = df_filled['close_pct_1D_z'] * (df_filled['cont_sent'] + 1) * df_filled['vol_ratio']
    df['alpha_17'] = df_filled['avg_price_pct_1D_z'] * (df_filled['title_sent'] + 0.5) * df_filled['volume_std_30_z']
    df['alpha_18'] = (df_filled['close_pct_1D_z'] + df_filled['close_pct_2D_z']) * df_filled['combined_sent']
    df['alpha_19'] = (df_filled['close_pct_1D_z'] - df_filled['avg_price_pct_1D_z']) * df_filled['cont_sent']
    df['alpha_20'] = df_filled['close_pct_2D_z'] * df_filled['title_sent'] * df_filled['volume_ewm_10_z']
    df['alpha_21'] = df_filled['vol_ratio'] * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_22'] = (df_filled['volume'] - df_filled['volume_mean_30']) * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_23'] = (df_filled['volume_ewm_10'] - df_filled['volume_ewm_20']) * df_filled['close_pct_1D'] * df_filled['combined_sent']
    df['alpha_24'] = df_filled['volume_std_30'] * df_filled['close_pct_1D_z'] * df_filled['cont_sent']
    df['alpha_25'] = df_filled['volume'] / df_filled['volume_ewm_10'] * df_filled['close_pct_2D'] * df_filled['title_sent']
    df['alpha_26'] = (df_filled['volume_mean_30'] - df_filled['volume_ewm_20']) * df_filled['avg_price_pct_1D'] * df_filled['cont_sent']
    df['alpha_27'] = df_filled['volume_z'] * df_filled['close_pct_1D_z'] * df_filled['combined_sent']
    df['alpha_28'] = df_filled['volume_std_30'] / df_filled['volume_mean_30'] * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_29'] = df_filled['vol_ratio'] * df_filled['close_pct_1D_z'] * df_filled['cont_sent']
    df['alpha_30'] = (df_filled['volume_ewm_10_z'] - df_filled['volume_ewm_20_z']) * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_31'] = df_filled['close_std_5'] * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_32'] = df_filled['avg_price_std_5'] * df_filled['close_pct_2D'] * df_filled['title_sent']
    df['alpha_33'] = df_filled['avg_price_std_30'] * df_filled['avg_price_pct_1D'] * df_filled['combined_sent']
    df['alpha_34'] = df_filled['close_std_5_z'] * df_filled['close_pct_1D_z'] * df_filled['cont_sent']
    df['alpha_35'] = df_filled['avg_price_std_5'] / df_filled['avg_price_std_30'] * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_36'] = (df_filled['close_std_5'] - df_filled['avg_price_std_5']) * df_filled['close_pct_1D_z'] * df_filled['cont_sent']
    df['alpha_37'] = df_filled['volume_std_30_z'] * df_filled['close_std_5'] * df_filled['combined_sent']
    df['alpha_38'] = (df_filled['avg_price_std_5_z'] - df_filled['avg_price_std_30_z']) * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_39'] = df_filled['close_std_5'] * df_filled['vol_ratio'] * df_filled['cont_sent']
    df['alpha_40'] = df_filled['avg_price_std_30_z'] * df_filled['close_pct_2D'] * df_filled['title_sent']
    df['alpha_41'] = (df_filled['high'] - df_filled['low']) * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_42'] = (df_filled['close'] - df_filled['open']) * df_filled['title_sent']
    df['alpha_43'] = df_filled['range_pct'] * df_filled['avg_price_pct_1D'] * df_filled['combined_sent']
    df['alpha_44'] = df_filled['intraday_ret'] * df_filled['close_std_5'] * df_filled['cont_sent']
    df['alpha_45'] = (df_filled['close'] - df_filled['low']) / (df_filled['high'] - df_filled['low'] + 1e-10) * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_46'] = df_filled['range_pct'] * df_filled['volume_z'] * df_filled['cont_sent']
    df['alpha_47'] = df_filled['intraday_ret'] * df_filled['vol_ratio'] * df_filled['title_sent']
    df['alpha_48'] = (df_filled['close'] / df_filled['open'] - 1) * df_filled['avg_price_std_5_z'] * df_filled['combined_sent']
    df['alpha_49'] = (df_filled['high'] - df_filled['close']) * df_filled['close_pct_2D'] * df_filled['cont_sent']
    df['alpha_50'] = (df_filled['close'] - df_filled['low']) * df_filled['volume_ewm_10_z'] * df_filled['title_sent']
    df['alpha_51'] = df_filled['close_std_5'] * df_filled['close_pct_1D_z'] * df_filled['cont_sent']
    df['alpha_52'] = df_filled['avg_price_std_5'] * df_filled['close_pct_2D_z'] * df_filled['title_sent']
    df['alpha_53'] = (df_filled['close_std_5'] + df_filled['avg_price_std_5']) * df_filled['close_pct_1D'] * df_filled['combined_sent']
    df['alpha_54'] = df_filled['volume_std_30'] * df_filled['close_pct_1D_z'] * df_filled['title_sent']
    df['alpha_55'] = df_filled['close_std_5'] / df_filled['avg_price_std_30'] * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_56'] = df_filled['avg_price_std_5'] * df_filled['volume_std_30'] * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_57'] = df_filled['close_std_5_z'] * df_filled['volume_z'] * df_filled['cont_sent']
    df['alpha_58'] = df_filled['avg_price_std_5_z'] * df_filled['vol_ratio'] * df_filled['combined_sent']
    df['alpha_59'] = df_filled['close_std_5'] * df_filled['volume_ewm_10_z'] * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_60'] = (df_filled['avg_price_std_30'] - df_filled['close_std_5']) * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_61'] = df_filled['close_pct_1D'] * (df_filled['cont_sent'] + 2)
    df['alpha_62'] = df_filled['close_pct_2D'] * (df_filled['title_sent'] - 1)
    df['alpha_63'] = df_filled['avg_price_pct_1D'] * (df_filled['combined_sent'] + 3)
    df['alpha_64'] = df_filled['close_std_5'] * (df_filled['cont_sent'] + 1) * df_filled['close_pct_1D_z']
    df['alpha_65'] = df_filled['volume_std_30'] * (df_filled['title_sent'] + 0.5) * df_filled['avg_price_pct_1D']
    df['alpha_66'] = (df_filled['vol_ratio'] - 1) * (df_filled['cont_sent'] + 1) * df_filled['close_pct_1D']
    df['alpha_67'] = df_filled['range_pct'] * (df_filled['title_sent'] + 2) * df_filled['volume_z']
    df['alpha_68'] = df_filled['intraday_ret'] * (df_filled['combined_sent'] + 1.5) * df_filled['close_std_5_z']
    df['alpha_69'] = df_filled['close_pct_1D_z'] * (df_filled['cont_sent'] + 1) + df_filled['close_pct_2D_z'] * (df_filled['title_sent'] + 1)
    df['alpha_70'] = df_filled['avg_price_pct_1D_z'] * (df_filled['combined_sent'] + 2) - df_filled['volume_z'] * (df_filled['title_sent'] + 1)
    df['alpha_71'] = (df_filled['close_pct_1D'] > 0) * df_filled['cont_sent'] * df_filled['volume_std_30']
    df['alpha_72'] = (df_filled['close_pct_1D'] < 0) * df_filled['title_sent'] * df_filled['volume_std_30']
    df['alpha_73'] = (df_filled['volume'] > df_filled['volume_mean_30']) * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_74'] = (df_filled['close_std_5'] > df_filled['avg_price_std_5']) * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_75'] = (df_filled['volume_ewm_10'] > df_filled['volume_ewm_20']) * df_filled['avg_price_pct_1D'] * df_filled['combined_sent']
    df['alpha_76'] = (df_filled['close_pct_1D_z'] > 0) * df_filled['cont_sent'] * df_filled['vol_ratio']
    df['alpha_77'] = (df_filled['close_pct_1D'] * df_filled['volume'] > 0) * df_filled['title_sent']
    df['alpha_78'] = (df_filled['range_pct'] > df_filled['range_pct'].rolling(20).mean()) * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_79'] = ((df_filled['close'] > df_filled['close'].shift(1)) & (df_filled['volume'] > df_filled['volume'].shift(1))) * df_filled['title_sent']
    df['alpha_80'] = ((df_filled['close'] < df_filled['close'].shift(1)) & (df_filled['volume'] < df_filled['volume'].shift(1))) * df_filled['cont_sent']
    df['alpha_81'] = rolling_rank(df['close_pct_1D'], 20) * df_filled['cont_sent']
    df['alpha_82'] = rolling_rank(df['close_pct_2D'], 20) * df_filled['title_sent']
    df['alpha_83'] = rolling_rank(df['avg_price_pct_1D'], 20) * df_filled['combined_sent']
    df['alpha_84'] = rolling_rank(df['volume'], 20) * df_filled['close_pct_1D'] * df_filled['cont_sent']
    df['alpha_85'] = rolling_rank(df['volume_ewm_10'], 20) * df_filled['close_pct_2D'] * df_filled['title_sent']
    df['alpha_86'] = rolling_rank(df['vol_ratio'], 20) * df_filled['avg_price_pct_1D'] * df_filled['cont_sent']
    df['alpha_87'] = rolling_rank(df['close_std_5'], 20) * df_filled['close_pct_1D_z'] * df_filled['combined_sent']
    df['alpha_88'] = rolling_rank(df['avg_price_std_5'], 20) * df_filled['close_pct_1D'] * df_filled['title_sent']
    df['alpha_89'] = rolling_rank(df['avg_price_std_30'], 20) * df_filled['volume_z'] * df_filled['cont_sent']
    df['alpha_90'] = (rolling_rank(df['close_pct_1D'], 20) - rolling_rank(df['close_pct_2D'], 20)) * df_filled['cont_sent']
    df['alpha_91'] = df_filled['close_pct_1D'] * df_filled['close_std_5_z'] * df_filled['vol_ratio'] * df_filled['cont_sent']
    df['alpha_92'] = (df_filled['close_pct_1D'] + df_filled['avg_price_pct_1D']) * df_filled['volume_ewm_10_z'] * df_filled['title_sent']
    df['alpha_93'] = (df_filled['close_pct_2D'] - df_filled['avg_price_pct_1D']) * df_filled['volume_std_30_z'] * df_filled['combined_sent']
    df['alpha_94'] = df_filled['range_pct'] * df_filled['intraday_ret'] * df_filled['cont_sent']
    df['alpha_95'] = (df_filled['close'] - df_filled['low']) / (df_filled['high'] - df_filled['low'] + 1e-10) * df_filled['volume_z'] * df_filled['title_sent']
    df['alpha_96'] = df_filled['close_pct_1D'] * (df_filled['cont_sent'] + df_filled['title_sent']) * df_filled['avg_price_std_5_z']
    df['alpha_97'] = df_filled['vol_ratio'] * (df_filled['close_std_5'] / df_filled['avg_price_std_30']) * df_filled['cont_sent']
    df['alpha_98'] = (df_filled['volume_ewm_20'] - df_filled['volume_ewm_10']) * df_filled['close_pct_1D'] * (df_filled['title_sent'] + 1)
    df['alpha_99'] = df_filled['close_pct_1D'] * df_filled['volume_std_30'] * (df_filled['cont_sent'] > 0)
    df['alpha_100'] = df_filled['close_pct_2D'] * df_filled['volume_ewm_20'] * (df_filled['title_sent'] < 0)
    for col in df.columns:
        if col.startswith('alpha_'):
            df[col] = df[col].fillna(0)
    df.drop(columns=['cont_sent', 'title_sent', 'combined_sent', 'close_pct_1D_z', 'close_pct_2D_z', 'avg_price_pct_1D_z', 'volume_z', 'volume_ewm_10_z', 'volume_ewm_20_z', 'close_std_5_z', 'avg_price_std_5_z', 'avg_price_std_30_z', 'volume_std_30_z', 'volume_mean_30_z', 'range_pct', 'intraday_ret', 'vol_ratio'], inplace=True, errors='ignore')
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for LPB completed.')
    return df


def apply_alphas_MBB(df):
    df = df.copy()
    print('Applying alphas for MBB...')
    df['net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent'] = df['net_title'] + df['net_content']
    df['net_sent_abs'] = df['net_sent'].abs()
    df['intraday_ret'] = df['close'] / df['open'] - 1
    df['range_ratio'] = (df['high'] - df['low']) / df['close']
    df['volume_ratio'] = df['volume'] / df['volume_mean_30'].replace(0, 1)
    df['close_z20'] = (df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std()
    df['volume_z20'] = (df['volume'] - df['volume'].rolling(20).mean()) / df['volume'].rolling(20).std()
    fill_0 = ['close_z20', 'volume_z20']
    for col in fill_0:
        df[col] = df[col].fillna(0)
    df['alpha_1'] = df['close_pct_1D'] * df['net_sent']
    df['alpha_2'] = df['volume_ratio'] * df['net_content']
    df['alpha_3'] = df['avg_price_pct_1D'] * (df['net_title'] + 0.5 * df['net_content'])
    df['alpha_4'] = df['close_pct_2D'] * df['net_title']
    df['alpha_5'] = df['close_std_5'] * df['close_pct_1D'] * df['net_sent']
    df['alpha_6'] = df['volume_ewm_10'] / df['volume_std_30'].replace(0, 1) * df['net_sent']
    df['alpha_7'] = df['avg_price_std_5'] * df['range_ratio'] * df['net_content']
    df['alpha_8'] = (df['close'] - df['close'].shift(1)) / df['close_std_5'].replace(0, 1) * df['net_title']
    df['alpha_9'] = df['volume_ewm_10'] * df['close_pct_1D'] * (df['net_content'] + 1)
    df['alpha_10'] = df['close_z20'] * df['net_sent']
    df['alpha_11'] = df['volume_z20'] * df['net_content']
    df['alpha_12'] = df['avg_price_pct_1D'] * df['close_z20'] * df['net_title']
    df['alpha_13'] = df['close_pct_1D'] * (df['range_ratio'] - df['range_ratio'].rolling(10).mean()).fillna(0) * df['net_sent']
    df['alpha_14'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'].replace(0, 1) * df['net_sent']
    df['alpha_15'] = df['intraday_ret'] * df['net_sent']
    df['alpha_16'] = df['intraday_ret'] * (df['net_content'] + df['net_title'] * 2)
    df['alpha_17'] = df['close_pct_1D'] * df['close_std_5'] * df['net_sent']
    df['alpha_18'] = df['avg_price_std_30'] * df['close_pct_1D'] * (df['net_content'] - df['net_title'])
    df['alpha_19'] = (df['high'] - df['low']) / df['open'] * df['net_sent']
    df['alpha_20'] = df['volume_ewm_20'] / df['volume'].replace(0, 1) * df['net_title']
    df['alpha_21'] = df['close_pct_2D'] * df['net_sent'] * (df['close_std_5'] > df['close_std_5'].rolling(10).mean()).astype(int).fillna(0)
    df['alpha_22'] = (df['close'] - df['close'].shift(5)) / df['close_std_5'].replace(0, 1) * df['net_sent']
    df['alpha_23'] = df['volume_ratio'] * (df['net_content'] + 1) * df['close_pct_1D']
    df['alpha_24'] = df['close_z20'] * df['volume_z20'] * df['net_sent']
    df['alpha_25'] = (df['avg_price_pct_1D'] * df['avg_price_std_5'] * df['net_sent']).fillna(0)
    df['alpha_26'] = df['range_ratio'] * df['volume_z20'] * df['net_title']
    df['alpha_27'] = (df['close'] - df['close'].shift(1)) * df['net_sent'] / df['close'].shift(1).replace(0, 1)
    df['alpha_28'] = df['avg_price_pct_1D'] * (df['net_title'] - df['net_content'])
    df['alpha_29'] = df['volume_ewm_10'] * (df['close_pct_1D'] + df['close_pct_2D']) * df['net_sent']
    df['alpha_30'] = (df['close_pct_1D'] > 0).astype(int) * df['net_sent'] * df['volume_ratio']
    df['alpha_31'] = (df['close'] - df['open']) / df['open'] * df['net_content']
    df['alpha_32'] = df['close_std_5'] * (df['net_sent'] - 1)
    df['alpha_33'] = df['volume_mean_30'] * df['close_pct_1D'] * (df['net_title'] + 1)
    df['alpha_34'] = df['avg_price_std_30'] * df['close_z20'] * df['net_sent']
    df['alpha_35'] = df['volume_std_30'] * df['intraday_ret'] * (df['net_content'] + 1)
    df['alpha_36'] = (df['close'] - df['close'].rolling(10).mean()).fillna(0) / df['close'].rolling(10).std().fillna(1) * df['net_sent']
    df['alpha_37'] = df['volume_ewm_10'] * (df['high'] - df['low']) / df['close'].replace(0, 1) * df['net_sent']
    df['alpha_38'] = df['close_pct_1D'] * df['close_z20'] * df['net_title']
    df['alpha_39'] = (df['volume'] - df['volume'].shift(1)) / df['volume_std_30'].replace(0, 1) * df['net_content']
    df['alpha_40'] = df['avg_price_pct_1D'] * df['range_ratio'] * df['net_sent']
    df['alpha_41'] = df['close_std_5'] * df['volume_ratio'] * (df['net_title'] + 0.5)
    df['alpha_42'] = (df['high'] - df['low']) / (df['high'] + df['low']).replace(0, 1) * df['net_sent']
    df['alpha_43'] = df['volume_ewm_20'] * (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['net_content']
    df['alpha_44'] = df['close_z20'] * (df['net_sent'] > 0).astype(int)
    df['alpha_45'] = df['volume_z20'] * (df['net_sent'] < 0).astype(int)
    df['alpha_46'] = df['intraday_ret'] * (df['net_sent'] + 1) * df['range_ratio']
    df['alpha_47'] = (df['close'] - df['close'].shift(3)) / df['close_std_5'].replace(0, 1) * df['net_sent']
    df['alpha_48'] = df['avg_price_std_5'] * df['volume_z20'] * df['net_title']
    df['alpha_49'] = df['close_pct_2D'] * (df['net_sent'] + 1) * (df['volume'] / df['volume_ewm_10']).fillna(1)
    df['alpha_50'] = df['close_pct_1D'] * df['close_std_5'] * (df['net_content'] + 0.2)
    df['alpha_51'] = (df['range_ratio'] - df['range_ratio'].rolling(5).mean()).fillna(0) * df['net_sent']
    df['alpha_52'] = (df['high'] - df['low']) / df['close'].shift(1).replace(0, 1) * df['net_content']
    df['alpha_53'] = df['volume_mean_30'] * (df['close_pct_1D'] > 0).astype(int) * df['net_title']
    df['alpha_54'] = df['close_z20'] * df['volume_ratio'] * (df['net_sent'] + 1)
    df['alpha_55'] = (df['close'] - df['open']) * df['net_sent']
    df['alpha_56'] = df['avg_price_pct_1D'] * df['close_z20'] * (df['net_content'] + 0.5)
    df['alpha_57'] = df['volume_ewm_10'] * df['intraday_ret'] ** 2 * df['net_sent']
    df['alpha_58'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['net_sent']
    df['alpha_59'] = df['volume_std_30'] * (df['close'] - df['close'].shift(1)) / df['close'].shift(1).replace(0, 1) * df['net_title']
    df['alpha_60'] = df['range_ratio'] * df['volume_z20'] * (df['net_sent'] + 1)
    df['alpha_61'] = (df['close'] - df['close'].rolling(20).min()) / (df['close'].rolling(20).max() - df['close'].rolling(20).min() + 1) * df['net_sent']
    df['alpha_62'] = df['volume_ratio'] * df['intraday_ret'] * df['net_content']
    df['alpha_63'] = df['avg_price_std_5'] * (df['net_sent'] - 1) * df['close_pct_1D']
    df['alpha_64'] = (df['high'] - df['low']) / df['open'].rolling(5).mean().fillna(1) * df['net_sent']
    df['alpha_65'] = df['volume_ewm_20'] * (df['close_pct_1D'] - df['avg_price_pct_1D']) * (df['net_title'] + 1)
    df['alpha_66'] = df['close_z20'] * df['volume_z20'] * (df['net_content'] > 0).astype(int)
    df['alpha_67'] = df['close_pct_1D'] * df['net_sent'] * (df['close_std_5'] / df['close'].rolling(20).std().fillna(1))
    df['alpha_68'] = (df['volume'] - df['volume_ewm_20']) / df['volume_std_30'].replace(0, 1) * df['net_sent']
    df['alpha_69'] = df['avg_price_pct_1D'] * (df['net_title'] + df['net_content']) * df['range_ratio']
    df['alpha_70'] = df['close_pct_2D'] * df['close_z20'] * (df['net_sent'] + 0.5)
    df['alpha_71'] = (df['intraday_ret'] > 0).astype(int) * df['net_sent'] * df['volume_z20']
    df['alpha_72'] = df['volume_mean_30'] * (df['high'] - df['low']) / df['close'].replace(0, 1) * df['net_title']
    df['alpha_73'] = df['close_std_5'] * df['volume_ratio'] * df['net_sent']
    df['alpha_74'] = (df['close'] - df['close'].shift(2)) / df['close_std_5'].replace(0, 1) * df['net_content']
    df['alpha_75'] = df['avg_price_std_30'] * (df['net_sent'] - 1) * df['close_pct_1D']
    df['alpha_76'] = df['volume_ewm_10'] * df['range_ratio'] * (df['net_sent'] + 1)
    df['alpha_77'] = df['close_pct_1D'] * df['close_pct_2D'] * df['net_sent']
    df['alpha_78'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 0.001) * df['net_sent']
    df['alpha_79'] = df['volume_z20'] * (df['net_sent'] + 1) * df['close_pct_1D']
    df['alpha_80'] = df['avg_price_pct_1D'] * (df['range_ratio'] - df['range_ratio'].rolling(20).mean()).fillna(0) * df['net_content']
    df['alpha_81'] = df['volume'] / df['volume_ewm_20'] * df['close_pct_1D'] * df['net_title']
    df['alpha_82'] = df['close_z20'] * (df['net_sent'] + 1) * df['intraday_ret']
    df['alpha_83'] = df['close_std_5'] * (df['volume_ratio'] - 1) * df['net_sent']
    df['alpha_84'] = (df['high'] - df['low']) / df['volume_ewm_10'].replace(0, 1) * df['net_content']
    df['alpha_85'] = df['close_pct_2D'] * df['volume_z20'] * (df['net_title'] + 0.3)
    df['alpha_86'] = df['volume_ewm_20'] * (df['close'] - df['open']) / df['open'].replace(0, 1) * df['net_sent']
    df['alpha_87'] = df['avg_price_std_5'] * df['close_pct_1D'] * (df['net_sent'] - 1.5)
    df['alpha_88'] = (df['close'] - df['close'].rolling(10).mean()).fillna(0) / df['close'].rolling(10).std().fillna(1) * df['net_content']
    df['alpha_89'] = df['volume_ratio'] * (df['net_sent'] + 2) * df['range_ratio']
    df['alpha_90'] = df['intraday_ret'] * df['close_z20'] * (df['net_title'] + 0.5)
    df['alpha_91'] = df['close_std_5'] * (df['net_sent'].abs() > 0).astype(int) * df['close_pct_1D']
    df['alpha_92'] = (df['volume'] - df['volume_ewm_10']) * df['close_pct_1D'] * df['net_sent']
    df['alpha_93'] = df['avg_price_pct_1D'] * (df['net_sent'] + 1) * (df['high'] - df['low']) / df['close'].replace(0, 1)
    df['alpha_94'] = df['close_pct_1D'] * df['close_std_5'] * (df['volume_z20'] + 1) * df['net_content']
    df['alpha_95'] = (df['close'] - df['close'].shift(2)) / df['close_std_5'].replace(0, 1) * (df['net_title'] + 0.5)
    df['alpha_96'] = df['range_ratio'] * df['volume_ewm_10'] * (df['net_sent'] - 0.5)
    df['alpha_97'] = df['volume'] / df['volume_mean_30'] * df['close_pct_1D'] ** 2 * df['net_sent']
    df['alpha_98'] = df['close_z20'] * (df['net_sent'] + 2) * df['range_ratio']
    df['alpha_99'] = df['intraday_ret'] * df['volume_z20'] * (df['net_content'] > 0).astype(int)
    df['alpha_100'] = df['close_pct_1D'] * df['avg_price_std_5'] * (df['net_sent'] + 0.1)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for MBB completed.')
    return df


def apply_alphas_MSB(df):
    df = df.copy()
    print('Applying alphas for MSB...')
    df = df.fillna(0)
    net_title_sent = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    net_content_sent = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    def zscore(x):
        return (x - x.mean()) / x.std()

    def rank_pct(x):
        return x.rank(pct=True)
    df['alpha_1'] = df['close_pct_1D'] * df['close_std_5'] * net_title_sent
    df['alpha_2'] = (df['volume'] / df['volume_mean_30'] - 1) * net_content_sent
    df['alpha_3'] = (df['close_pct_1D'] - df['close_pct_2D']) * net_title_sent
    df['alpha_4'] = df['volume'] / df['volume_ewm_10'] * net_content_sent * df['avg_price_std_5']
    df['alpha_5'] = -df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] + 0.5)
    df['alpha_6'] = -df['close_pct_1D'] * (net_title_sent > 0).astype(int)
    df['alpha_7'] = (df['volume'] > df['volume_mean_30'] * 1.5).astype(int) * net_content_sent
    df['alpha_8'] = df['close_pct_1D'] * (net_title_sent == 0).astype(int)
    df['alpha_9'] = df['close_std_5'] * net_title_sent
    df['alpha_10'] = df['volume'].pct_change() * net_content_sent
    df['alpha_11'] = df['close_pct_1D'] / (df['close_std_5'] + 0.001) * net_title_sent
    df['alpha_12'] = (df['volume'] - df['volume_ewm_10']) / df['volume_std_30'] * net_title_sent
    df['alpha_13'] = (df['close_pct_1D'] - df['close_pct_1D'].shift(1)) * net_content_sent
    df['alpha_14'] = (df['high'] - df['low']) / df['close'] * net_title_sent
    df['alpha_15'] = df['volume'] / df['volume_ewm_20'] + net_content_sent
    df['alpha_16'] = df['close_std_5'].diff() * net_title_sent
    df['alpha_17'] = df['close'] * (1 + 0.1 * net_title_sent)
    df['alpha_18'] = df['title_sent_pos_disc'].rolling(5).sum() * df['close_pct_1D']
    df['alpha_19'] = zscore(df['close_pct_1D']) * net_content_sent
    df['alpha_20'] = rank_pct(df['volume']) * net_content_sent
    df['alpha_21'] = -df['close_pct_1D'] * (df['title_sent_neg_disc'] < 0).astype(int)
    df['alpha_22'] = (df['avg_price_pct_1D'] - df['avg_price_pct_1D'].shift(1)) * net_title_sent
    df['alpha_23'] = (df['avg_price_std_30'] > df['avg_price_std_30'].rolling(10).mean()) * net_content_sent
    df['alpha_24'] = (df['volume'] - df['volume'].shift(1)) / df['volume_mean_30'] * net_title_sent
    df['alpha_25'] = df['close'] / df['avg_price_std_30'] * (1 + 0.2 * net_content_sent)
    df['alpha_26'] = zscore(df['close']) * net_content_sent
    df['alpha_27'] = df['close_pct_1D'] * (df['volume'] / df['volume_mean_30']) * (df['title_sent_pos_disc'] > 0).astype(int)
    df['alpha_28'] = df['close_pct_2D'] * net_title_sent
    df['alpha_29'] = df['volume_std_30'].diff() * net_content_sent
    df['alpha_30'] = df['close_pct_1D'].shift(-1) * (df['content_sent_neg_disc'] < 0).astype(int)
    df['alpha_31'] = -df['close_std_5'].pct_change() * net_title_sent
    df['alpha_32'] = (df['close'] - df['open']) / df['avg_price_std_30'] * net_content_sent
    df['alpha_33'] = rank_pct(df['volume']) * net_title_sent
    df['alpha_34'] = zscore(df['volume'] / df['volume_mean_30']) * net_content_sent
    df['alpha_35'] = df['close_pct_1D'] / df['close_std_5'].add(0.01) + 0.1 * net_title_sent
    df['alpha_36'] = (df['volume'] / df['volume_ewm_20'] - 1) * net_content_sent
    df['alpha_37'] = df['close_pct_1D'] * (net_title_sent >= 0).astype(int)
    df['alpha_38'] = (df['high'] - df['low']) / df['close'].rolling(10).mean() * net_title_sent
    df['alpha_39'] = (df['close'] - df['open']) / df['open'] * net_content_sent
    df['alpha_40'] = (df['volume_mean_30'] - df['volume_ewm_20']) * net_title_sent
    df['alpha_41'] = df['avg_price_std_5'] * df['close_pct_1D'].abs() * net_content_sent.replace(0, 1)
    df['alpha_42'] = df['close_pct_1D'].rank(pct=True) * net_title_sent
    df['alpha_43'] = (df['volume'] > 2 * df['volume_mean_30']).astype(int) * df['close_pct_1D'] * net_content_sent
    df['alpha_44'] = zscore(df['volume_std_30']) * net_title_sent
    df['alpha_45'] = df['close_pct_1D'].ewm(span=5).mean() * net_content_sent
    df['alpha_46'] = 1 / (df['close_std_5'] + 0.001) * net_title_sent
    df['alpha_47'] = df['close_pct_1D'] * df['content_sent_neg_disc'].shift(1)
    df['alpha_48'] = df['volume'] / df['volume_std_30'] * net_content_sent
    df['alpha_49'] = df['avg_price_std_5'].diff() * net_title_sent
    df['alpha_50'] = df['close_pct_1D'] * (net_content_sent != 0).astype(int)
    df['alpha_51'] = df['volume'] / df['volume_std_30'] + net_title_sent * 0.5
    df['alpha_52'] = rank_pct(df['close_pct_1D']) * rank_pct(df['close_std_5']) * (net_title_sent != 0).astype(int)
    df['alpha_53'] = zscore(df['avg_price_std_30']) * net_content_sent
    df['alpha_54'] = (df['close_pct_1D'] > 0.02).astype(int) * net_title_sent
    df['alpha_55'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * net_content_sent
    df['alpha_56'] = df['close_pct_1D'].shift(-1) * df['content_sent_neg_disc']
    df['alpha_57'] = df['avg_price_std_30'] / df['avg_price_std_5'] * net_title_sent
    df['alpha_58'] = df['volume_ewm_10'] / df['volume_mean_30'] * net_content_sent
    df['alpha_59'] = pd.qcut(df['close_pct_1D'], 5, labels=False) * net_content_sent
    df['alpha_60'] = (df['close_pct_1D'] > 0).astype(int) * net_title_sent
    df['alpha_61'] = net_content_sent * df['close_std_5'].pct_change()
    df['alpha_62'] = (df['volume'] - df['volume_ewm_10']) * net_title_sent
    df['alpha_63'] = -(df['volume'] / df['volume_ewm_20'] - 1) * net_content_sent
    df['alpha_64'] = df['volume'].rolling(10).rank().iloc[-1] * net_title_sent
    df['alpha_65'] = rank_pct(df['close_pct_2D']) * net_content_sent
    df['alpha_66'] = (df['high'] - df['low']) / df['close'] * net_title_sent
    df['alpha_67'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean()) / df['close_std_5'] * net_content_sent
    df['alpha_68'] = df['volume_mean_30'] / df['volume_ewm_20'] + net_title_sent
    df['alpha_69'] = df['close_std_5'] * (net_content_sent + net_title_sent) / 2
    df['alpha_70'] = df['close_pct_1D'] * df['content_sent_pos_disc'].shift(1)
    df['alpha_71'] = df['volume'] * df['close_pct_1D'] * net_content_sent
    df['alpha_72'] = zscore(df['high'] - df['low']) * net_title_sent
    df['alpha_73'] = df['close_pct_1D'].shift(-1) * df['title_sent_pos_disc']
    df['alpha_74'] = rank_pct(df['close_std_5']) * net_content_sent
    df['alpha_75'] = 1 / (df['volume_std_30'] + 0.001) * net_title_sent
    df['alpha_76'] = (df['volume'].diff() > 0).astype(int) * net_content_sent
    df['alpha_77'] = df['close_pct_1D'] * (1 + 0.5 * net_title_sent)
    df['alpha_78'] = (df['volume'].diff() > 0).astype(int) * (df['close'].diff() > 0).astype(int) * net_title_sent
    df['alpha_79'] = (df['close'] - df['open']) / df['avg_price_std_5'] * net_content_sent
    df['alpha_80'] = df['close_pct_1D'].shift(-1) * (net_content_sent != 0).astype(int)
    df['alpha_81'] = df['volume'].diff(2) / df['volume_std_30'] * net_title_sent
    df['alpha_82'] = (df['avg_price_std_30'] > df['avg_price_std_30'].shift(1) * 1.1).astype(int) * net_content_sent
    df['alpha_83'] = zscore(df['volume_ewm_10'] / df['volume_ewm_20']) * net_title_sent
    df['alpha_84'] = (df['volume'] - df['volume'].shift(2)) * net_content_sent
    df['alpha_85'] = df['close_pct_1D'] * net_title_sent ** 2
    df['alpha_86'] = df['volume'].rolling(5).max() * net_content_sent
    df['alpha_87'] = df['volume_std_30'] / df['volume_mean_30'] * net_title_sent
    df['alpha_88'] = net_content_sent * (df['close'] - df['open']) / df['open']
    df['alpha_89'] = df['close_pct_2D'] * (df['content_sent_neg_disc'] != 0).astype(int)
    df['alpha_90'] = (df['volume'] / df['volume_ewm_20'] - 1) * net_title_sent
    df['alpha_91'] = df['close_pct_1D'].rolling(5).min() * net_content_sent
    df['alpha_92'] = df['close_pct_1D'] * (1 + df['title_sent_pos_disc'])
    df['alpha_93'] = df['title_sent_neg_disc'].rolling(10).apply(lambda x: -x.iloc[-1] if x.iloc[-1] != 0 else 0) * df['close_pct_1D']
    df['alpha_94'] = df['close_pct_1D'] * df['content_sent_pos_disc'] - df['close_pct_1D'] * -df['content_sent_neg_disc']
    df['alpha_95'] = df['close_std_5'] * net_title_sent ** 2
    df['alpha_96'] = df['close_pct_1D'].rank(pct=True) * net_content_sent
    df['alpha_97'] = df['volume'].pct_change() * net_title_sent
    df['alpha_98'] = (df['close_pct_1D'] - df['close_pct_2D']) * net_content_sent
    df['alpha_99'] = df['close_std_5'] * (net_title_sent != 0).astype(int)
    df['alpha_100'] = rank_pct(df['volume']) * (net_content_sent + net_title_sent)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for MSB completed.')
    return df


def apply_alphas_NAB(df):
    df = df.copy()
    print('Applying alphas for NAB...')
    df['close'] = df['close'].astype(float)
    df['high'] = df['high'].astype(float)
    df['low'] = df['low'].astype(float)
    df['open'] = df['open'].astype(float)
    df['volume'] = df['volume'].astype(float)
    df['close_ma_5'] = df['close'].rolling(5).mean()
    df['close_ma_10'] = df['close'].rolling(10).mean()
    df['volume_ma_5'] = df['volume'].rolling(5).mean()
    df['volume_ma_10'] = df['volume'].rolling(10).mean()
    df['close_rank_20'] = df['close'].rolling(20).apply(lambda x: x.rank(pct=True).iloc[-1])
    df['volume_rank_20'] = df['volume'].rolling(20).apply(lambda x: x.rank(pct=True).iloc[-1])
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent'] = df['net_title_sent'] + df['net_content_sent']
    df['any_sent_pos'] = (df['title_sent_pos_disc'] + df['content_sent_pos_disc'] > 0).astype(float)
    df['any_sent_neg'] = (df['title_sent_neg_disc'] + df['content_sent_neg_disc'] < 0).astype(float)
    df['abs_net_sent'] = np.abs(df['net_sent'])
    eps = 1e-08
    df['alpha_1'] = df['close_pct_1D'] * df['net_title_sent']
    df['alpha_2'] = df['close_pct_1D'] * df['net_content_sent']
    df['alpha_3'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['any_sent_pos']
    df['alpha_4'] = -(df['close_pct_1D'] + df['close_pct_2D']) * df['any_sent_neg']
    df['alpha_5'] = df['close_std_5'] * df['net_title_sent']
    df['alpha_6'] = df['avg_price_std_5'] * df['net_content_sent']
    df['alpha_7'] = df['volume_std_30'] * df['close_pct_1D'] * df['title_sent_pos_disc']
    df['alpha_8'] = df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) * df['content_sent_pos_disc']
    df['alpha_9'] = (df['close'] - df['open']) * df['title_sent_neg_disc']
    df['alpha_10'] = (df['high'] - df['low']) * df['content_sent_pos_disc']
    df['alpha_11'] = df['close_pct_1D'] * (df['net_title_sent'] != 0).astype(float)
    df['alpha_12'] = df['close_pct_2D'] * (df['net_content_sent'] != 0).astype(float)
    df['alpha_13'] = df['close_std_5'] / (df['close'] + eps) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_14'] = df['volume_std_30'] / (df['volume'] + eps) * df['title_sent_neg_disc']
    df['alpha_15'] = df['close_pct_1D'] * df['title_sent_pos_disc'] - df['close_pct_1D'] * df['title_sent_neg_disc']
    df['alpha_16'] = df['close_std_5'] * df['close_pct_1D'] * df['title_sent_pos_disc']
    df['alpha_17'] = df['avg_price_std_30'] * df['close_pct_2D'] * df['title_sent_neg_disc']
    df['alpha_18'] = df['volume_mean_30'] * df['close_pct_1D'] * df['content_sent_pos_disc']
    df['alpha_19'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['content_sent_neg_disc']
    df['alpha_20'] = np.where(df['any_sent_pos'] > 0, df['close_pct_1D'], 0)
    df['alpha_21'] = np.where(df['any_sent_neg'] > 0, -df['close_pct_1D'], 0)
    df['alpha_22'] = df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_23'] = df['close_pct_1D'] * (1 + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_24'] = df['close_std_5'] * df['any_sent_pos'] / (1 + df['volume_std_30'])
    df['alpha_25'] = df['close_pct_1D'] * df['close_std_5'] * df['title_sent_pos_disc'] * (df['volume_ewm_10'] / (df['volume_ewm_20'] + eps))
    df['alpha_26'] = df['close_std_5'] * (df['net_title_sent'] + df['net_content_sent'])
    df['alpha_27'] = (df['close'] - df['close_ma_5']) * df['net_title_sent']
    df['alpha_28'] = (df['close'] - df['close_ma_10']) * df['net_content_sent']
    df['alpha_29'] = (df['volume'] - df['volume_ma_5']) * df['title_sent_pos_disc']
    df['alpha_30'] = (df['volume'] - df['volume_ma_10']) * df['content_sent_neg_disc']
    df['alpha_31'] = df['close_pct_1D'].rolling(5).mean() * df['net_title_sent']
    df['alpha_32'] = df['close_pct_2D'].rolling(5).std() * df['net_content_sent']
    df['alpha_33'] = (df['high'] - df['low']) / (df['close'] + eps) * df['title_sent_pos_disc']
    df['alpha_34'] = (df['close'] - df['open']) / (df['high'] - df['low'] + eps) * df['content_sent_neg_disc']
    df['alpha_35'] = df['volume_rank_20'] * df['close_pct_1D'] * df['net_sent']
    df['alpha_36'] = df['close_rank_20'] * df['close_pct_1D'] * df['abs_net_sent']
    df['alpha_37'] = (df['close_rank_20'] - 0.5) * df['net_title_sent']
    df['alpha_38'] = (df['volume_rank_20'] - 0.5) * df['net_content_sent']
    df['alpha_39'] = df['close_pct_1D'] * np.sign(df['net_sent']) * (df['net_sent'] != 0).astype(float)
    df['alpha_40'] = df['close_std_5'] * np.sign(df['net_sent']) * df['abs_net_sent']
    df['alpha_41'] = df['avg_price_std_30'] * df['any_sent_pos'] * np.sign(df['close_pct_1D'])
    df['alpha_42'] = -df['avg_price_std_30'] * df['any_sent_neg'] * np.sign(df['close_pct_1D'])
    df['alpha_43'] = df['volume_ewm_10'] / (df['volume_mean_30'] + eps) * df['net_title_sent']
    df['alpha_44'] = df['volume_ewm_20'] / (df['volume_mean_30'] + eps) * df['net_content_sent']
    df['alpha_45'] = (df['close'] - df['open']) * (df['volume'] / (df['volume_ma_5'] + eps)) * df['content_sent_pos_disc']
    df['alpha_46'] = (df['close'] - df['open']) * (df['volume'] / (df['volume_ma_10'] + eps)) * df['title_sent_neg_disc']
    df['alpha_47'] = df['close_pct_1D'] * df['close_std_5'] * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * df['net_sent']
    df['alpha_48'] = (df['close_pct_1D'] + df['avg_price_pct_1D']) * df['net_title_sent']
    df['alpha_49'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['net_content_sent']
    df['alpha_50'] = (df['high'] / (df['low'] + eps) - 1) * df['title_sent_pos_disc']
    df['alpha_51'] = (df['open'] / (df['close'] + eps) - 1) * df['content_sent_neg_disc']
    df['alpha_52'] = np.where(df['title_sent_pos_disc'] > 0, df['close_std_5'], 0)
    df['alpha_53'] = np.where(df['content_sent_neg_disc'] < 0, -df['avg_price_std_5'], 0)
    df['alpha_54'] = df['close_pct_1D'] * (1 + df['abs_net_sent'])
    df['alpha_55'] = df['close_pct_2D'] * (1 + df['abs_net_sent'])
    df['alpha_56'] = (df['close'] - df['close_ma_5']) * (df['volume'] / (df['volume_ma_5'] + eps)) * df['net_content_sent']
    df['alpha_57'] = (df['close'] - df['close_ma_10']) * (df['volume'] / (df['volume_ma_10'] + eps)) * df['net_title_sent']
    df['alpha_58'] = df['volume_std_30'] / (df['volume_mean_30'] + eps) * df['close_std_5'] * df['any_sent_pos']
    df['alpha_59'] = df['volume_std_30'] / (df['volume_mean_30'] + eps) * df['close_std_5'] * df['any_sent_neg']
    df['alpha_60'] = df['close_std_5'] / (df['avg_price_std_30'] + eps) * df['net_sent']
    df['alpha_61'] = df['close_pct_1D'] ** 2 * np.sign(df['close_pct_1D']) * df['net_title_sent']
    df['alpha_62'] = df['close_pct_2D'] ** 2 * np.sign(df['close_pct_2D']) * df['net_content_sent']
    df['alpha_63'] = (df['close'] - df['low']) / (df['high'] - df['low'] + eps) * df['title_sent_pos_disc']
    df['alpha_64'] = (df['high'] - df['close']) / (df['high'] - df['low'] + eps) * df['content_sent_neg_disc']
    df['alpha_65'] = df['volume'] / (df['volume_ewm_10'] + eps) * df['close_pct_1D'] * df['any_sent_pos']
    df['alpha_66'] = df['volume'] / (df['volume_ewm_20'] + eps) * df['close_pct_1D'] * df['any_sent_neg']
    df['alpha_67'] = df['close_std_5'].rank(pct=True) * df['net_title_sent']
    df['alpha_68'] = df['volume_std_30'].rank(pct=True) * df['net_content_sent']
    df['alpha_69'] = np.where((df['net_title_sent'] != 0) & (df['net_content_sent'] != 0), df['close_pct_1D'], 0)
    df['alpha_70'] = np.where((df['net_title_sent'] != 0) | (df['net_content_sent'] != 0), df['close_std_5'], 0)
    df['alpha_71'] = df['close_pct_1D'] * df['volume'] / (df['volume_ma_5'] + eps) * df['net_sent']
    df['alpha_72'] = df['close_pct_2D'] * df['volume'] / (df['volume_ma_10'] + eps) * df['net_sent']
    df['alpha_73'] = (df['high'] - df['low']) * (df['volume'] / (df['volume_mean_30'] + eps)) * df['title_sent_pos_disc']
    df['alpha_74'] = (df['close'] - df['open']) * (df['volume'] / (df['volume_ma_5'] + eps)) * df['content_sent_neg_disc']
    df['alpha_75'] = df['close_std_5'] * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * df['any_sent_pos']
    df['alpha_76'] = df['avg_price_std_5'] * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * df['any_sent_neg']
    df['alpha_77'] = df['close_pct_1D'].rolling(3).mean() * df['net_title_sent']
    df['alpha_78'] = df['close_pct_1D'].rolling(3).std() * df['net_content_sent']
    df['alpha_79'] = (df['close_ma_5'] - df['close_ma_10']) * df['net_title_sent']
    df['alpha_80'] = (df['volume_ma_5'] - df['volume_ma_10']) * df['net_content_sent']
    df['alpha_81'] = (df['close_ma_5'] / (df['close_ma_10'] + eps) - 1) * df['title_sent_pos_disc']
    df['alpha_82'] = (df['volume_ma_5'] / (df['volume_ma_10'] + eps) - 1) * df['content_sent_neg_disc']
    df['alpha_83'] = df['close_pct_1D'] * (df['close_std_5'] / (df['avg_price_std_30'] + eps)) * df['net_sent']
    df['alpha_84'] = df['close_pct_2D'] * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * df['abs_net_sent']
    df['alpha_85'] = (df['close'] - df['close_ma_5']) * (df['volume'] / (df['volume_ma_5'] + eps)) * df['any_sent_pos']
    df['alpha_86'] = (df['close'] - df['close_ma_10']) * (df['volume'] / (df['volume_ma_10'] + eps)) * df['any_sent_neg']
    df['alpha_87'] = np.where(df['net_sent'] > 0, df['close_std_5'] * df['close_pct_1D'], 0)
    df['alpha_88'] = np.where(df['net_sent'] < 0, -df['close_std_5'] * df['close_pct_1D'], 0)
    df['alpha_89'] = (df['volume_ewm_10'] - df['volume_ewm_20']) / (df['volume_mean_30'] + eps) * df['net_sent']
    df['alpha_90'] = (df['close_pct_1D'] + df['avg_price_pct_1D']) * (df['volume'] / (df['volume_ma_5'] + eps)) * df['net_title_sent']
    df['alpha_91'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * (df['volume'] / (df['volume_ma_10'] + eps)) * df['net_content_sent']
    df['alpha_92'] = (df['high'] - df['low']) / (df['close'] + eps) * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * df['any_sent_pos']
    df['alpha_93'] = (df['close'] - df['open']) / (df['close'] + eps) * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * df['any_sent_neg']
    df['alpha_94'] = df['close_std_5'].rolling(5).mean() / (df['close_std_5'].rolling(10).mean() + eps) * df['net_title_sent']
    df['alpha_95'] = df['volume_std_30'].rolling(5).mean() / (df['volume_std_30'].rolling(10).mean() + eps) * df['net_content_sent']
    df['alpha_96'] = df['close_pct_1D'] * (df['volume'] / (df['volume_ma_5'] + eps) - 1) * df['net_sent']
    df['alpha_97'] = df['close_pct_2D'] * (df['close'] / (df['close_ma_5'] + eps) - 1) * df['any_sent_pos']
    df['alpha_98'] = df['close_rank_20'] * (df['volume_rank_20'] - 0.5) * df['net_sent']
    df['alpha_99'] = (df['close_pct_1D'] > 0).astype(float) * df['close_std_5'] * df['any_sent_pos'] - (df['close_pct_1D'] < 0).astype(float) * df['close_std_5'] * df['any_sent_neg']
    df['alpha_100'] = df['close_pct_1D'] * (1 + df['volume_ewm_10'] / (df['volume_ewm_20'] + eps)) * df['abs_net_sent']
    for col in [c for c in df.columns if c.startswith('alpha_')]:
        df[col].fillna(0, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for NAB completed.')
    return df


def apply_alphas_OCB(df):
    df = df.copy()
    print('Applying alphas for OCB...')
    df['sent_title_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['sent_content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['sent_total_net'] = df['sent_title_net'] + df['sent_content_net']
    eps = 1e-08
    df['alpha_1'] = df['close_pct_1D'] * (1 + df['sent_total_net'])
    df['alpha_2'] = df['close_pct_2D'] * (1 + df['sent_title_net'])
    df['alpha_3'] = df['avg_price_pct_1D'] * (1 + df['sent_content_net'])
    df['alpha_4'] = df['close_pct_1D'] * (df['volume_mean_30'] / (df['volume'] + eps))
    df['alpha_5'] = df['close_pct_1D'] * (df['volume_ewm_10'] / (df['volume_ewm_20'] + eps))
    df['alpha_6'] = df['close_pct_1D'] * (df['close'] / df['close'].rolling(20, min_periods=1).mean())
    df['alpha_7'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(10, min_periods=1).mean()) * df['sent_total_net']
    df['alpha_8'] = df['close_pct_1D'] * (df['close_std_5'] / (df['close_std_5'].rolling(20, min_periods=1).mean() + eps))
    df['alpha_9'] = df['sent_total_net'] * (df['close_pct_1D'] > 0).astype(float)
    df['alpha_10'] = df['sent_title_net'] * (df['close_pct_2D'] > 0).astype(float)
    df['alpha_11'] = df['avg_price_pct_1D'] * df['sent_total_net']
    df['alpha_12'] = df['close_pct_1D'] * (df['sent_content_net'] + 1)
    df['alpha_13'] = df['volume'] / (df['volume_mean_30'] + eps) * df['sent_total_net']
    df['alpha_14'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['sent_content_net']
    df['alpha_15'] = (df['volume'] - df['volume'].rolling(5, min_periods=1).mean()) / (df['volume'].rolling(5, min_periods=1).std() + eps) * df['sent_title_net']
    df['alpha_16'] = df['volume'] * df['close_pct_1D'] * df['sent_total_net']
    df['alpha_17'] = df['volume_std_30'] / (df['volume_mean_30'] + eps) * df['sent_content_net']
    df['alpha_18'] = (df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1) * df['sent_total_net']
    df['alpha_19'] = (df['volume'] / (df['volume_mean_30'] + eps) - 1) * df['close_pct_1D'] * df['sent_title_net']
    df['alpha_20'] = (df['volume_mean_30'] - df['volume']) * df['sent_content_net']
    df['alpha_21'] = df['close_std_5'] * df['sent_total_net']
    df['alpha_22'] = df['avg_price_std_5'] * df['sent_content_net']
    df['alpha_23'] = df['close_std_5'] / (df['avg_price_std_30'] + eps) * df['sent_title_net']
    df['alpha_24'] = (df['close_std_5'] - df['close_std_5'].rolling(10, min_periods=1).mean()) * df['sent_total_net']
    df['alpha_25'] = (df['avg_price_std_5'] - df['avg_price_std_30']) * df['sent_content_net']
    df['alpha_26'] = (df['high'] - df['low']) * df['sent_total_net']
    df['alpha_27'] = (df['close'] - df['open']) * df['sent_title_net']
    df['alpha_28'] = (df['close'] - df['open']) / (df['high'] - df['low'] + eps) * df['sent_content_net']
    df['alpha_29'] = (df['high'] - df['close']) / (df['high'] - df['low'] + eps) * df['sent_total_net']
    df['alpha_30'] = (df['close'] - df['low']) / (df['high'] - df['low'] + eps) * df['sent_title_net']
    df['alpha_31'] = (df['high'] - df['low']) / (df['close'] + eps) * df['sent_content_net']
    df['alpha_32'] = (df['open'] - df['close']) * df['sent_total_net']
    df['alpha_33'] = df['sent_total_net']
    df['alpha_34'] = df['sent_title_net']
    df['alpha_35'] = df['sent_content_net']
    df['alpha_36'] = df['sent_total_net'] * df['close_pct_1D'].rolling(3, min_periods=1).mean()
    df['alpha_37'] = df['sent_title_net'] * (df['volume_ewm_10'] - df['volume_ewm_20'])
    df['alpha_38'] = df['sent_content_net'] * (df['close'] - df['close'].rolling(20, min_periods=1).mean())
    df['alpha_39'] = df['sent_title_net'] * df['close_std_5']
    df['alpha_40'] = df['sent_total_net'] * (1 / (df['volume'] + eps))
    df['alpha_41'] = df['close_pct_1D'] + df['sent_total_net']
    df['alpha_42'] = df['close_pct_2D'] + df['sent_title_net']
    df['alpha_43'] = df['avg_price_pct_1D'] + df['sent_content_net']
    df['alpha_44'] = df['volume'] * (1 + df['sent_total_net'])
    df['alpha_45'] = df['volume_ewm_10'] * (1 + df['sent_content_net'])
    df['alpha_46'] = df['close_pct_1D'] * df['close_std_5'] * df['sent_total_net']
    df['alpha_47'] = df['volume'] / (df['volume_mean_30'] + eps) * df['close_pct_1D'] * df['sent_title_net']
    df['alpha_48'] = df['close_pct_1D'].rolling(10, min_periods=1).rank(pct=True) * df['sent_total_net']
    df['alpha_49'] = df['volume'].rolling(10, min_periods=1).rank(pct=True) * df['sent_content_net']
    df['alpha_50'] = df['close_std_5'].rolling(10, min_periods=1).rank(pct=True) * df['sent_title_net']
    df['alpha_51'] = (df['close'] - df['open']) / (df['high'] - df['low'] + eps) * df['sent_total_net']
    df['alpha_52'] = (df['high'] - df['low']) / (df['close'] + eps) * df['sent_title_net']
    df['alpha_53'] = df['volume_std_30'] / (df['volume_mean_30'] + eps) * df['sent_content_net']
    df['alpha_54'] = (df['volume'] - df['volume_ewm_20']) * df['sent_total_net']
    df['alpha_55'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['sent_content_net']
    df['alpha_56'] = df['close_pct_1D'] * (df['volume'] > df['volume_mean_30']).astype(float) * df['sent_title_net']
    df['alpha_57'] = df['close_pct_1D'] * (df['close_std_5'] > df['avg_price_std_5']).astype(float) * df['sent_total_net']
    df['alpha_58'] = df['close_std_5'] * df['volume'] * df['sent_total_net']
    df['alpha_59'] = (df['high'] - df['low']) * df['volume'] * df['sent_content_net']
    df['alpha_60'] = (df['high'] - df['low']) / (df['avg_price_std_30'] + eps) * df['sent_title_net']
    df['alpha_61'] = (df['close'] - df['close'].rolling(30, min_periods=1).mean()) / (df['close'].rolling(30, min_periods=1).std() + eps) * df['sent_total_net']
    df['alpha_62'] = (df['volume'] - df['volume'].rolling(30, min_periods=1).mean()) / (df['volume'].rolling(30, min_periods=1).std() + eps) * df['sent_content_net']
    df['alpha_63'] = (df['volume_ewm_10'] - df['volume_ewm_10'].rolling(20, min_periods=1).mean()) / (df['volume_ewm_10'].rolling(20, min_periods=1).std() + eps) * df['sent_title_net']
    df['alpha_64'] = df['close_pct_1D'] * ((df['close_std_5'] - df['close_std_5'].rolling(20, min_periods=1).mean()) / (df['close_std_5'].rolling(20, min_periods=1).std() + eps)) * df['sent_total_net']
    df['alpha_65'] = (df['high'] - df['low'] - (df['high'] - df['low']).rolling(20, min_periods=1).mean()) / ((df['high'] - df['low']).rolling(20, min_periods=1).std() + eps) * df['sent_title_net']
    df['alpha_66'] = (df['close'] - df['open'] - (df['close'] - df['open']).rolling(10, min_periods=1).mean()) / ((df['close'] - df['open']).rolling(10, min_periods=1).std() + eps) * df['sent_content_net']
    df['alpha_67'] = (df['volume'] / (df['volume_mean_30'] + eps)) ** 2 * df['sent_total_net']
    df['alpha_68'] = (df['close_std_5'] / (df['avg_price_std_30'] + eps)) ** 2 * df['sent_content_net']
    df['alpha_69'] = -df['close_pct_1D'] * (df['sent_total_net'] < 0).astype(float)
    df['alpha_70'] = df['close_pct_1D'] * (df['sent_total_net'] > 0).astype(float)
    df['alpha_71'] = (df['content_sent_pos_disc'] - df['title_sent_neg_disc']) * df['close_pct_1D']
    df['alpha_72'] = (df['title_sent_pos_disc'] - df['content_sent_neg_disc']) * df['close_pct_2D']
    df['alpha_73'] = (df['title_sent_pos_disc'] + df['content_sent_pos_disc'] - (df['title_sent_neg_disc'].abs() + df['content_sent_neg_disc'].abs())) * df['volume']
    df['alpha_74'] = np.where(df['sent_total_net'] > 0, df['volume_ewm_10'] - df['volume_ewm_20'], df['volume_ewm_20'] - df['volume_ewm_10'])
    df['alpha_75'] = (df['close'] - df['open']) * df['sent_total_net'] * df['volume'] / (df['volume_mean_30'] + eps)
    df['alpha_76'] = (df['close_pct_1D'] + df['close_pct_2D']) / 2 * df['sent_total_net']
    df['alpha_77'] = (df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1) * df['close_pct_1D'] * df['sent_content_net']
    df['alpha_78'] = (df['high'] - df['low']) / (df['avg_price_std_5'] + eps) * df['sent_title_net']
    df['alpha_79'] = (df['close'] - df['open']) / (df['close_std_5'] + eps) * df['sent_content_net']
    df['alpha_80'] = (df['volume'] - df['volume_ewm_10']) * (df['close'] - df['open']) * df['sent_total_net']
    df['alpha_81'] = df['close_pct_1D'].rolling(3, min_periods=1).mean() * (1 + df['sent_total_net'])
    df['alpha_82'] = df['volume'].rolling(10, min_periods=1).mean() * df['sent_total_net']
    df['alpha_83'] = (df['high'] - df['low']).rolling(5, min_periods=1).mean() * df['sent_content_net']
    df['alpha_84'] = df['volume_ewm_10'].rolling(10, min_periods=1).mean() * df['sent_title_net']
    df['alpha_85'] = df['close_std_5'].rolling(20, min_periods=1).mean() * df['sent_total_net']
    df['alpha_86'] = (df['close_pct_1D'] > 0).astype(float) * df['volume_std_30'] * df['sent_title_net']
    df['alpha_87'] = (df['close_pct_2D'] < 0).astype(float) * df['volume_mean_30'] * df['sent_content_net']
    df['alpha_88'] = (df['avg_price_pct_1D'] > 0).astype(float) * df['avg_price_std_5'] * df['sent_total_net']
    df['alpha_89'] = (df['close'] > df['close'].rolling(20, min_periods=1).mean()).astype(float) * df['close_pct_1D'] * df['sent_total_net']
    df['alpha_90'] = (df['volume'] > df['volume_ewm_20']).astype(float) * df['close_pct_1D'] * df['sent_content_net']
    df['alpha_91'] = df['close_pct_1D'] * df['close_std_5'] * df['volume'] * df['sent_total_net'] / 1000000.0
    df['alpha_92'] = (df['close_pct_1D'] + df['close_pct_2D']) / (2 * df['avg_price_std_5'] + eps) * df['sent_content_net']
    df['alpha_93'] = (df['volume'] / (df['volume_ewm_20'] + eps) - 1) * df['close_pct_1D'] * df['sent_total_net']
    df['alpha_94'] = (df['close'] / (df['open'] + eps) - 1) * (df['high'] / (df['low'] + eps) - 1) * df['sent_title_net']
    df['alpha_95'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * (df['close_std_5'] / (df['avg_price_std_30'] + eps)) * df['sent_content_net']
    df['alpha_96'] = df['close_pct_1D'].rolling(5, min_periods=1).mean() * (df['volume_ewm_10'] / (df['volume_mean_30'] + eps)) * df['sent_total_net']
    df['alpha_97'] = (df['close'] - df['high'].rolling(5, min_periods=1).max()) / (df['high'].rolling(5, min_periods=1).max() + eps) * df['sent_total_net']
    df['alpha_98'] = (df['close'] - df['low'].rolling(5, min_periods=1).min()) / (df['low'].rolling(5, min_periods=1).min() + eps) * df['sent_title_net']
    df['alpha_99'] = (df['close'] - df['high'].rolling(5, min_periods=1).max()) / (df['high'].rolling(5, min_periods=1).max() - df['low'].rolling(5, min_periods=1).min() + eps) * df['sent_content_net']
    df['alpha_100'] = df['close_pct_1D'] * df['volume_std_30'] * df['sent_total_net'] / (df['close_std_5'] + eps)
    alpha_cols = [f'alpha_{i}' for i in range(1, 101)]
    df[alpha_cols] = df[alpha_cols].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for OCB completed.')
    return df


def apply_alphas_PGB(df):
    df = df.copy()
    print('Applying alphas for PGB...')
    from scipy.stats import rankdata
    eps = 1e-09

    def zscore(series):
        return (series - series.mean()) / (series.std() + eps)

    def rank_pct(series):
        return series.rank(pct=True)
    df['alpha_1'] = df['close_pct_1D'] * df['close_std_5'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_2'] = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps) * df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_3'] = (df['high'] - df['low']) / (df['close'] + eps) * df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = zscore(df['volume_ewm_10']) * zscore(df['avg_price_pct_1D']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = -df['close_pct_2D'] * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * (1 + df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_6'] = -rank_pct(df['avg_price_pct_1D']) * rank_pct(df['volume_ewm_10']) * (df['content_sent_neg_disc'] - df['content_sent_pos_disc'])
    df['alpha_7'] = df['close_pct_2D'] * (df['close_std_5'] < df['close_std_5'].rolling(5).mean()) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_8'] = (df['volume'] / df['volume_ewm_20'] - 1) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_9'] = zscore(df['avg_price_pct_1D']) + 0.5 * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_10'] = df['close_pct_1D'] * np.sign(df['avg_price_std_5']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_11'] = df['avg_price_std_5'] / (df['avg_price_std_30'] + eps) * df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_12'] = (df['close_pct_1D'] - df['close_pct_1D'].shift(1)) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_13'] = -(df['volume'] - df['volume_mean_30']) * df['avg_price_pct_1D'] * (df['content_sent_neg_disc'] - df['content_sent_pos_disc'])
    df['alpha_14'] = (df['high'] - df['low']) / (df['close'] + eps) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_15'] = df['avg_price_pct_1D'] * (df['volume_ewm_10'] > df['volume_ewm_20']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_16'] = -(df['close_std_5'] / (df['close_std_5'].rolling(10).mean() + eps) - 1) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_17'] = zscore(df['close_pct_1D']) * (1 - zscore(df['avg_price_std_5'])) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_18'] = (df['volume'] - df['volume_ewm_10']) / (df['volume_ewm_10'] + eps) * df['close_pct_1D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_19'] = -zscore(df['close']) * (df['volume_ewm_20'] / (df['volume_mean_30'] + eps)) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_20'] = df['volume'] / df['volume_ewm_10'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_21'] = df['close_pct_1D'] * (df['avg_price_std_5'] > df['avg_price_std_5'].rolling(20).median()) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_22'] = -df['close_pct_2D'] * (df['title_sent_neg_disc'] - df['content_sent_neg_disc'])
    df['alpha_23'] = zscore(df['close_pct_1D'] * (df['volume'] / df['volume_mean_30'])) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_24'] = (df['close'] - df['open']) / (df['high'] - df['low'] + eps) * df['volume'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_25'] = zscore(df['avg_price_pct_1D']) + 0.3 * zscore(df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_26'] = df['close_pct_1D'].rolling(5).corr(df['volume'].rolling(5).mean()) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_27'] = (df['close'] - (df['volume'] * df['close']).rolling(10).sum() / df['volume'].rolling(10).sum()) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_28'] = abs(df['close_pct_1D']) / (df['high'] - df['low']) * df['close'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_29'] = (df['close'] / df['close'].shift(5) - 1) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_30'] = (zscore(df['close']) - zscore(df['volume'] * df['volume_ewm_10'])) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_31'] = (df['avg_price_std_5'].diff() > 0) * df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_32'] = np.where(df['title_sent_neg_disc'] == -1, -df['close_pct_1D'], 0) + np.where(df['content_sent_pos_disc'] == 1, df['close_pct_1D'], 0)
    df['alpha_33'] = rank_pct(df['avg_price_pct_1D']) * rank_pct(df['volume']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_34'] = zscore(df['avg_price_pct_1D']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_35'] = (df['close'] - df['open']) * (df['volume_mean_30'] / (df['volume'] + eps)) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_36'] = (df['close_std_5'] > df['close_std_5'].rolling(20).quantile(0.8)) * df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_37'] = df['close_pct_1D'] / (df['avg_price_std_5'] + eps) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_38'] = df['volume'] / df['volume_ewm_20'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_39'] = df['close_pct_1D'].ewm(span=5).mean() * (1 + df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_40'] = -df['close_pct_1D'] + 0.5 * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_41'] = df['volume_std_30'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_42'] = (rank_pct(df['close']) - rank_pct(df['volume'])) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_43'] = (df['high'] / df['low'] - 1) * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_44'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['avg_price_pct_1D'] * (df['content_sent_neg_disc'] - df['content_sent_pos_disc'])
    df['alpha_45'] = np.sign(df['close_pct_2D']) * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_46'] = (df['content_sent_pos_disc'] - df['content_sent_neg_disc']) * df['close_pct_1D'] * df['avg_price_std_5']
    df['alpha_47'] = rank_pct(df['avg_price_pct_1D']) * rank_pct(df['volume_ewm_10']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_48'] = (df['high'] - df['low']) / df['open'] * (df['close'] - df['open']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_49'] = zscore(df['close_pct_1D']) * zscore(1 / (df['avg_price_std_5'] + eps)) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_50'] = (df['volume'] - df['volume_ewm_20']) * (df['close_pct_1D'] > 0) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_51'] = df['close_pct_1D'] * (df['volume'] > df['volume_ewm_10']) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_52'] = (df['close_pct_1D'] - df['close_pct_1D'].shift(1)) * (df['volume_std_30'] / (df['volume_mean_30'] + eps)) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_53'] = np.sign(df['close_pct_2D']) * (df['close_std_5'] < df['close_std_5'].rolling(10).mean()) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_54'] = (df['volume'] / df['volume_ewm_20'] - 1) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_55'] = zscore(df['close_pct_1D'] / (df['avg_price_std_5'] + eps)) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_56'] = df['close_pct_1D'] * (1 + 2 * (df['content_sent_pos_disc'] - df['content_sent_neg_disc']))
    df['alpha_57'] = (df['close'] - df['open']) / (df['high'] - df['low'] + eps) * df['volume_ewm_10'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_58'] = df['close_pct_1D'].ewm(span=10).mean() * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_59'] = (df['avg_price_std_5'] / (df['avg_price_std_30'] + eps) - 1) * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_60'] = rank_pct(df['volume'] - df['volume_mean_30']) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_61'] = (df['close'] - df['close'].rolling(5).mean()) * (df['close'] - df['close'].rolling(20).mean()) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_62'] = abs(df['close_pct_1D']) / (df['high'] - df['low'] + eps) * (df['volume'] / df['volume_ewm_10']) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_63'] = -rank_pct(df['close_pct_1D']) * rank_pct(df['volume']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_64'] = np.where(df['content_sent_pos_disc'] == 1, df['close_pct_2D'], 0) + np.where(df['title_sent_neg_disc'] == -1, -df['close_pct_2D'], 0)
    df['alpha_65'] = (df['close_pct_1D'] > df['close_pct_1D'].rolling(20).quantile(0.8)).astype(float) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_66'] = df['close_pct_1D'] / (df['avg_price_std_5'] ** 2 + eps) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_67'] = (df['close'] / df['close'].shift(5) - 1) * (df['volume'] / df['volume_ewm_10']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_68'] = zscore(df['avg_price_pct_1D']) + zscore(df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_69'] = (df['high'] - df['low']) * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_70'] = zscore(df['volume']) * zscore(df['close_pct_1D']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_71'] = df['close_pct_1D'].rolling(10).corr(df['volume'].rolling(10).mean()) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_72'] = ((df['high'] - df['low']) / (df['high'].shift(1) - df['low'].shift(1) + eps) - 1) * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_73'] = df['volume'].pct_change() * df['close_pct_1D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_74'] = df['close_pct_1D'] * (df['volume'] > df['volume_mean_30']) * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_75'] = -df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_76'] = df['avg_price_std_5'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_77'] = zscore(df['close_pct_1D']) * rank_pct(1 / (df['avg_price_std_5'] + eps)) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_78'] = np.where(df['content_sent_pos_disc'] == 1, df['close_pct_2D'], 0) - np.where(df['title_sent_neg_disc'] == -1, df['close_pct_2D'], 0)
    df['alpha_79'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_80'] = df['close_pct_1D'] / (df['avg_price_std_5'] + eps) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_81'] = rank_pct(df['close_pct_1D']) * rank_pct(df['volume'].pct_change()) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_82'] = df['close_pct_1D'] - df['close_pct_1D'].shift(1) + 0.3 * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_83'] = (df['close'] * df['volume'] - (df['close'] * df['volume']).rolling(10).mean()) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_84'] = df['close_std_5'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_85'] = (rank_pct(zscore(df['close_pct_1D'])) - rank_pct(zscore(df['volume']))) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_86'] = -df['avg_price_pct_1D'] * (df['volume'] > df['volume_ewm_10']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_87'] = df['close_pct_1D'] * (df['volume'] / df['volume_ewm_10']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_88'] = df['close_pct_1D'].rolling(10).skew() * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_89'] = (df['avg_price_std_5'] - df['avg_price_std_5'].shift(1)) * df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_90'] = zscore(df['volume']).diff() * df['close_pct_1D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_91'] = df['close_pct_1D'] * (df['avg_price_std_5'] < df['avg_price_std_5'].rolling(20).quantile(0.2)) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_92'] = df['close_pct_1D'] / (df['volume_std_30'] + eps) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_93'] = ((df['close'] - df['low']) / (df['high'] - df['low'] + eps) - 0.5) * df['volume'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_94'] = zscore(df['close_pct_1D'] * (df['volume'] / df['volume_mean_30'])) + 0.2 * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_95'] = (df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)).diff() * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_96'] = df['close_pct_1D'] * zscore(df['volume']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_97'] = (df['high'] - df['low']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_98'] = df['close_pct_1D'].ewm(span=3).mean() + 0.5 * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_99'] = (zscore(df['close_pct_1D']) + zscore(df['volume'].pct_change())) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_100'] = df['volume'] / df['volume_ewm_20'] * (df['close_pct_1D'] > 0).astype(float) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    for col in [f'alpha_{i}' for i in range(1, 101)]:
        df[col] = df[col].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for PGB completed.')
    return df


def apply_alphas_SGB(df):
    df = df.copy()
    print('Applying alphas for SGB...')
    df['alpha_1'] = df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_3'] = (df['close'] - df['open']) / df['open'] * (df['volume'] / df['volume_mean_30']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_4'] = ((df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std()).fillna(0) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_5'] = -df['close_pct_1D'] * df['close_std_5'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_6'] = (df['volume'] / df['volume_ewm_10'] - 1) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_7'] = -df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc']).shift(1).fillna(0)
    df['alpha_8'] = (df['high'] - df['low']).rolling(10).mean().fillna(method='bfill') * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_9'] = df['close'] * df['volume'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_10'] = (df['close'] / df['close'].rolling(20).mean() - 1) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_11'] = df['close_pct_1D'] * (df['content_sent_neg_disc'] - df['title_sent_pos_disc'])
    df['alpha_12'] = df['volume_std_30'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_13'] = (df['high'] - df['low']) / df['close'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_14'] = (df['volume_ewm_10'] - df['volume_ewm_20']) / df['volume_ewm_20'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_15'] = (df['close_pct_1D'] - df['close_pct_2D']) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    has_sentiment = (df['content_sent_pos_disc'] != 0) | (df['content_sent_neg_disc'] != 0) | (df['title_sent_pos_disc'] != 0) | (df['title_sent_neg_disc'] != 0)
    df['alpha_16'] = df['close_pct_1D'] * has_sentiment.astype(float)
    df['alpha_17'] = ((df['volume'] - df['volume'].rolling(20).mean()) / df['volume'].rolling(20).std()).fillna(0) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_18'] = df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_19'] = df['avg_price_std_5'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_20'] = df['close_pct_1D'] * (df['title_sent_neg_disc'] - df['content_sent_pos_disc'])
    df['alpha_21'] = (df['close'] * df['volume']).rank(pct=True) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_22'] = (df['volume'] / df['volume_ewm_10'] - 1) * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_23'] = df['close_std_5'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_24'] = (df['close'] / df['open'] - 1) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_25'] = df['close_pct_1D'] * df['content_sent_pos_disc']
    df['alpha_26'] = df['close_pct_1D'] * df['title_sent_neg_disc']
    df['alpha_27'] = df['avg_price_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_28'] = (df['volume'] - df['volume_ewm_20']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_29'] = df['close'] * df['volume'] * df['content_sent_pos_disc']
    df['alpha_30'] = df['avg_price_std_30'] * (df['volume'] / df['volume_mean_30']) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_31'] = df['close'].rank(pct=True) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_32'] = (df['close'] - df['open']) * (df['volume'] / df['volume_ewm_10']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_33'] = (df['open'] - df['close'].shift(1)) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_34'] = df['volume'].rolling(5).std().fillna(0) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_35'] = (df['close_pct_1D'] + df['close_pct_2D']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_36'] = ((df['high'] - df['low'] - (df['high'] - df['low']).rolling(20).mean()) / (df['high'] - df['low']).rolling(20).std()).fillna(0) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_37'] = (df['volume'] - df['volume_mean_30']) * df['title_sent_neg_disc']
    df['alpha_38'] = df['close_pct_1D'] * df['title_sent_pos_disc']
    df['alpha_39'] = df['close'].rolling(10).corr(df['volume']).fillna(0) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_40'] = df['close_pct_1D'] / (df['close_std_5'] + 1e-09) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_41'] = df['close_pct_1D'].rolling(5).std().fillna(0) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_42'] = 1 / (df['volume'] + 1) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_43'] = df['close'] * (1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_44'] = (df['high'] - df['low']) / df['open'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_45'] = df['volume_std_30'] * df['close_pct_1D'] * df['content_sent_pos_disc']
    df['alpha_46'] = df['close_pct_2D'] * df['title_sent_neg_disc']
    df['alpha_47'] = df['avg_price_std_5'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_48'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['title_sent_pos_disc']
    df['alpha_49'] = df['close'].rolling(10).max().fillna(method='bfill') * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_50'] = df['close'].rolling(10).min().fillna(method='bfill') * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_51'] = (df['close'] / df['close'].rolling(20).max() - 1) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_52'] = (df['close'] / df['close'].rolling(20).min() - 1) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_53'] = df['volume'] * (df['close'] - df['open']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_54'] = df['close_pct_1D'] * df['volume_std_30'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_55'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['content_sent_pos_disc']
    df['alpha_56'] = (df['close_pct_1D'] + df['close_pct_2D']) * df['title_sent_neg_disc']
    df['alpha_57'] = df['avg_price_std_5'] * (df['volume'] / df['volume_ewm_10']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'] - df['content_sent_neg_disc'] - df['title_sent_pos_disc'])
    df['alpha_58'] = (df['close'] / df['open'] - 1) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_59'] = (df['close_pct_1D'] - df['close_pct_1D'].shift(1)) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_60'] = df['volume'] / df['volume_ewm_10'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_61'] = df['close'].rank(pct=True) * df['content_sent_pos_disc']
    df['alpha_62'] = df['close'].rank(pct=True) * df['title_sent_neg_disc']
    df['alpha_63'] = df['close'] * ((df['volume'] - df['volume'].rolling(20).mean()) / df['volume'].rolling(20).std()).fillna(0) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_64'] = df['close_pct_1D'] * np.where(df['content_sent_pos_disc'] == 1, 1, np.where(df['content_sent_neg_disc'] == -1, -1, 0))
    df['alpha_65'] = (df['high'] - df['low']) * df['volume'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_66'] = df['close_std_5'] * df['volume'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_67'] = df['avg_price_pct_1D'] * df['volume_std_30'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_68'] = df['volume'].pct_change() * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_69'] = df['close'] * (1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_70'] = np.log(df['volume'] + 1) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_71'] = df['close_pct_1D'] * np.log(df['volume'] + 1) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_72'] = df['avg_price_std_5'] * df['volume'].rank(pct=True) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_73'] = (df['high'] - df['open']) / (df['open'] + 1e-09) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_74'] = (df['open'] - df['low']) / (df['open'] + 1e-09) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_75'] = df['volume'].pct_change().diff() * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_76'] = df['close'] * df['volume'] / df['volume_mean_30'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    has_negative_sentiment = (df['content_sent_neg_disc'] != 0) | (df['title_sent_neg_disc'] != 0)
    df['alpha_77'] = df['close_pct_1D'] * (1 - has_negative_sentiment.astype(int))
    df['alpha_78'] = df['close_pct_1D'] * df['content_sent_pos_disc'] + df['close_pct_2D'] * (1 - df['content_sent_pos_disc'])
    df['alpha_79'] = df['close_pct_1D'] * df['title_sent_neg_disc'] + df['close_pct_2D'] * (1 - -df['title_sent_neg_disc'])
    df['alpha_80'] = ((df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std()).fillna(0) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'] - df['content_sent_neg_disc'] - df['title_sent_pos_disc'])
    df['alpha_81'] = df['close_pct_1D'].rolling(10).corr(df['volume']).fillna(0) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_82'] = -df['close_pct_1D'] * (df['close_std_5'] + 0.1) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_83'] = df['volume'] * (df['high'] - df['low']) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_84'] = (df['close'] - df['close'].rolling(20).mean()) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_85'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_86'] = df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc']) + df['close_pct_2D'] * (df['content_sent_neg_disc'] + df['title_sent_neg_disc'])
    df['alpha_87'] = df['avg_price_std_30'] * df['volume'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_88'] = (df['high'] - df['low']) * (df['volume_ewm_10'] / df['volume_ewm_20']) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_89'] = df['close'] / df['open'] * df['volume'] * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_90'] = df['volume'].rolling(10).max().fillna(method='bfill') * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_91'] = df['volume'].rolling(10).min().fillna(method='bfill') * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_92'] = df['volume'].rolling(5).std().fillna(0) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_93'] = df['close'] * (1 + ((df['volume'] - df['volume'].rolling(20).mean()) / df['volume'].rolling(20).std()).fillna(0)) * (df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_94'] = (df['open'] - df['close'].shift(1)) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_95'] = (df['high'] - df['close'].shift(1)) * (df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_96'] = (df['low'] - df['close'].shift(1)) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_97'] = df['avg_price_pct_1D'] * (df['volume_ewm_10'] / df['volume_ewm_20']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_98'] = df['close'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_99'] = df['volume'] * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_100'] = (df['content_sent_pos_disc'] - df['content_sent_neg_disc'] + df['title_sent_pos_disc'] - df['title_sent_neg_disc']) * df['close_pct_1D'] * df['volume_std_30']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SGB completed.')
    return df


def apply_alphas_SHB(df):
    df = df.copy()
    print('Applying alphas for SHB...')
    df['title_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['total_net'] = df['title_net'] + df['content_net']
    df['alpha_1'] = df['total_net'] * df['close_pct_1D'] * df['close_std_5']
    df['alpha_2'] = df['total_net'] * df['close_pct_2D'] * df['avg_price_std_5']
    df['alpha_3'] = df['total_net'] * df['avg_price_pct_1D'] * (df['volume_ewm_10'] / df['volume_mean_30'])
    df['alpha_4'] = df['total_net'] * (df['close'] - df['open']) / df['open']
    df['alpha_5'] = df['total_net'] * (df['high'] - df['low']) / df['close']
    df['alpha_6'] = df['total_net'] * (df['close'] - df['close'].shift(2)) / df['close'].shift(2)
    df['alpha_7'] = df['total_net'] * df['close_pct_1D'] * (df['volume'] / df['volume_mean_30'])
    df['alpha_8'] = df['total_net'] * df['avg_price_pct_1D'] * (df['volume_ewm_10'] / df['volume_std_30'])
    df['alpha_9'] = df['total_net'] * (df['close_pct_1D'] - df['close_pct_2D'].shift(1))
    df['alpha_10'] = df['total_net'] * (df['close_std_5'] - df['avg_price_std_30']) * df['close_pct_1D']
    df['alpha_11'] = df['title_net'] * df['volume'] / df['volume_mean_30']
    df['alpha_12'] = df['title_net'] * (df['volume'] - df['volume_ewm_10'])
    df['alpha_13'] = df['title_net'] * (df['volume_ewm_10'] - df['volume_ewm_20'])
    df['alpha_14'] = df['title_net'] * (df['volume_std_30'] / df['volume_mean_30'])
    df['alpha_15'] = df['title_net'] * (df['close_pct_1D'] * df['volume'] / df['volume_mean_30'])
    df['alpha_16'] = df['title_net'] * (df['avg_price_pct_1D'] * (df['volume'] - df['volume_ewm_10']))
    df['alpha_17'] = df['title_net'] * (df['close_pct_2D'] + (df['volume_ewm_10'] / df['volume_ewm_20'] - 1))
    df['alpha_18'] = df['title_net'] * (df['volume'] / df['volume_std_30'] - 2)
    df['alpha_19'] = df['title_net'] * (df['close'] - df['open']) / df['volume_ewm_10']
    df['alpha_20'] = df['title_net'] * (df['high'] - df['low']) * (df['volume'] / df['volume_mean_30'])
    df['alpha_21'] = df['content_net'] * -df['close_pct_1D'] * df['close_std_5']
    df['alpha_22'] = df['content_net'] * (df['close'].rolling(5).mean() - df['close']) / df['close'].rolling(5).std()
    df['alpha_23'] = df['content_net'] * (df['avg_price_pct_1D'] * df['avg_price_std_5'])
    df['alpha_24'] = df['content_net'] * (df['close'].rolling(10).mean() - df['close']) / df['close']
    df['alpha_25'] = df['content_net'] * -df['close_pct_2D'] * (df['volume_ewm_10'] / df['volume_mean_30'])
    df['alpha_26'] = df['content_net'] * (df['high'] - df['close']) / (df['close'] - df['low'] + 0.001)
    df['alpha_27'] = df['content_net'] * (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean())
    df['alpha_28'] = df['content_net'] * (df['volume_std_30'] / df['volume_mean_30'] - 1) * df['close_pct_1D']
    df['alpha_29'] = df['content_net'] * (df['close'] / df['open'] - 1) * (df['volume'] / df['volume_ewm_10'])
    df['alpha_30'] = df['content_net'] * (df['close_pct_1D'] * (df['volume'] > df['volume_mean_30']).astype(int))
    df['alpha_31'] = (df['title_net'] + df['content_net']) * df['close_pct_1D'] * df['volume_ewm_10']
    df['alpha_32'] = df['title_net'] * df['close_pct_1D'] + df['content_net'] * df['close_pct_2D']
    df['alpha_33'] = (df['title_net'] * df['volume'] - df['content_net'] * df['volume_mean_30']) / df['volume_std_30']
    df['alpha_34'] = df['title_net'] * df['avg_price_pct_1D'] + df['content_net'] * df['close_pct_1D']
    df['alpha_35'] = (df['title_net'] + df['content_net']) * (df['high'] - df['low']) / df['close']
    df['alpha_36'] = df['title_net'] * df['close_pct_1D'] * (df['content_net'] + 1)
    df['alpha_37'] = (df['title_net'].cumsum() + df['content_net'].cumsum()) * df['close_pct_1D']
    df['alpha_38'] = (df['title_net'].rolling(3).sum() + df['content_net'].rolling(3).sum()) * df['close_pct_1D']
    df['alpha_39'] = df['title_net'] * df['volume_ewm_10'] - df['content_net'] * df['volume_ewm_20']
    df['alpha_40'] = (df['title_net'] + df['content_net']).rolling(2).mean() * df['close_pct_1D'] * df['close_std_5']
    df['alpha_41'] = df['close_pct_1D'] + 0.1 * df['total_net']
    df['alpha_42'] = df['close_pct_2D'] + 0.2 * df['title_net'] - 0.1 * df['content_net']
    df['alpha_43'] = (df['close'] - df['open']) / df['open'] + 0.05 * df['total_net']
    df['alpha_44'] = (df['high'] - df['low']) / df['close'] + 0.1 * df['content_net']
    df['alpha_45'] = df['volume_ewm_10'] / df['volume_mean_30'] + df['total_net']
    df['alpha_46'] = df['close_pct_1D'] * df['volume_std_30'] + df['title_net'] * df['close_std_5']
    df['alpha_47'] = df['avg_price_pct_1D'] + 0.15 * (df['title_net'] + df['content_net'])
    df['alpha_48'] = -df['close_pct_1D'] + 0.1 * df['title_net']
    df['alpha_49'] = (df['close'].rolling(5).mean() - df['close']) / df['close'] + 0.2 * df['content_net']
    df['alpha_50'] = (df['volume'] - df['volume_ewm_10']) / df['volume_std_30'] + 0.3 * df['total_net']
    df['alpha_51'] = np.where(df['total_net'] > 0, df['close_pct_1D'], 0)
    df['alpha_52'] = np.where(df['total_net'] < 0, -df['close_pct_1D'], 0)
    df['alpha_53'] = np.where(df['title_net'] == 1, df['close_pct_1D'] * df['volume_ewm_10'], np.where(df['title_net'] == -1, -df['close_pct_1D'] * df['volume_ewm_10'], 0))
    df['alpha_54'] = np.where(df['content_net'] != 0, df['close_pct_1D'] * df['close_std_5'], df['avg_price_pct_1D'])
    df['alpha_55'] = np.where((df['title_net'] == 1) & (df['content_net'] == 1), df['close_pct_1D'], np.where((df['title_net'] == -1) & (df['content_net'] == -1), -df['close_pct_1D'], 0))
    df['alpha_56'] = np.where(df['total_net'] > 0, df['volume'] / df['volume_mean_30'], -df['volume'] / df['volume_mean_30'])
    df['alpha_57'] = np.where(df['title_net'] == 0, df['close_pct_1D'] * df['close_std_5'], df['close_pct_2D'] * df['close_std_5'])
    df['alpha_58'] = np.where(df['content_net'] == -1, -df['close_pct_1D'], df['close_pct_1D'])
    df['alpha_59'] = np.where((df['total_net'] > 0) & (df['close_pct_1D'] > 0), df['close_pct_1D'] ** 2, np.where((df['total_net'] < 0) & (df['close_pct_1D'] < 0), -df['close_pct_1D'] ** 2, 0))
    df['alpha_60'] = np.where(df['total_net'] != 0, df['close_pct_1D'] * df['volume_ewm_10'], df['close_pct_1D'] * df['volume_mean_30'])
    df['close_pct_z5'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean()) / df['close_pct_1D'].rolling(5).std()
    df['vol_z10'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30']
    df['alpha_61'] = df['total_net'] * df['close_pct_z5']
    df['alpha_62'] = df['title_net'] * df['vol_z10']
    df['alpha_63'] = df['content_net'] * (df['close_pct_z5'] + df['vol_z10'])
    df['alpha_64'] = df['total_net'] * (df['close_pct_z5'] - df['close_pct_z5'].shift(1))
    df['alpha_65'] = df['title_net'] * (df['vol_z10'] * df['close_pct_z5'])
    df['alpha_66'] = df['content_net'] * df['close_pct_z5'].rolling(3).mean()
    df['alpha_67'] = (df['title_net'] + df['content_net']) * (df['close_pct_z5'] * df['vol_z10'])
    df['alpha_68'] = df['total_net'] * (df['close_pct_z5'].rank(pct=True) - 0.5)
    df['alpha_69'] = df['title_net'] * (df['vol_z10'].rank(pct=True) - 0.5)
    df['alpha_70'] = df['content_net'] * (df['close_pct_z5'] + df['close_std_5'] / df['close_pct_1D'].rolling(5).std())
    df['alpha_71'] = df['total_net'] * (df['volume_ewm_10'] - df['volume_mean_30'])
    df['alpha_72'] = df['title_net'] * (df['volume_ewm_20'] - df['volume_ewm_10'])
    df['alpha_73'] = df['content_net'] * (df['volume'] - df['volume_ewm_10']) / df['volume_std_30']
    df['alpha_74'] = df['total_net'] * (df['volume_ewm_10'] / df['volume_mean_30'] - 1)
    df['alpha_75'] = df['title_net'] * (df['volume_std_30'] - df['volume_mean_30'])
    df['alpha_76'] = df['content_net'] * (df['volume'] - df['volume_std_30']) * df['close_pct_1D']
    df['alpha_77'] = df['total_net'] * (df['volume_mean_30'] - df['volume_ewm_20']) * df['avg_price_pct_1D']
    df['alpha_78'] = df['title_net'] * (df['volume_ewm_10'] - df['volume_ewm_20'].rolling(5).mean())
    df['alpha_79'] = df['content_net'] * (df['volume_std_30'] / df['volume_mean_30'] - 1) * (df['close'] - df['open'])
    df['alpha_80'] = df['total_net'] * (df['volume_ewm_10'] - df['volume_ewm_20']) / df['volume_std_30']
    df['alpha_81'] = df['total_net'] * (df['high'] - df['low']) * df['close_pct_1D']
    df['alpha_82'] = df['title_net'] * (df['high'] - df['low']) / df['close']
    df['alpha_83'] = df['content_net'] * (df['high'] - df['open'] - (df['open'] - df['low'])) / df['close']
    df['alpha_84'] = df['total_net'] * (df['close'] - df['open']) / (df['high'] - df['low'] + 0.001)
    df['alpha_85'] = df['title_net'] * (df['close'] - df['low']) / (df['high'] - df['low'] + 0.001)
    df['alpha_86'] = df['content_net'] * (df['high'] - df['close']) / (df['close'] - df['low'] + 0.001)
    df['alpha_87'] = df['total_net'] * ((df['close'] - df['low']).rolling(5).mean() / (df['high'] - df['low']).rolling(5).mean())
    df['alpha_88'] = df['title_net'] * (df['close'] / df['open'] - 1) * df['volume_std_30']
    df['alpha_89'] = df['content_net'] * ((df['high'] + df['low'] + df['close']) / 3 - df['open']) / df['open']
    df['alpha_90'] = df['total_net'] * (df['close'] - df['open']).rolling(3).sum() / df['close'].rolling(3).std()
    df['alpha_91'] = df['total_net'] * df['close_pct_1D'] * (df['volume'] > df['volume_ewm_10']).astype(int)
    df['alpha_92'] = df['title_net'] * df['avg_price_pct_1D'] * (df['close_std_5'] / df['avg_price_std_30'])
    df['alpha_93'] = df['content_net'] * (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['volume_ewm_10']
    df['alpha_94'] = df['total_net'] * (df['close'].rolling(10).mean() / df['close'] - 1) * df['volume_mean_30']
    df['alpha_95'] = df['title_net'] * (df['close_pct_2D'] > 0).astype(int) * df['close_pct_1D']
    df['alpha_96'] = df['content_net'] * (df['close_pct_1D'] * df['volume_ewm_10'] - df['close_pct_1D'] * df['volume_mean_30'])
    df['alpha_97'] = df['total_net'] * (df['avg_price_pct_1D'] * df['volume'] - df['close_pct_1D'] * df['volume_ewm_10'])
    df['alpha_98'] = df['title_net'] * (df['high'].rolling(3).max() - df['low'].rolling(3).min()) / df['close']
    df['alpha_99'] = df['content_net'] * (df['close'] - df['open']).rolling(5).mean() / df['close_std_5']
    df['alpha_100'] = df['total_net'] * (df['volume'] - df['volume_ewm_20']) * (df['close_pct_1D'] - df['avg_price_pct_1D'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SHB completed.')
    return df


def apply_alphas_SSB(df):
    df = df.copy()
    print('Applying alphas for SSB...')

    def rolling_zscore(series, window):
        roll_mean = series.rolling(window, min_periods=1).mean()
        roll_std = series.rolling(window, min_periods=1).std(ddof=0)
        return (series - roll_mean) / (roll_std + 1e-10)

    def rolling_rank(series, window):
        return series.rolling(window, min_periods=1).rank()

    def net_title(df):
        return df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    def net_content(df):
        return df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    def net_sentiment(df):
        return net_title(df) + net_content(df)
    df['alpha_1'] = (rolling_zscore(df['close_pct_1D'], 5) * net_sentiment(df)).fillna(0)
    df['alpha_2'] = ((df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-10) * net_sentiment(df)).fillna(0)
    df['alpha_3'] = (rolling_zscore(df['close_pct_2D'], 10) * (net_title(df) == 0).astype(float)).fillna(0)
    df['alpha_4'] = net_content(df)
    df['alpha_5'] = (rolling_zscore(df['avg_price_std_5'], 10) * net_sentiment(df)).fillna(0)
    df['alpha_6'] = ((df['volume_ewm_10'] - df['volume_ewm_20']) / (df['volume_std_30'] + 1e-10) * (net_title(df) != 0).astype(float)).fillna(0)
    df['alpha_7'] = -rolling_zscore(df['close_pct_1D'], 5) * (1 + 0.5 * net_sentiment(df)).fillna(0)
    df['alpha_8'] = (rolling_zscore(df['high'] - df['low'], 5) * (net_content(df) != 0).astype(float)).fillna(0)
    df['alpha_9'] = (rolling_zscore(df['close_pct_1D'], 3) * (net_title(df) < 0).astype(float)).fillna(0)
    df['alpha_10'] = (rolling_zscore(df['volume'], 10) * net_sentiment(df)).fillna(0)
    df['alpha_11'] = (rolling_zscore(df['close'] - (df['high'] + df['low'] + df['close']) / 3, 10) * net_content(df)).fillna(0)
    df['alpha_12'] = (rolling_zscore(df['close_pct_2D'], 5) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_13'] = (rolling_zscore(df['avg_price_std_30'], 20) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_14'] = -rolling_zscore(df['close_pct_1D'], 2) * (1 + net_sentiment(df)).fillna(0)
    df['alpha_15'] = (rolling_zscore(df['volume'], 5) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_16'] = (rolling_zscore(df['close_pct_1D'] - df['close_pct_2D'], 10) * (net_sentiment(df) != 0).astype(float)).fillna(0)
    df['alpha_17'] = (-rolling_zscore(df['volume_mean_30'], 10) * net_content(df)).fillna(0)
    df['alpha_18'] = (rolling_zscore(df['high'] - df['open'], 5) * (net_sentiment(df) == 1).astype(float)).fillna(0)
    df['alpha_19'] = (rolling_zscore(df['close_pct_1D'].ewm(span=20).mean(), 10) * net_sentiment(df)).fillna(0)
    df['alpha_20'] = (rolling_zscore(df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-10), 10) * net_sentiment(df)).fillna(0)
    df['alpha_21'] = (net_title(df) < 0).astype(float) * -1
    df['alpha_22'] = (rolling_zscore(df['volume'], 20) * (net_content(df) > 0).astype(float)).fillna(0)
    df['alpha_23'] = (rolling_zscore(df['close_std_5'] / (df['volume_std_30'] + 1e-10), 10) * net_sentiment(df)).fillna(0)
    df['alpha_24'] = (rolling_zscore(df['low'] - df['close'].shift(1), 5) * (net_sentiment(df) > 0).astype(float)).fillna(0)
    df['alpha_25'] = ((df['close'].ewm(span=10).mean() - df['close'].ewm(span=30).mean()) / (df['close_std_5'] + 1e-10) * (net_title(df) != 0).astype(float)).fillna(0)
    df['alpha_26'] = (rolling_zscore(df['close_pct_1D'], 10) - rolling_zscore(df['volume_pct_1D'].fillna(0), 10)) * net_content(df)
    df['volume_pct_1D'] = df['volume'].pct_change().fillna(0)
    df['alpha_26'] = df['alpha_26'].fillna(0)
    df['alpha_27'] = (rolling_zscore(df['close_pct_1D'], 5) * (net_sentiment(df) == 0).astype(float)).fillna(0)
    df['alpha_28'] = (rolling_zscore(df['volume'], 5) * (net_content(df) < 0).astype(float) * -1).fillna(0)
    df['alpha_29'] = ((df['close'].rolling(5).mean() - df['close'].rolling(10).mean()) / (df['close_std_5'] + 1e-10) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_30'] = (-rolling_zscore(df['close_pct_1D'], 10) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_31'] = (rolling_zscore(df['close_pct_1D'] * df['volume'], 10) * net_sentiment(df)).fillna(0)
    df['alpha_32'] = (rolling_zscore(df['close_pct_1D'], 2) * (net_sentiment(df) != 0).astype(float)).fillna(0)
    df['alpha_33'] = (rolling_zscore(df['open'] - df['close'].shift(1), 5) * net_title(df)).fillna(0)
    df['alpha_34'] = (-rolling_zscore(df['volume_std_30'], 10) * (net_content(df) != 0).astype(float)).fillna(0)
    df['alpha_35'] = (rolling_zscore(df['close_pct_1D'] - df['close_pct_1D'].shift(1), 5) * net_sentiment(df)).fillna(0)
    df['alpha_36'] = (rolling_zscore(df['close_pct_2D'], 10) * (net_title(df) < 0).astype(float) * -1).fillna(0)
    df['alpha_37'] = (rolling_zscore(df['volume'], 10) * (1 + 0.5 * net_sentiment(df))).fillna(0)
    df['alpha_38'] = (-rolling_zscore(df['close_pct_1D'], 5) * (net_content(df) < 0).astype(float) * (df['volume'] < df['volume_mean_30']).astype(float)).fillna(0)
    df['alpha_39'] = (rolling_zscore(df['high'] - df['low'], 10) * (net_content(df) > 0).astype(float)).fillna(0)
    df['alpha_40'] = (rolling_zscore(df['close_pct_1D'], 5) * (net_title(df) != 0).astype(float)).fillna(0)
    df['alpha_41'] = (rolling_zscore(df['close'] - (df['volume'] * df['close']).rolling(5).sum() / df['volume'].rolling(5).sum(), 10) * net_sentiment(df)).fillna(0)
    df['alpha_42'] = (-rolling_zscore(df['close_pct_1D'], 10) * (net_content(df) != 0).astype(float) * rolling_zscore(df['avg_price_std_5'], 10)).fillna(0)
    df['alpha_43'] = (rolling_zscore(df['volume'] / df['volume_mean_30'], 5) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_44'] = (rolling_zscore(df['close_pct_1D'], 3) * (1 + 0.5 * net_sentiment(df).diff())).fillna(0)
    df['alpha_45'] = (rolling_zscore(df['close_std_5'] - df['avg_price_std_5'], 10) * net_sentiment(df)).fillna(0)
    df['alpha_46'] = (rolling_zscore(df['volume'], 5) * (net_content(df) < 0).astype(float) * -1).fillna(0)
    df['alpha_47'] = (rolling_zscore(df['close_pct_1D'], 5) * (net_title(df) < 0).astype(float)).fillna(0)
    df['alpha_48'] = (rolling_zscore(df['open'] - df['close'], 5) * net_sentiment(df)).fillna(0)
    df['alpha_49'] = (rolling_zscore(df['volume'].pct_change().fillna(0), 10) * (net_content(df) == 0).astype(float)).fillna(0)
    df['alpha_50'] = (rolling_zscore(df['close_std_5'] / (df['avg_price_std_30'] + 1e-10), 10) * net_sentiment(df)).fillna(0)
    df['alpha_51'] = (rolling_zscore(df['high'], 5) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_52'] = (-rolling_zscore(df['close_pct_2D'], 5) * net_content(df)).fillna(0)
    df['alpha_53'] = (-rolling_zscore(df['volume_std_30'], 5) * net_sentiment(df)).fillna(0)
    df['alpha_54'] = (rolling_zscore(df['close'] - df['close'].rolling(10).mean(), 5) * (net_title(df) < 0).astype(float)).fillna(0)
    df['alpha_55'] = (rolling_zscore(df['volume'] - df['volume_ewm_10'], 5) * (net_content(df) > 0).astype(float)).fillna(0)
    df['alpha_56'] = (rolling_zscore(df['close_pct_1D'].diff(), 5) * net_sentiment(df)).fillna(0)
    df['alpha_57'] = (rolling_zscore(df['close'], 20) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_58'] = (rolling_zscore(df['high'] - df['close'], 5) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_59'] = (rolling_zscore(df['volume_ewm_10'] - df['volume_ewm_20'], 5) * net_sentiment(df)).fillna(0)
    df['alpha_60'] = (rolling_zscore(df['close_pct_1D'], 10) * (np.abs(net_sentiment(df)) > 0).astype(float)).fillna(0)
    df['alpha_61'] = (rolling_zscore(df['high'] - df['low'], 10) * (1 + net_sentiment(df))).fillna(0)
    df['alpha_62'] = (-rolling_zscore(df['volume'], 10) * (net_title(df) < 0).astype(float)).fillna(0)
    df['alpha_63'] = (rolling_zscore(df['close_pct_1D'], 10) - rolling_zscore(df['volume_pct_1D'], 10)) * net_content(df)
    df['alpha_64'] = (rolling_zscore(df['close_pct_1D'], 2) * net_sentiment(df)).fillna(0)
    df['alpha_65'] = (rolling_zscore(df['volume'], 10) - rolling_zscore(df['volume_mean_30'], 10)) * net_sentiment(df)
    df['alpha_66'] = (-rolling_zscore(df['avg_price_std_5'], 10) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_67'] = (rolling_zscore(df['avg_price_std_30'], 10) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_68'] = (rolling_zscore(df['close'] - df['open'], 5) * net_sentiment(df)).fillna(0)
    df['alpha_69'] = (rolling_zscore(df['close_pct_1D'].diff(), 10) * (net_title(df) < 0).astype(float)).fillna(0)
    df['alpha_70'] = (rolling_zscore(df['volume_pct_1D'], 5) * (net_content(df) > 0).astype(float)).fillna(0)
    df['alpha_71'] = (rolling_zscore(df['close_std_5'] / (df['avg_price_std_5'] + 1e-10), 10) * net_sentiment(df)).fillna(0)
    df['alpha_72'] = (rolling_zscore(df['volume'], 3) * net_title(df)).fillna(0)
    df['alpha_73'] = (rolling_zscore(df['low'], 10) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_74'] = (rolling_zscore(df['close_pct_2D'], 5) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_75'] = (np.sign(df['volume_ewm_10'] - df['volume_ewm_20']) * net_sentiment(df)).fillna(0)
    df['alpha_76'] = (rolling_zscore(df['close'] / df['close'].rolling(20).mean() - 1, 5) * net_sentiment(df)).fillna(0)
    df['alpha_77'] = (-rolling_zscore(df['volume'], 5) * (net_title(df) < 0).astype(float)).fillna(0)
    df['alpha_78'] = (rolling_zscore(df['close'] - df['close'].rolling(10).mean(), 5) * (net_content(df) > 0).astype(float)).fillna(0)
    df['alpha_79'] = (rolling_zscore(df['avg_price_std_5'] - df['avg_price_std_30'], 10) * net_sentiment(df)).fillna(0)
    df['alpha_80'] = (rolling_zscore(df['open'] - df['low'], 5) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_81'] = (rolling_zscore(df['close_std_5'], 10) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_82'] = (-rolling_zscore(df['volume'] - df['volume_mean_30'], 5) * net_sentiment(df)).fillna(0)
    df['alpha_83'] = (np.sign(df['close'] - df['close'].rolling(10).mean()) * net_title(df)).fillna(0)
    df['alpha_84'] = (rolling_zscore(df['volume'], 5) * (net_content(df) > 0).astype(float)).fillna(0)
    df['alpha_85'] = (rolling_zscore(df['close_pct_1D'], 5) * (net_content(df) == 0).astype(float)).fillna(0)
    df['alpha_86'] = (rolling_zscore(df['volume'], 10) * (net_title(df) < 0).astype(float) * -1).fillna(0)
    df['alpha_87'] = (rolling_zscore(df['avg_price_std_5'].diff(), 5) * net_sentiment(df)).fillna(0)
    df['alpha_88'] = (rolling_zscore(df['close'] - df['low'], 5) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_89'] = (-rolling_zscore(df['volume_std_30'], 5) * (net_title(df) > 0).astype(float)).fillna(0)
    df['alpha_90'] = (-rolling_zscore(df['close_pct_1D'], 2) * net_content(df)).fillna(0)
    df['alpha_91'] = (rolling_zscore(df['volume'].pct_change().fillna(0), 3) * net_sentiment(df)).fillna(0)
    df['alpha_92'] = (rolling_zscore(df['close_pct_1D'], 10) * (net_title(df) < 0).astype(float) * -1).fillna(0)
    df['alpha_93'] = (rolling_zscore(df['close'] - df['low'], 5) * (net_content(df) > 0).astype(float)).fillna(0)
    df['alpha_94'] = (rolling_zscore(df['close_std_5'] * df['volume'], 10) * net_sentiment(df)).fillna(0)
    df['alpha_95'] = (rolling_zscore(df['open'] - df['high'].shift(1), 5) * net_sentiment(df)).fillna(0)
    df['alpha_96'] = (rolling_zscore(df['close_pct_1D'], 10) - rolling_zscore(df['avg_price_pct_1D'], 10)) * (net_title(df) > 0).astype(float)
    df['alpha_97'] = (-rolling_zscore(df['volume'], 10) * (net_content(df) < 0).astype(float)).fillna(0)
    df['alpha_98'] = (rolling_zscore(df['close_pct_1D'].diff(), 3) * (net_sentiment(df) != 0).astype(float)).fillna(0)
    df['alpha_99'] = (rolling_zscore(df['close'] - df['close'].rolling(5).mean(), 5) * net_sentiment(df)).fillna(0)
    df['alpha_100'] = net_sentiment(df)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for SSB completed.')
    return df


def apply_alphas_STB(df):
    df = df.copy()
    print('Applying alphas for STB...')

    def zscore(series, window=20):
        mean = series.rolling(window=window, min_periods=1).mean()
        std = series.rolling(window=window, min_periods=1).std().fillna(0)
        return (series - mean) / (std + 1e-08)

    def rank_pct(series, window=20):
        return series.rolling(window=window, min_periods=1).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    df['sent_net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['sent_net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['sent_net_combined'] = df['sent_net_title'] + df['sent_net_content']
    df['alpha_1'] = df['close_pct_1D'] * (df['volume_ewm_10'] / (df['volume_mean_30'] + 1e-08)) * df['sent_net_combined']
    df['alpha_2'] = df['close_pct_1D'] / (df['close_std_5'] + 1e-08) * (df['sent_net_title'] + 1)
    df['alpha_3'] = -df['close_pct_1D'] * df['volume_std_30'] * (df['sent_net_content'] < 0).astype(int)
    df['alpha_4'] = (df['close'] - df['close'].ewm(span=10).mean()) * df['volume_ewm_10'] * (df['sent_net_title'] + 0.5)
    df['alpha_5'] = (df['high'] - df['low']) / (df['close'] + 1e-08) * df['volume_ewm_20'] * (df['sent_net_content'] + 1)
    df['alpha_6'] = rank_pct(df['close_pct_2D'], 20) * df['sent_net_combined']
    df['alpha_7'] = zscore(df['close_pct_1D'], 20) * (df['volume'] > df['volume_mean_30'] * 1.2).astype(int) * df['sent_net_title']
    df['alpha_8'] = -df['avg_price_std_5'] * df['close_pct_1D'] * (df['sent_net_content'] == -1).astype(int)
    df['alpha_9'] = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-08) * df['close_pct_1D'] * df['sent_net_combined']
    df['alpha_10'] = df['close_pct_2D'] * (1 + df['sent_net_content']) * (df['volume_ewm_10'] / df['volume_mean_30'])
    df['alpha_11'] = (df['close'] - df['close'].rolling(5).mean()) / df['close'] * df['sent_net_title']
    df['alpha_12'] = zscore(df['volume'], 20) * df['close_pct_1D'] * df['sent_net_combined']
    df['alpha_13'] = df['close_pct_1D'] + df['sent_net_content'] * 0.01
    df['alpha_14'] = -df['close_pct_1D'] * df['close_std_5'] * (df['sent_net_title'] == -1).astype(int)
    df['alpha_15'] = (df['volume'] > df['volume_mean_30'] * 1.5).astype(int) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_16'] = rank_pct(df['close'], 20) * df['sent_net_combined']
    df['alpha_17'] = zscore(df['avg_price_pct_1D'], 20) * df['volume_ewm_10'] * df['sent_net_title']
    df['alpha_18'] = (df['close'] - df['open']) / df['open'] * df['volume_ewm_20'] * (df['sent_net_content'] + 1)
    df['alpha_19'] = df['close_pct_1D'] / (df['close_std_5'] + 1e-08) * (df['sent_net_title'] + 1)
    df['alpha_20'] = -df['close_pct_2D'] * (df['volume'] < df['volume_mean_30'] * 0.8).astype(int) * (df['sent_net_content'] == -1).astype(int)
    df['alpha_21'] = (df['close'] - df['open']) * rank_pct(df['volume'], 20) * df['sent_net_combined']
    df['corr_close_vol'] = df['close'].rolling(10).corr(df['volume']).fillna(0)
    df['alpha_22'] = df['corr_close_vol'] * df['close_pct_1D'] * df['sent_net_title']
    df['volume_pct_1D'] = df['volume'].pct_change().fillna(0)
    df['alpha_23'] = df['volume_pct_1D'] * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_24'] = (df['close'] > df['close'].ewm(span=10).mean()).astype(int) * df['close_pct_1D'] * df['sent_net_combined']
    df['alpha_25'] = -(df['close'] - df['close'].rolling(5).mean()) * df['sent_net_title']
    df['alpha_26'] = (df['close_std_5'] > df['close_std_5'].rolling(10).mean()).astype(int) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_27'] = df['close_pct_1D'] * np.where(df['sent_net_title'] == -1, -1, 1)
    df['alpha_28'] = rank_pct(df['volume_std_30'], 20) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_29'] = zscore(df['volume_ewm_10'], 20) * df['close_pct_1D'] * df['sent_net_combined']
    df['alpha_30'] = -(df['high'] - df['low']) * df['close_pct_1D'] * (df['sent_net_content'] == -1).astype(int)
    df['alpha_31'] = df['volume'] / (df['close'] + 1e-08) * df['sent_net_title']
    df['alpha_32'] = df['close_pct_1D'] * (df['volume'] > df['volume_mean_30']).astype(int) * (df['sent_net_content'] + 1)
    df['alpha_33'] = (df['close_pct_2D'] - df['close_pct_1D']) * df['sent_net_combined']
    df['alpha_34'] = -df['close_pct_1D'] / (df['avg_price_std_5'] + 1e-08) * df['sent_net_title']
    df['alpha_35'] = (df['high'] - df['low']) / df['close'] * rank_pct(df['volume'], 20) * df['sent_net_content']
    df['alpha_36'] = zscore(df['close'], 20) * df['sent_net_combined']
    df['alpha_37'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['close_pct_1D'] * df['sent_net_title']
    df['alpha_38'] = zscore(df['high'] - df['low'], 20) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_39'] = df['close_pct_1D'] + df['sent_net_content'] * 0.005
    df['alpha_40'] = df['volume'] * df['close_pct_1D'] * (df['sent_net_title'] + 0.5)
    df['alpha_41'] = -df['close_pct_1D'] * df['volume_std_30'] * (df['sent_net_title'] == -1).astype(int)
    df['alpha_42'] = (df['close'] - df['open']) / (df['open'] + 1e-08) * (df['volume'] / df['volume_mean_30']) * df['sent_net_combined']
    df['alpha_43'] = zscore(df['avg_price_std_30'], 20) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_44'] = rank_pct(df['volume'], 20) * df['close_pct_1D'] * df['sent_net_combined']
    df['alpha_45'] = df['close_pct_2D'] * (df['sent_net_title'] + 1)
    df['alpha_46'] = 1 / (df['close_std_5'] + 1e-08) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_47'] = (df['close'] - df['close'].rolling(5).max()) * df['sent_net_title']
    df['alpha_48'] = (df['volume'] - df['volume_ewm_10']) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_49'] = df['close_pct_1D'] * (1 + df['sent_net_combined']) / (df['close_std_5'] + 1e-08)
    df['alpha_50'] = -df['close_pct_1D'] * (df['volume'] < df['volume_mean_30'] * 0.7).astype(int) * (df['sent_net_content'] == -1).astype(int)
    df['alpha_51'] = rank_pct(df['close'], 20) * (df['volume'] / df['volume_mean_30']) * df['sent_net_combined']
    df['alpha_52'] = zscore(df['close_pct_2D'], 20) * (df['volume_ewm_10'] / df['volume_mean_30']) * df['sent_net_title']
    df['alpha_53'] = (df['high'] - df['open']) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_54'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-08) * df['close_pct_1D'] * df['sent_net_title']
    df['alpha_55'] = df['volume'] * zscore(df['close'], 20) * df['sent_net_content']
    df['alpha_56'] = df['close_pct_1D'] * (1 + df['sent_net_title']) * (df['volume'] / df['volume_mean_30'])
    df['alpha_57'] = df['close_std_5'] * df['close_pct_1D'] * df['sent_net_combined']
    df['alpha_58'] = rank_pct(df['volume_std_30'], 20) * (df['close'] - df['open']) * df['sent_net_title']
    df['alpha_59'] = zscore(df['volume'], 20) * df['close_pct_2D'] * df['sent_net_content']
    df['alpha_60'] = -df['close_pct_1D'] * (df['volume'] > df['volume_mean_30'] * 1.3).astype(int) * (df['sent_net_title'] == -1).astype(int)
    df['alpha_61'] = (df['close'] - df['close'].ewm(span=10).mean()) / df['close'] * df['volume_mean_30'] * df['sent_net_combined']
    df['alpha_62'] = (df['high'] - df['low']) / df['close'] * df['volume'] * df['sent_net_content']
    df['alpha_63'] = rank_pct(df['volume'], 20) * (df['close'] - df['open']) * df['sent_net_title']
    df['alpha_64'] = zscore(df['close_pct_1D'], 20) * (df['volume'] > df['volume_mean_30'] * 1.2).astype(int) * df['sent_net_combined']
    df['alpha_65'] = -df['avg_price_pct_1D'] * df['sent_net_content']
    df['alpha_66'] = (df['volume_ewm_20'] - df['volume_ewm_10']) * df['close_pct_1D'] * df['sent_net_title']
    df['alpha_67'] = (df['close_pct_2D'] - df['close_pct_1D']) * (df['volume'] / df['volume_mean_30']) * df['sent_net_content']
    df['alpha_68'] = (df['close'].rolling(5).max() - df['close']) / df['close'] * df['volume'] * df['sent_net_title']
    df['alpha_69'] = (df['close'] - df['close'].rolling(5).min()) / df['close'] * df['volume'] * df['sent_net_content']
    df['alpha_70'] = zscore(df['avg_price_std_5'], 20) * df['close_pct_1D'] * df['sent_net_combined']
    df['alpha_71'] = (df['volume'] > df['volume_mean_30'] * 1.5).astype(int) * (df['close'] - df['open']) * df['sent_net_content']
    df['alpha_72'] = df['close_pct_1D'] * (1 + df['sent_net_title']) * df['volume_ewm_10']
    df['corr_vol_chg'] = df['volume'].rolling(10).corr(df['close_pct_1D']).fillna(0)
    df['alpha_73'] = df['corr_vol_chg'] * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_74'] = np.where(df['sent_net_title'] == -1, -df['close_pct_1D'], df['close_pct_1D'])
    df['alpha_75'] = df['volume'] * zscore(df['close_std_5'], 20) * df['sent_net_combined']
    df['alpha_76'] = rank_pct(df['close_std_5'], 20) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_77'] = zscore(df['volume_ewm_10'], 20) * (df['close'] - df['open']) * df['sent_net_title']
    df['range_ratio'] = (df['high'] - df['low']) / (df['high'].rolling(5).max() - df['low'].rolling(5).min() + 1e-08)
    df['alpha_78'] = df['range_ratio'] * df['volume'] * df['sent_net_content']
    df['alpha_79'] = df['close_pct_2D'] * df['volume_std_30'] * df['sent_net_content']
    df['alpha_80'] = -df['close_pct_1D'] * (df['volume'] < df['volume_mean_30'] * 0.8).astype(int) * (df['sent_net_content'] == -1).astype(int)
    df['alpha_81'] = df['close_pct_1D'] * (1 + df['sent_net_title']) / (df['avg_price_std_30'] + 1e-08)
    df['alpha_82'] = df['close_pct_1D'] * (df['volume'] - df['volume_mean_30']) * df['sent_net_combined']
    df['alpha_83'] = (df['close'] - df['close'].rolling(5).mean()) * rank_pct(df['volume'], 20) * df['sent_net_content']
    df['alpha_84'] = zscore(df['volume_pct_1D'], 20) * df['close_pct_1D'] * df['sent_net_title']
    df['alpha_85'] = (df['high'] - df['low']) * df['close_pct_1D'] * df['sent_net_content']
    df['alpha_86'] = np.where(df['sent_net_title'] == 1, df['close_pct_1D'], np.where(df['sent_net_title'] == -1, -df['close_pct_1D'], 0))
    df['alpha_87'] = df['volume_ewm_10'] / df['volume_mean_30'] * (df['close'] - df['open']) * df['sent_net_combined']
    df['alpha_88'] = df['close_pct_1D'] * (1 + df['sent_net_content']) * rank_pct(df['volume'], 20)
    df['alpha_89'] = df['close_std_5'] * df['close_pct_1D'] * (df['sent_net_title'] + 0.5)
    df['alpha_90'] = zscore(df['volume'], 20) * (df['close'] - df['close'].shift(1)) * df['sent_net_content']
    df['alpha_91'] = df['close_pct_1D'] * (1 + df['sent_net_combined']) * df['volume_std_30']
    df['alpha_92'] = (df['close_pct_1D'] + df['sent_net_content'] * 0.01) / (df['avg_price_std_5'] + 1e-08)
    df['alpha_93'] = rank_pct(df['close_std_5'], 20) * (df['close'] - df['open']) * df['sent_net_content']
    df['alpha_94'] = df['volume'] * zscore(df['avg_price_pct_1D'], 20) * df['sent_net_title']
    df['alpha_95'] = -df['close_pct_1D'] * (df['volume'] > df['volume_mean_30'] * 1.3).astype(int) * (df['sent_net_content'] == -1).astype(int)
    df['alpha_96'] = (df['close'] - df['close'].rolling(10).max()) / df['close'] * df['volume'] * df['sent_net_combined']
    df['alpha_97'] = zscore(df['close_pct_1D'], 20) * (df['volume_ewm_10'] / (df['volume_std_30'] + 1e-08)) * df['sent_net_content']
    df['alpha_98'] = df['close_pct_1D'] * (df['sent_net_title'] + df['sent_net_content']).abs().clip(0, 1)
    df['alpha_99'] = (df['volume'] - df['volume_ewm_10']) * (df['close'] - df['open']) * df['sent_net_title']
    df['alpha_100'] = (0.5 * df['close_pct_1D'] + 0.3 * df['close_pct_2D'] + 0.2 * df['avg_price_pct_1D']) * (1 + df['sent_net_combined'])
    df.drop(columns=['sent_net_title', 'sent_net_content', 'sent_net_combined', 'volume_pct_1D', 'corr_close_vol', 'corr_vol_chg', 'range_ratio'], inplace=True, errors='ignore')
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for STB completed.')
    return df


def apply_alphas_TCB(df):
    df = df.copy()
    print('Applying alphas for TCB...')
    eps = 1e-08
    net_title = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    net_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    overall_sent = net_title + net_content
    close_ma5 = df['close'].rolling(5).mean()
    close_ma10 = df['close'].rolling(10).mean()
    close_ma20 = df['close'].rolling(20).mean()
    close_std10 = df['close'].rolling(10).std()
    high5 = df['high'].rolling(5).max()
    low5 = df['low'].rolling(5).min()
    range5 = high5 - low5 + eps
    volume_ma5 = df['volume'].rolling(5).mean()
    volume_ma10 = df['volume'].rolling(10).mean()
    df['alpha_1'] = df['close_pct_1D'] * overall_sent
    df['alpha_2'] = df['close_pct_2D'] * net_title
    df['alpha_3'] = (df['close_pct_1D'] - df['close_pct_2D']) * net_content
    df['alpha_4'] = (df['close'] - df['open']) * overall_sent / (df['high'] - df['low'] + eps)
    df['alpha_5'] = df['volume'] / df['volume_mean_30'] * net_title
    df['alpha_6'] = df['volume_std_30'] * df['close_pct_1D'] * net_content
    df['alpha_7'] = df['avg_price_std_5'] * df['close_pct_1D'] * overall_sent
    df['alpha_8'] = df['close_std_5'] * (df['close_pct_1D'] + 0.1 * net_title)
    df['alpha_9'] = (df['close'] - close_ma5) / (df['close'].rolling(5).std() + eps) * overall_sent
    df['alpha_10'] = (high5 - df['close']) / range5 * net_content
    df['alpha_11'] = (df['close'] - low5) / range5 * overall_sent
    df['alpha_12'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * net_title
    df['alpha_13'] = (df['close'] / close_ma20 - 1) * net_content
    df['alpha_14'] = (df['close'] / df['open'] - 1) * overall_sent
    df['alpha_15'] = (df['high'] - df['low']) / df['close'] * net_title
    df['alpha_16'] = df['close_pct_1D'] * df['volume_ewm_10'] / (df['volume_mean_30'] + eps) * overall_sent
    df['alpha_17'] = df['close_std_5'] * df['close_pct_1D'] + 0.5 * net_content
    df['alpha_18'] = (df['close'] - close_ma10) / close_std10 * net_title
    df['alpha_19'] = (df['volume_ewm_20'] - df['volume_mean_30']) / df['volume_std_30'] * overall_sent
    df['alpha_20'] = (df['close_pct_1D'] > 0).astype(float) * df['close_pct_1D'] * net_content
    df['alpha_21'] = (df['close_pct_1D'] < 0).astype(float) * df['close_pct_1D'] * net_title
    df['alpha_22'] = df['avg_price_pct_1D'] * overall_sent
    df['alpha_23'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * net_title
    df['alpha_24'] = df['volume_ewm_10'] * df['close_pct_1D'] * net_content
    df['alpha_25'] = (df['high'] - df['open']) / (df['high'] - df['low'] + eps) * overall_sent
    df['alpha_26'] = (df['close'] - df['low']) / (df['high'] - df['low'] + eps) * net_title
    df['alpha_27'] = (df['open'] - df['close']) / (df['high'] - df['low'] + eps) * net_content
    df['alpha_28'] = (df['volume'] - volume_ma5) / volume_ma5 * overall_sent
    df['alpha_29'] = df['volume'] / volume_ma10 * net_title
    df['alpha_30'] = df['volume_std_30'] * df['close_pct_2D'] * net_content
    df['alpha_31'] = df['avg_price_std_30'] * df['close_pct_1D'] * overall_sent
    df['alpha_32'] = (df['close'] / df['open'] - df['close_pct_1D']) * net_title
    df['alpha_33'] = (df['close'] - close_ma5) / close_ma5 * net_content
    df['alpha_34'] = (df['high'] - df['low']) / df['volume_ewm_10'] * overall_sent
    df['alpha_35'] = (df['close_pct_1D'] > 0).astype(float) * df['volume_std_30'] * net_content
    df['alpha_36'] = (df['close_pct_1D'] < 0).astype(float) * df['avg_price_std_5'] * net_title
    df['alpha_37'] = (df['close'] - low5) / (high5 - low5 + eps) * (net_title + net_content)
    df['alpha_38'] = df['volume_ewm_20'] * df['close_pct_1D'] / (df['volume_mean_30'] + eps) * overall_sent
    df['alpha_39'] = df['close_std_5'] * (df['close'] - df['open']) * net_title
    df['alpha_40'] = (df['volume'] / volume_ma10 - 1) * net_content
    df['alpha_41'] = (df['volume'] - df['volume_ewm_10']) / df['volume_ewm_10'] * overall_sent
    df['alpha_42'] = (df['high'] - df['close']) / (df['close'] - df['low'] + eps) * net_title
    df['alpha_43'] = df['close_pct_1D'] * df['close_std_5'] + 0.2 * net_content
    df['alpha_44'] = (df['avg_price_pct_1D'] - df['close_pct_1D']) * overall_sent
    df['alpha_45'] = (df['close'] - df['open']) * df['volume'] / (df['high'] - df['low'] + eps) * net_title
    df['alpha_46'] = df['volume_std_30'] / (df['volume_mean_30'] + eps) * df['close_pct_1D'] * net_content
    df['alpha_47'] = (df['high'] - df['low']) * df['close_pct_1D'] * overall_sent
    df['alpha_48'] = (df['close'] / close_ma10 - 1) * net_title
    df['alpha_49'] = (df['close'] - df['open']) / df['open'] * overall_sent
    df['alpha_50'] = (df['volume_ewm_10'] - df['volume_mean_30']) / df['volume_std_30'] * net_content
    df['alpha_51'] = df['close_pct_1D'] ** 2 * net_title
    df['alpha_52'] = np.sign(df['close_pct_1D']) * df['volume_std_30'] * net_content
    df['alpha_53'] = (df['avg_price_std_5'] - df['close_std_5']) * overall_sent
    df['alpha_54'] = (df['high'] - df['close']) / (df['high'] - df['low'] + eps) * net_content
    df['alpha_55'] = (df['close'] - df['low']) / (df['high'] - df['low'] + eps) * net_title
    df['alpha_56'] = df['volume_ewm_10'] * df['close_pct_2D'] * overall_sent
    df['alpha_57'] = (df['close'] / df['open'] - 1) * df['volume_ewm_10'] / (df['volume_mean_30'] + eps) * net_title
    df['alpha_58'] = df['close_std_5'] * (df['high'] - df['low']) / df['close'] * net_content
    df['alpha_59'] = (df['close_pct_1D'] > 0).astype(float) * df['avg_price_std_5'] * overall_sent
    df['alpha_60'] = (df['close_pct_1D'] < 0).astype(float) * df['volume_std_30'] * net_title
    df['alpha_61'] = (df['volume'] - volume_ma5) / (df['volume'].rolling(5).std() + eps) * net_content
    df['alpha_62'] = (df['close'] - close_ma20) / close_ma20 * df['volume_ewm_20'] / (df['volume_mean_30'] + eps) * overall_sent
    df['alpha_63'] = (df['close'] - close_ma5) * df['close_pct_1D'] * net_title
    df['alpha_64'] = (df['high'] - df['low']) * df['volume'] / df['close'] * net_content
    df['alpha_65'] = df['avg_price_pct_1D'] ** 2 * overall_sent
    df['alpha_66'] = (df['close_pct_2D'] > 0).astype(float) * df['volume_std_30'] * net_title
    df['alpha_67'] = (df['close_pct_2D'] < 0).astype(float) * df['close_std_5'] * net_content
    df['alpha_68'] = (df['close'] - df['open']) * net_title + df['close_pct_1D'] * net_content
    df['alpha_69'] = df['volume'] / volume_ma5 * (df['close_pct_1D'] + net_title)
    df['alpha_70'] = (df['high'] - df['low']) / (df['close'] + eps) * (net_title + net_content)
    df['alpha_71'] = (df['close'] - close_ma10) * df['volume_ewm_10'] / (df['volume_mean_30'] + eps) * overall_sent
    df['alpha_72'] = df['close_pct_1D'] * df['volume_ewm_20'] / (df['volume_mean_30'] + eps) * net_content
    df['alpha_73'] = (df['avg_price_pct_1D'] > 0).astype(float) * df['avg_price_std_5'] * net_title
    df['alpha_74'] = (df['avg_price_pct_1D'] < 0).astype(float) * df['volume_std_30'] * net_content
    df['alpha_75'] = (df['close'] / close_ma5 - 1) * df['volume_ewm_10'] / (df['volume_mean_30'] + eps) * overall_sent
    df['alpha_76'] = (df['close'] - low5) / (high5 - low5 + eps) * net_title + (high5 - df['close']) / range5 * net_content
    df['alpha_77'] = df['close_std_5'] * (df['close'] - df['open']) * overall_sent
    df['alpha_78'] = (df['volume'] - volume_ma10) / (df['volume'].rolling(10).std() + eps) * net_content
    df['alpha_79'] = df['close_pct_1D'] * df['volume'] / (df['volume_mean_30'] + eps) * net_title
    df['alpha_80'] = (df['close_pct_2D'] - df['avg_price_pct_1D']) * overall_sent
    df['alpha_81'] = (df['close'] - df['open']) * df['volume_ewm_10'] / (df['high'] - df['low'] + eps) * net_title
    df['alpha_82'] = df['volume_std_30'] * (df['close_pct_1D'] + 0.3 * net_content)
    df['alpha_83'] = (df['avg_price_std_30'] > df['avg_price_std_5']).astype(float) * df['close_pct_1D'] * overall_sent
    df['alpha_84'] = (df['close'] - close_ma5) / close_ma5 * net_title + (df['close'] - df['open']) / df['open'] * net_content
    df['alpha_85'] = (df['high'] - df['low']) * df['close_pct_2D'] * net_title
    df['alpha_86'] = (df['volume'] / volume_ma5 - 1) * (df['close'] - df['open']) / (df['high'] - df['low'] + eps) * overall_sent
    df['alpha_87'] = df['close_pct_1D'] * df['volume_ewm_10'] / (volume_ma5 + eps) * net_content
    df['alpha_88'] = (df['close'] - low5) / range5 * df['volume_std_30'] * net_title
    df['alpha_89'] = (high5 - df['close']) / range5 * df['volume_ewm_20'] * net_content
    df['alpha_90'] = (df['avg_price_pct_1D'] - df['close_pct_1D']) * df['volume_mean_30'] / (df['volume_std_30'] + eps) * overall_sent
    df['alpha_91'] = df['close_pct_1D'] * df['close_std_5'] + net_title * 0.1
    df['alpha_92'] = (df['close'] / df['open'] - 1) * (df['volume'] / df['volume_ewm_10']) * net_content
    df['alpha_93'] = df['close_pct_2D'] * df['volume_ewm_20'] / (df['volume_mean_30'] + eps) * overall_sent
    df['alpha_94'] = (df['close'] - close_ma10) * df['close_std_5'] / (df['close'] + eps) * net_title
    df['alpha_95'] = df['avg_price_std_30'] * (df['high'] - df['low']) / (df['close'] + eps) * net_content
    df['alpha_96'] = (df['volume'] - volume_ma10) * df['close_pct_1D'] / (df['volume_mean_30'] + eps) * overall_sent
    df['alpha_97'] = (df['close'] - df['open']) * df['volume_std_30'] * net_content
    df['alpha_98'] = (df['volume_ewm_10'] - volume_ma5) / volume_ma5 * net_title
    df['alpha_99'] = (df['close_pct_1D'] > 0).astype(float) * (df['close'] - low5) / range5 * net_content
    df['alpha_100'] = (df['close_pct_1D'] < 0).astype(float) * (high5 - df['close']) / range5 * net_title
    for col in df.filter(like='alpha_').columns:
        df[col] = df[col].fillna(0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for TCB completed.')
    return df


def apply_alphas_TPB(df):
    df = df.copy()
    print('Applying alphas for TPB...')
    df['title_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['alpha_1'] = df['close_pct_1D'] * df['title_net']
    df['alpha_2'] = df['close_pct_1D'] * df['content_net']
    df['alpha_3'] = df['close_std_5'] * df['close_pct_1D'] * df['content_net']
    df['alpha_4'] = df['volume'] / df['volume_mean_30'] * df['close_pct_1D'] * df['title_net']
    df['alpha_5'] = (df['high'] - df['low']) * df['content_net']
    df['alpha_6'] = df['close_pct_2D'] * (1 + 0.5 * df['title_net'])
    df['alpha_7'] = -df['close_pct_1D'] * (df['content_net'] == -1).astype(int)
    df['alpha_8'] = (df['volume'] - df['volume_mean_30']) * df['title_net']
    df['alpha_9'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['content_net']
    df['alpha_10'] = df['avg_price_std_30'] * df['content_net']
    df['alpha_11'] = (df['volume'] / df['volume_mean_30'] - 1) * df['close_pct_1D'] * df['title_net']
    df['alpha_12'] = (df['close'] - df['open']) * (df['content_net'] != 0).astype(int)
    df['alpha_13'] = df['avg_price_pct_1D'] * df['title_net']
    df['alpha_14'] = df['close_std_5'] * (df['volume'] / df['volume_mean_30']) * df['content_net']
    df['alpha_15'] = np.sign(df['close_pct_1D']) * df['content_net']
    df['alpha_16'] = (df['close_pct_2D'] - df['close_pct_1D']) * df['title_net']
    df['alpha_17'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * df['close_pct_1D'] * df['content_net']
    df['alpha_18'] = df['close_pct_1D'] + 0.1 * df['content_net']
    df['alpha_19'] = -df['close_pct_1D'] * (df['title_net'] != 0).astype(int)
    df['alpha_20'] = df['close_std_5'] * df['volume_ewm_10'] * df['content_net']
    df['alpha_21'] = (df['high'] - df['low']) / df['close'] * df['content_net']
    df['alpha_22'] = (df['volume'] - df['volume_mean_30'] > df['volume_std_30']).astype(int) * df['title_net']
    df['alpha_23'] = df['close_pct_1D'] * (df['close_std_5'] / df['avg_price_std_30']) * df['content_net']
    df['alpha_24'] = (df['close'] - df['close'].shift(2)) * df['title_net']
    df['alpha_25'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['content_net']
    df['alpha_26'] = (df['low'] - df['close'].shift(1)) * df['title_net']
    df['alpha_27'] = (df['high'] - df['close'].shift(1)) * df['content_net']
    df['alpha_28'] = (df['avg_price_std_30'] - df['avg_price_std_5']) * df['title_net']
    df['alpha_29'] = (df['volume'] / df['volume_ewm_20'] - 1) * df['close_pct_1D'] * df['content_net']
    df['alpha_30'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * df['title_net']
    df['alpha_31'] = df['close_pct_1D'] * df['close_std_5'] * df['content_net']
    df['alpha_32'] = df['avg_price_pct_1D'] * (1 + df['title_net'])
    df['alpha_33'] = np.abs(df['close_pct_1D']) * np.sign(df['content_net'] + 0.001)
    df['alpha_34'] = (df['volume_ewm_10'] - df['volume_ewm_10'].shift(1)) * df['title_net']
    df['alpha_35'] = df['close_std_5'] / df['avg_price_std_30'] * df['content_net']
    df['alpha_36'] = (df['high'] - df['low']) / df['volume'] * df['content_net']
    df['alpha_37'] = (df['close_pct_2D'] - df['close_pct_1D']) * df['title_net']
    df['alpha_38'] = (df['volume_ewm_20'] - df['volume_mean_30']) * df['close_std_5'] * df['content_net']
    df['alpha_39'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 0.001) * df['title_net']
    df['alpha_40'] = df['close_pct_1D'] * df['volume_std_30'] * df['content_net']
    df['alpha_41'] = df['close_pct_1D'] * (df['title_net'] > 0).astype(int)
    df['alpha_42'] = (df['volume'] - df['volume_ewm_10']) * df['close_pct_1D'] * df['content_net']
    df['alpha_43'] = df['avg_price_std_30'] / df['close'] * df['title_net']
    df['alpha_44'] = (df['volume'] / df['volume_mean_30'] - df['volume'] / df['volume_ewm_20']) * df['content_net']
    df['alpha_45'] = df['avg_price_pct_1D'] + 0.05 * df['title_net']
    df['alpha_46'] = df['close_pct_1D'].rank() * df['content_net']
    df['alpha_47'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * df['title_net']
    df['alpha_48'] = df['close_pct_1D'] * (1 + df['content_net'])
    df['alpha_49'] = (df['high'] - df['open'] - (df['open'] - df['low'])) * df['title_net']
    df['alpha_50'] = (df['volume_ewm_10'] / df['volume_ewm_20'] - 1) * df['content_net']
    df['alpha_51'] = df['close_pct_1D'] * (1 - 2 * (df['content_net'] < 0).astype(int))
    df['alpha_52'] = df['close_pct_2D'] * df['volume_std_30'] * df['title_net']
    df['alpha_53'] = (df['close'] - df['open']) / df['open'] * df['content_net']
    df['alpha_54'] = df['close_std_5'] * (df['volume'] - df['volume_mean_30']) * df['title_net']
    df['alpha_55'] = df['close_pct_1D'] * (df['content_net'] == 1).astype(int)
    df['alpha_56'] = (df['avg_price_std_5'] - df['avg_price_std_30']) * df['content_net']
    df['alpha_57'] = (df['volume_ewm_10'] / df['volume_ewm_20'] - df['volume_mean_30'] / df['volume_ewm_20']) * df['title_net']
    df['alpha_58'] = (df['close'] - df['close'].rolling(30).mean()) * df['content_net']
    df['alpha_59'] = df['close_pct_1D'] * (1 - np.abs(df['title_net']))
    df['alpha_60'] = df['volume'] * ((df['close_pct_1D'] - df['close_pct_1D'].mean()) / df['close_pct_1D'].std()) * df['content_net']
    df['alpha_61'] = (df['high'] - df['low']) / df['volume_mean_30'] * df['title_net']
    df['alpha_62'] = df['close_std_5'] / (np.abs(df['close_pct_1D']) + 0.001) * df['content_net']
    df['alpha_63'] = (df['volume'] > df['volume_mean_30'] + df['volume_std_30']).astype(int) * df['content_net']
    df['alpha_64'] = df['close_pct_1D'] * (df['avg_price_std_30'] / df['close_std_5']) * df['title_net']
    df['alpha_65'] = df['close_pct_2D'] + 0.1 * df['content_net']
    df['alpha_66'] = df['avg_price_pct_1D'] * df['volume_std_30'] * df['title_net']
    df['alpha_67'] = (df['volume_ewm_10'] - df['volume_ewm_20']) / df['volume_mean_30'] * df['content_net']
    df['alpha_68'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 0.001) * df['title_net']
    df['alpha_69'] = df['close_pct_1D'] / (df['close_std_5'] + 0.001) * df['content_net']
    df['alpha_70'] = (df['volume'] - df['volume_ewm_10']) * (df['content_net'] != 0).astype(int)
    df['alpha_71'] = (df['close_pct_1D'] + df['close_pct_1D'].shift(1)) * df['title_net']
    df['alpha_72'] = (df['close'] - df['high'].rolling(5).max()).shift(1) * df['content_net']
    df['alpha_73'] = (df['volume'] - df['volume_mean_30']) / df['close_std_5'] * df['title_net']
    df['alpha_74'] = df['close_pct_2D'] * (1 + 0.5 * df['content_net'])
    df['alpha_75'] = (df['close'] - df['open']) * ((df['volume'] - df['volume_mean_30']) / df['volume_std_30']) * df['title_net']
    df['alpha_76'] = df['avg_price_pct_1D'] * (df['title_net'] != 0).astype(int)
    df['alpha_77'] = (df['open'] - df['close'].shift(1)) * df['content_net']
    df['alpha_78'] = (df['volume_ewm_20'] - df['volume_mean_30']) * df['close_pct_1D'] * df['content_net']
    df['alpha_79'] = df['close_std_5'] / (np.abs(df['close_pct_1D']) + 0.001) * df['title_net']
    df['alpha_80'] = (df['close'] - df['open'] + (df['high'] - df['low'])) * df['content_net']
    df['alpha_81'] = (df['volume'] / df['volume_ewm_10'] - 1) * df['title_net']
    df['alpha_82'] = np.sign(df['close_pct_1D']) * np.abs(df['volume'] - df['volume_mean_30']) * df['content_net']
    df['alpha_83'] = df['close_std_5'] * (df['volume'] / df['volume_mean_30'] - 1) * df['title_net']
    df['alpha_84'] = df['close_pct_2D'] * df['content_net']
    df['alpha_85'] = df['avg_price_std_30'] / df['volume_ewm_10'] * df['title_net']
    df['alpha_86'] = (df['close'] - df['low'].rolling(5).min()).shift(1) * df['content_net']
    df['alpha_87'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * df['close_pct_1D'] * df['title_net']
    df['alpha_88'] = (df['high'] - df['low']) * (df['volume'] / df['volume_mean_30']) * df['content_net']
    df['alpha_89'] = df['close_pct_1D'] / (df['close_pct_2D'] + 0.001) * df['title_net']
    df['alpha_90'] = df['close_pct_1D'] * df['volume'] * df['content_net']
    df['alpha_91'] = (df['close'] - df['open']) / df['volume'] * df['title_net']
    df['alpha_92'] = df['close_std_5'] * (df['volume_ewm_10'] - df['volume_mean_30']) * df['content_net']
    df['alpha_93'] = df['avg_price_pct_1D'] * df['title_net'] ** 2
    df['alpha_94'] = (df['volume'] - df['volume_ewm_20']) / df['volume_std_30'] * df['close_pct_1D'] * df['content_net']
    df['alpha_95'] = (df['high'] - df['low']) / (np.abs(df['close'] - df['open']) + 0.001) * df['title_net']
    df['alpha_96'] = df['close_pct_1D'] * (1 + 0.5 * np.abs(df['content_net']))
    df['alpha_97'] = ((df['volume'] > df['volume_mean_30'] + df['volume_std_30']) & (df['close'] > df['open'])).astype(int) * df['title_net']
    df['alpha_98'] = df['close_pct_2D'] * df['close_std_5'] * df['content_net']
    df['alpha_99'] = (df['volume'] / df['volume_mean_30'] - 1) ** 2 * np.sign(df['close_pct_1D']) * df['title_net']
    df['alpha_100'] = df['close_pct_1D'] * (1 + df['content_net']) * df['volume_std_30']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for TPB completed.')
    return df


def apply_alphas_VBB(df):
    df = df.copy()
    print('Applying alphas for VBB...')
    df['net_title'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['combined_sent'] = df['net_title'] + df['net_content']
    df['daily_range'] = df['high'] - df['low']
    df['daily_ret_raw'] = df['close'].pct_change()
    df['volume_ratio30'] = df['volume'] / df['volume_mean_30']
    df['volume_ratio10'] = df['volume'] / df['volume_ewm_10']
    df['volume_ratio20'] = df['volume'] / df['volume_ewm_20']
    df['volume_z30'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30']
    df['close_z5'] = (df['close'] - df['close'].rolling(5).mean()) / df['close_std_5']
    df['avgprc_z5'] = ((df['high'] + df['low'] + df['close']) / 3 - ((df['high'] + df['low'] + df['close']) / 3).rolling(5).mean()) / df['avg_price_std_5']
    df['ret_5d'] = df['close'].pct_change(5)
    df.fillna(method='bfill', inplace=True)
    df.fillna(0, inplace=True)

    def b1():
        return df['close_pct_1D']

    def b2():
        return df['close_pct_2D']

    def b3():
        return -df['close_pct_1D']

    def b4():
        return df['avg_price_pct_1D']

    def b5():
        return df['daily_ret_raw']

    def b6():
        return df['daily_range'] / df['close']

    def b7():
        return df['volume_ratio30']

    def b8():
        return df['volume_ratio10']

    def b9():
        return df['volume_ratio20']

    def b10():
        return df['volume_z30']

    def b11():
        return df['close_std_5']

    def b12():
        return df['avg_price_std_5']

    def b13():
        return df['close_std_5'] - df['avg_price_std_5']

    def b14():
        return (df['close'] - df['open']) / df['open']

    def b15():
        return (df['high'] - df['low']) / df['close']

    def b16():
        return df['close_z5']

    def b17():
        return df['avgprc_z5']

    def b18():
        return (df['volume'] > df['volume_mean_30']).astype(int) * 2 - 1

    def b19():
        return (df['close_pct_1D'] > 0).astype(int) * 2 - 1

    def b20():
        return df['ret_5d']
    bases = [b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20]
    mods = [lambda df: df['combined_sent'], lambda df: df['net_title'], lambda df: df['net_content'], lambda df: df['combined_sent'] * df['net_title'], lambda df: df['combined_sent'] + df['net_content']]
    alpha_num = 0
    for base_func in bases:
        for mod_func in mods:
            alpha_num += 1
            base_series = base_func()
            mod_series = mod_func(df)
            alpha = base_series * mod_series
            alpha = alpha.fillna(0)
            df[f'alpha_{alpha_num}'] = alpha
    for col in df.columns:
        if col.startswith('alpha_'):
            m, s = (df[col].mean(), df[col].std())
            if s != 0:
                df[col] = (df[col] - m) / s
            else:
                df[col] = 0
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VBB completed.')
    return df


def apply_alphas_VCB(df):
    df = df.copy()
    print('Applying alphas for VCB...')
    df['title_net'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['combined_net'] = df['title_net'] + df['content_net']
    df['any_pos'] = (df['title_sent_pos_disc'] == 1) | (df['content_sent_pos_disc'] == 1)
    df['any_neg'] = (df['title_sent_neg_disc'] == -1) | (df['content_sent_neg_disc'] == -1)
    df['alpha_1'] = df['close_pct_1D'] * df['combined_net']
    df['alpha_2'] = (df['volume'] / df['volume_mean_30'] - 1) * df['title_net']
    df['alpha_3'] = df['close_std_5'] * df['content_net']
    df['alpha_4'] = -df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_5'] = (df['close'] / df['close'].rolling(5).mean() - 1) * df['combined_net']
    df['alpha_6'] = (df['volume'] / df['volume_ewm_10'] - 1) * df['any_neg'].astype(int)
    df['alpha_7'] = df['close_pct_2D'] * (df['title_net'] + 0.5 * df['content_net'])
    df['alpha_8'] = (df['high'] - df['low']) / df['close'] * df['combined_net']
    df['alpha_9'] = (df['volume_ewm_10'] / df['volume_ewm_20'] - 1) * df['title_sent_neg_disc']
    df['alpha_10'] = df['close_pct_1D'] / df['close_std_5'].replace(0, np.nan) * df['content_sent_pos_disc']
    df['alpha_11'] = (df['close'] / df['open'] - 1) * df['combined_net']
    df['alpha_12'] = (df['volume'] / df['volume_mean_30'] > 1.2).astype(int) * df['title_net']
    df['alpha_13'] = df['avg_price_pct_1D'] * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['close_z5'] = (df['close'] - df['close'].rolling(5).mean()) / df['close'].rolling(5).std().replace(0, np.nan)
    df['alpha_14'] = df['close_z5'] * df['combined_net']
    df['alpha_15'] = df['volume_std_30'] / df['volume_mean_30'] * df['content_net']
    df['alpha_16'] = np.where(df['any_pos'], df['close_pct_1D'], np.where(df['any_neg'], -df['close_pct_1D'], 0))
    df['alpha_17'] = df['close_pct_1D'] * df['volume'] / df['volume_mean_30'] * df['title_net']
    df['alpha_18'] = ((df['close'] - df['high'].rolling(10).min()) / (df['high'].rolling(10).max() - df['high'].rolling(10).min() + 1e-09) - 0.5) * df['combined_net']
    df['alpha_19'] = -df['close_pct_1D'] * (df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_20'] = (df['close_pct_1D'] + 0.5 * (df['volume'] / df['volume_ewm_10'] - 1)) * df['combined_net']
    df['vol_low'] = (df['close_std_5'] < df['close_std_5'].rolling(10).mean()).astype(int)
    df['alpha_21'] = df['vol_low'] * df['combined_net']
    df['alpha_22'] = (df['volume'] > df['volume_mean_30']).astype(int) * df['content_sent_neg_disc']
    df['alpha_23'] = ((df['close'] - df['low'].rolling(5).min()) / (df['high'].rolling(5).max() - df['low'].rolling(5).min() + 1e-09) - 0.5) * df['title_net']
    df['alpha_24'] = (df['close_pct_1D'] - df['close_pct_1D'].shift(1)) * df['combined_net']
    df['corr_vol_close'] = df['volume'].rolling(5).corr(df['close']).replace(np.nan, 0)
    df['alpha_25'] = df['corr_vol_close'] * df['combined_net']
    df['alpha_26'] = df['close_pct_1D'] + 0.01 * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_27'] = (df['volume_ewm_10'] / df['volume_ewm_20'] - 1) * df['content_net']
    df['alpha_28'] = df['avg_price_std_5'] / df['avg_price_std_30'].replace(0, np.nan) * df['combined_net']
    df['alpha_29'] = 1 / (df['close_std_5'] + 1) * df['combined_net']
    df['alpha_30'] = ((df['close'] > df['high'].rolling(10).max().shift(1)) & (df['combined_net'] > 0)).astype(int)
    df['alpha_31'] = -(df['close'] - df['close'].rolling(20).mean()) / df['close'].rolling(20).std().replace(0, np.nan) * df['combined_net']
    df['vol_z30'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'].replace(0, np.nan)
    df['alpha_32'] = df['vol_z30'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_33'] = (df['close'] / df['close'].shift(1) - 1) * (df['any_pos'].astype(int) - df['any_neg'].astype(int))
    df['alpha_34'] = df['avg_price_pct_1D'] * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_35'] = (df['volume'] / df['volume'].rolling(10).mean() - 1) * df['combined_net']
    df['ewma_close10'] = df['close'].ewm(span=10, adjust=False).mean()
    df['alpha_36'] = (df['close'] / df['ewma_close10'] - 1) * df['combined_net']
    df['alpha_37'] = -(df['volume'] / df['volume_mean_30'] - 1) * df['title_net']
    df['alpha_38'] = (df['close_pct_1D'] > 0).astype(int) * df['title_sent_pos_disc'] - (df['close_pct_1D'] < 0).astype(int) * df['title_sent_neg_disc']
    df['alpha_39'] = (df['close_std_5'] / df['close_std_5'].rolling(10).mean() - 1) * df['combined_net']
    df['alpha_40'] = (df['high'] - df['low']) / (df['close'] + 1e-09) * df['combined_net']
    df['alpha_41'] = df['close_pct_1D'] * (df['title_net'].shift(1) + df['content_net'].shift(1))
    df['alpha_42'] = (df['volume'] > 1.5 * df['volume_mean_30']).astype(int) * df['title_sent_neg_disc']
    df['alpha_43'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['content_net']
    df['alpha_44'] = df['close'].pct_change(5) * (1 + 0.5 * df['combined_net'])
    df['alpha_45'] = (df['volume_std_30'] - df['volume'].rolling(30).mean()) * df['title_net']
    df['alpha_46'] = np.where(df['any_pos'], 1, np.where(df['any_neg'], -1, 0)) * df['close_pct_2D']
    df['alpha_47'] = (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-09) * df['combined_net']
    df['alpha_48'] = (df['volume_ewm_10'] / df['volume'] - 1) * df['combined_net']
    df['alpha_49'] = df['close_pct_1D'].rolling(5).max() * df['title_net']
    df['alpha_50'] = np.where(df['combined_net'] > 0, df['close_pct_1D'] / (df['close_std_5'] + 1e-09), 0)
    df['alpha_51'] = df['volume'] * (1 + 0.1 * df['combined_net'])
    df['alpha_52'] = -df['close_pct_1D'] * df['content_sent_pos_disc']
    df['alpha_53'] = (df['close_pct_2D'] + df['close_pct_1D']) * df['combined_net']
    df['alpha_54'] = df['volume'] / df['volume_mean_30'] * df['combined_net']
    df['alpha_55'] = (df['high'] - df['low']) / df['avg_price_std_5'].replace(0, np.nan) * df['combined_net']
    df['alpha_56'] = df['volume'].rolling(5).corr(df['combined_net']).replace(np.nan, 0) * 100
    df['alpha_57'] = df['close_pct_1D'] + 0.02 * (df['title_sent_pos_disc'].shift(1) - df['title_sent_neg_disc'].shift(1))
    df['alpha_58'] = (df['volume'] < 0.5 * df['volume_mean_30']).astype(int) * df['title_sent_pos_disc']
    df['alpha_59'] = df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_60'] = (df['volume'] / df['volume'].shift(1) - 1) * (df['any_pos'].astype(int) - df['any_neg'].astype(int))
    df['alpha_61'] = df['close_pct_1D'].ewm(span=5).mean() * df['combined_net']
    df['alpha_62'] = -(df['close_std_5'] - df['close_std_5'].rolling(10).mean()) * df['combined_net']
    df['alpha_63'] = (df['close'] - df['open']) / (df['avg_price_std_5'] + 1e-09) * df['combined_net']
    df['alpha_64'] = (df['volume'] - df['volume'].rolling(10).min()) / (df['volume'].rolling(10).max() - df['volume'].rolling(10).min() + 1e-09) * df['combined_net']
    df['alpha_65'] = (df['close_pct_1D'].abs() > 0.01).astype(int) * df['combined_net']
    df['alpha_66'] = df['close_pct_1D'] * df['content_sent_neg_disc'] * -1
    df['alpha_67'] = (df['volume_ewm_10'] > df['volume_mean_30']).astype(int) * df['any_neg'].astype(int)
    df['alpha_68'] = (df['close'] / df['open'] > 1).astype(int) * df['title_sent_pos_disc'] - (df['close'] / df['open'] < 1).astype(int) * df['title_sent_neg_disc']
    df['close_skew5'] = df['close'].rolling(5).skew().replace(np.nan, 0)
    df['alpha_69'] = df['close_skew5'] * df['combined_net']
    df['alpha_70'] = (df['volume'] / df['volume_ewm_10'] - 1) * df['combined_net']
    df['alpha_71'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * (df['title_sent_neg_disc'] - df['title_sent_pos_disc'])
    df['alpha_72'] = (df['close_std_5'] < 0.2).astype(int) * df['content_sent_pos_disc']
    df['alpha_73'] = df['close_pct_1D'] + 0.01 * df['combined_net']
    df['alpha_74'] = -(df['volume'] - df['volume_mean_30']) * df['combined_net']
    df['alpha_75'] = np.sign(df['close_pct_1D']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_76'] = (df['high'] - df['low']) / (df['avg_price_std_5'] + 1e-09) * df['combined_net']
    df['alpha_77'] = df['volume'].pct_change() * df['combined_net']
    df['alpha_78'] = (df['high'] - df['low']) * df['combined_net']
    df['alpha_79'] = (df['close'] - df['close'].rolling(5).median()) * df['combined_net']
    df['alpha_80'] = (df['volume'] > 1.3 * df['volume_mean_30']).astype(int) * df['content_sent_pos_disc']
    df['alpha_81'] = (df['close_pct_1D'] - df['close_pct_1D'].rolling(5).mean()) * df['combined_net']
    df['alpha_82'] = (df['close'] - df['low'].rolling(10).min()) / (df['high'].rolling(10).max() - df['low'].rolling(10).min() + 1e-09) * df['combined_net']
    df['alpha_83'] = np.where(df['any_pos'], df['volume_ewm_10'] - df['volume_mean_30'], 0)
    df['close_kurt5'] = df['close'].rolling(5).kurt().replace(np.nan, 0)
    df['alpha_84'] = df['close_kurt5'] * df['combined_net']
    df['alpha_85'] = (df['close_pct_1D'] < -0.01).astype(int) * df['title_sent_pos_disc'] - (df['close_pct_1D'] > 0.01).astype(int) * df['title_sent_neg_disc']
    df['alpha_86'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['combined_net']
    df['alpha_87'] = (df['close_pct_1D'] * df['close_pct_1D'].shift(1) > 0).astype(int) * df['combined_net']
    df['alpha_88'] = (df['volume'] - df['volume_mean_30']) / df['volume_std_30'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'].abs())
    df['alpha_89'] = df['close_std_5'] / df['close_std_5'].rolling(20).mean().replace(0, np.nan) * df['content_net']
    df['alpha_90'] = (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-09) * df['combined_net']
    df['alpha_91'] = (df['volume_ewm_10'] - df['volume'].rolling(10).mean()) * df['title_net']
    df['alpha_92'] = (df['close'] - df['high'].rolling(5).max()) * df['combined_net']
    df['alpha_93'] = np.where(df['title_net'] != 0, df['close_pct_1D'] * df['title_net'], df['avg_price_pct_1D'])
    df['alpha_94'] = (df['volume'] - df['volume'].shift(1)) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_95'] = (df['close'].ewm(span=3).mean() - df['close'].ewm(span=10).mean()) * df['combined_net']
    df['alpha_96'] = df['avg_price_std_5'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_97'] = df['close_pct_1D'].shift(-1) * (df['any_pos'].astype(int) - df['any_neg'].astype(int))
    df['alpha_98'] = (df['volume'] > df['volume_mean_30'] + 2 * df['volume_std_30']).astype(int) * df['combined_net']
    df['alpha_99'] = -df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']) - df['close_pct_1D'] * (df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_100'] = (df['close_pct_1D'] + 0.1 * df['close_pct_2D']) * df['combined_net']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VCB completed.')
    return df


def apply_alphas_VIB(df):
    df = df.copy()
    print('Applying alphas for VIB...')

    def zscore(series):
        return (series - series.mean()) / series.std()

    def rank(series):
        return series.rank(pct=True)
    df['alpha_1'] = df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_std_5'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_3'] = (df['volume'] / df['volume_mean_30'] - 1) * (df['title_sent_neg_disc'] * -1)
    df['alpha_4'] = -df['close_pct_1D'] * (df['content_sent_pos_disc'] + 1e-09)
    df['alpha_5'] = (df['open'] / df['close'].shift(1) - 1) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_6'] = (df['volume'] - df['volume_ewm_10']) / (df['volume_ewm_10'] + 1) * df['content_sent_neg_disc']
    df['alpha_7'] = (df['close_pct_1D'] - df['close_pct_1D'].shift(1)) * df['title_sent_pos_disc']
    df['alpha_8'] = df['close_std_5'] / (df['avg_price_std_30'] + 1e-09) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_9'] = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-09) * df['title_sent_pos_disc']
    df['alpha_10'] = -(df['high'] - df['low']) / (df['close'] + 1e-09) * df['content_sent_neg_disc']
    df['alpha_11'] = rank(df['close_pct_1D']) * (1 + df['content_sent_pos_disc'] + df['title_sent_pos_disc'])
    df['alpha_12'] = (df['close'] - df['low'] - (df['high'] - df['close'])) / (df['high'] - df['low'] + 1e-09) * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_13'] = 1 / (df['close_std_5'] + 1e-09) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_14'] = df['close'] / df['close'].rolling(5).mean() * df['title_sent_neg_disc']
    df['alpha_15'] = (df['volume'] / df['volume_ewm_20'] - 1) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_16'] = df['close_pct_2D'] * df['content_sent_neg_disc']
    df['alpha_17'] = -(df['close_std_5'] / (df['avg_price_std_30'] + 1e-09) - 1) * df['content_sent_pos_disc']
    df['alpha_18'] = df['close'] * df['volume'] / (df['close'].rolling(5).mean() * df['volume'].rolling(5).mean() + 1e-09) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_19'] = (df['high'] - df['low']) / (df['close'] + 1e-09) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_20'] = df['volume_ewm_10'] / df['volume_ewm_20'] * df['content_sent_neg_disc']
    df['alpha_21'] = rank(df['close_pct_1D']) * df['content_sent_pos_disc']
    df['alpha_22'] = df['avg_price_std_5'] * (df['title_sent_neg_disc'] * -1)
    df['alpha_23'] = df['volume'] * df['close_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_24'] = (df['close'] / df['open'] - 1) * df['title_sent_pos_disc']
    df['alpha_25'] = zscore(df['volume']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_26'] = df['avg_price_std_5'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_27'] = (df['close'] - df['close'].rolling(10).mean()) * (df['volume'] / df['volume_mean_30'] - 1) * df['content_sent_neg_disc']
    df['alpha_28'] = 1 / (df['avg_price_std_30'] + 1e-09) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    close_z = zscore(df['close'])
    vol_z = zscore(df['volume'])
    df['alpha_29'] = close_z * vol_z * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_30'] = df['close_pct_1D'] * (1 - df['close_std_5'] / (df['close_std_5'].max() + 1e-09)) * df['title_sent_pos_disc']
    df['alpha_31'] = rank(df['volume']) * (df['title_sent_neg_disc'] * -1)
    df['alpha_32'] = (df['close_pct_2D'] - df['close_pct_2D'].shift(1)) * df['content_sent_pos_disc']
    df['alpha_33'] = (df['high'] / df['low'] - 1) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_34'] = df['close_std_5'] * df['volume_std_30'] * df['title_sent_neg_disc']
    df['alpha_35'] = df['avg_price_pct_1D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_36'] = df['volume'] / (df['close'] + 1e-09) * df['content_sent_pos_disc']
    df['alpha_37'] = 1 / (df['close_std_5'] + 1e-09) * (df['content_sent_neg_disc'] * -1)
    df['alpha_38'] = (df['volume_ewm_10'] - df['volume_ewm_20']) / (df['volume_ewm_20'] + 1e-09) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    five_day_range = df['high'].rolling(5).max() - df['low'].rolling(5).min()
    df['alpha_39'] = (df['close'] - df['low'].rolling(5).min()) / (five_day_range + 1e-09) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_40'] = (df['volume'] - df['volume_mean_30']) ** 3 / (df['volume_std_30'] ** 3 + 1e-09) * df['title_sent_neg_disc']
    df['alpha_41'] = zscore(df['close']) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_42'] = df['close_pct_1D'] * df['volume'] * df['content_sent_neg_disc']
    df['alpha_43'] = (df['avg_price_pct_1D'] - df['close_pct_1D']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_44'] = df['close_std_5'] / (df['avg_price_std_5'] + 1e-09) * df['close_pct_1D'] * df['content_sent_pos_disc']
    df['alpha_45'] = df['volume'].rolling(5).sum() / df['volume_mean_30'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_46'] = df['close_pct_1D'] * np.sign(df['close_std_5'] - df['close_std_5'].rolling(20).mean()) * df['title_sent_neg_disc']
    df['alpha_47'] = 1 / (df['volume_std_30'] + 1e-09) * df['title_sent_pos_disc']
    df['alpha_48'] = df['close'] * df['volume'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_49'] = (close_z * vol_z).rolling(5).mean() * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_50'] = df['close_std_5'] * df['close'] * (df['content_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_51'] = (df['close'] / df['close'].shift(5) - 1) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_52'] = (df['high'] - df['low']) / (df['volume'] + 1e-09) * (df['title_sent_neg_disc'] * -1)
    df['alpha_53'] = (df['high'] / df['open'] - 1) * df['content_sent_pos_disc']
    df['alpha_54'] = (df['close'] - df['open']) * df['volume'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_55'] = df['avg_price_std_30'] * (df['content_sent_neg_disc'] + df['title_sent_neg_disc'])
    df['alpha_56'] = rank(df['close_pct_2D']) * (df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_57'] = (df['high'] - df['low']) / (df['close'] + 1e-09) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_58'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_59'] = df['volume'] * (1 - df['close_std_5'] / df['close']) * df['title_sent_pos_disc']
    df['alpha_60'] = (df['close'] - df['close'].ewm(span=10).mean()) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_61'] = df['close_pct_1D'] * df['volume'] / (df['close_std_5'] + 1e-09) * df['content_sent_neg_disc']
    df['alpha_62'] = (df['open'] / df['close'].shift(1) - 1) * df['title_sent_pos_disc']
    df['alpha_63'] = rank(df['close'] * df['volume']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_64'] = df['close_std_5'] * df['close_pct_2D'] * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_65'] = df['volume'] * (df['close'] - df['low']) / (df['high'] - df['low'] + 1e-09) * (df['title_sent_neg_disc'] * -1)
    df['alpha_66'] = rank(df['close'] / df['close'].rolling(10).mean()) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_67'] = df['close'] * df['volume'] * df['close_std_5'] * df['content_sent_pos_disc']
    df['alpha_68'] = df['close_pct_1D'] / (df['close_std_5'] + 1e-09) * df['title_sent_neg_disc']
    df['alpha_69'] = (df['volume'] - df['volume_ewm_20']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_70'] = 1 / (df['high'] - df['open'] + 1e-09) * df['title_sent_pos_disc']
    df['alpha_71'] = df['close_pct_1D'] * (1 - np.abs(df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    df['alpha_72'] = (df['close'] / df['volume'].shift(1) + 1e-09) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_73'] = df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-09) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_74'] = df['close'] * df['volume'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_75'] = -df['close_pct_1D'] * df['content_sent_neg_disc']
    df['alpha_76'] = df['volume'] * (df['close'] - df['open']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_77'] = rank(df['volume'].rolling(5).mean()) * (df['title_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_78'] = df['close_std_5'] / (df['volume'] + 1e-09) * df['title_sent_neg_disc']
    df['alpha_79'] = (df['close'] / df['close'].shift(10) - 1) * df['title_sent_pos_disc']
    df['alpha_80'] = (df['high'] - df['low']) * df['volume'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_81'] = zscore(df['close']) * zscore(df['volume']) * (df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_82'] = df['close_pct_2D'] / (df['close_std_5'] + 1e-09) * df['content_sent_neg_disc']
    df['alpha_83'] = df['volume'] * (df['high'] - df['low']) / (df['close'] + 1e-09) * df['title_sent_pos_disc']
    df['alpha_84'] = (df['close_std_5'] - df['avg_price_std_30']) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_85'] = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-09) * df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_86'] = df['close'] * df['avg_price_std_5'] * df['content_sent_pos_disc']
    df['alpha_87'] = -(df['open'] - df['close']) * df['title_sent_neg_disc']
    df['alpha_88'] = (df['volume'] / df['volume'].shift(5) - 1) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_89'] = rank(df['avg_price_std_30']) * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_90'] = df['volume'] * (df['close'] - df['low'] - (df['high'] - df['close'])) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_91'] = (df['close_pct_2D'] - df['close_pct_1D']) * df['content_sent_pos_disc']
    df['alpha_92'] = 1 / (df['close'] * df['volume'] + 1e-09) * (df['title_sent_neg_disc'] * -1)
    df['alpha_93'] = df['close_pct_1D'] * df['volume'] * (1 - df['avg_price_std_5']) * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])
    df['alpha_94'] = df['volume'] / (df['close'] + 1e-09) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_95'] = df['close'].rolling(10).max() * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_96'] = df['close_pct_1D'] * (df['volume'] / df['volume_mean_30']) * df['content_sent_pos_disc']
    df['alpha_97'] = -(df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_pos_disc'] + df['content_sent_neg_disc']) * df['close_std_5']
    df['alpha_98'] = (df['open'] / df['low'].rolling(5).min() - 1) * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_99'] = df['close'] * df['volume'] * df['close_std_5'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_100'] = df['close_pct_1D'] * df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df.fillna(method='ffill', inplace=True)
    df.fillna(0, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VIB completed.')
    return df


def apply_alphas_VPB(df):
    df = df.copy()
    print('Applying alphas for VPB...')
    df['net_title_sent'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['net_content_sent'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['net_sent'] = df['net_title_sent'] + df['net_content_sent']

    def zscore(series, window=20, min_periods=5):
        mean = series.rolling(window, min_periods=min_periods).mean()
        std = series.rolling(window, min_periods=min_periods).std()
        return (series - mean) / std.replace(0, np.nan)

    def rank_transform(series, window=20):
        return series.rolling(window).apply(lambda x: pd.Series(x).rank(pct=True).iloc[-1])
    df['close_pct_1D_z'] = zscore(df['close_pct_1D'])
    df['avg_price_pct_1D_z'] = zscore(df['avg_price_pct_1D'])
    df['close_std_5_z'] = zscore(df['close_std_5'])
    df['volume_z'] = zscore(df['volume'])
    df['volume_ewm_10_z'] = zscore(df['volume_ewm_10'])
    df['avg_price_std_30_z'] = zscore(df['avg_price_std_30'])
    df['volume_mean_30_z'] = zscore(df['volume_mean_30'])
    df['alpha_1'] = df['close_pct_1D'] * df['net_sent']
    df['alpha_2'] = df['close_pct_2D'] * df['net_sent']
    df['alpha_3'] = df['avg_price_pct_1D'] * df['net_sent']
    df['alpha_4'] = df['close_pct_1D'] * df['net_title_sent']
    df['alpha_5'] = df['close_pct_1D'] * df['net_content_sent']
    df['alpha_6'] = df['close_pct_2D'] * df['net_title_sent']
    df['alpha_7'] = df['close_pct_2D'] * df['net_content_sent']
    df['alpha_8'] = df['avg_price_pct_1D'] * df['net_title_sent']
    df['alpha_9'] = df['avg_price_pct_1D'] * df['net_content_sent']
    df['alpha_10'] = df['close_pct_1D'] * (df['net_title_sent'] + df['net_content_sent'])
    df['alpha_11'] = df['close_pct_1D'] * df['close_std_5'] * df['net_sent']
    df['alpha_12'] = df['close_pct_1D'] * df['avg_price_std_5'] * df['net_sent']
    df['alpha_13'] = df['close_pct_2D'] * df['close_std_5'] * df['net_title_sent']
    df['alpha_14'] = df['close_pct_2D'] * df['avg_price_std_5'] * df['net_content_sent']
    df['alpha_15'] = df['avg_price_pct_1D'] * df['avg_price_std_30'] * df['net_sent']
    df['alpha_16'] = df['close_pct_1D_z'] * df['close_std_5_z'] * df['net_sent']
    df['alpha_17'] = df['close_pct_1D_z'] * df['avg_price_std_30_z'] * df['net_content_sent']
    df['alpha_18'] = (df['close_pct_1D'] - df['close_pct_2D']) * df['net_sent']
    df['alpha_19'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['net_title_sent']
    df['alpha_20'] = df['close_pct_1D'] / df['close_std_5'].replace(0, np.nan) * df['net_sent']
    df['alpha_21'] = df['volume'] / df['volume_mean_30'].replace(0, np.nan) * df['net_sent']
    df['alpha_22'] = df['volume_ewm_10'] / df['volume_mean_30'].replace(0, np.nan) * df['net_sent']
    df['alpha_23'] = df['volume_ewm_20'] / df['volume_mean_30'].replace(0, np.nan) * df['net_title_sent']
    df['alpha_24'] = df['volume'] / df['volume_ewm_10'].replace(0, np.nan) * df['net_content_sent']
    df['alpha_25'] = (df['volume'] - df['volume_mean_30']) * df['net_sent']
    df['alpha_26'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * df['net_sent']
    df['alpha_27'] = df['volume_z'] * df['close_pct_1D_z'] * df['net_sent']
    df['alpha_28'] = df['volume_std_30'] * df['close_pct_1D'] * df['net_sent']
    df['alpha_29'] = df['volume_std_30'] * df['avg_price_pct_1D'] * df['net_title_sent']
    df['alpha_30'] = df['volume'] * df['close_pct_1D'] * df['net_content_sent']
    df['alpha_31'] = -df['close_pct_1D'] * (df['net_sent'] > 0).astype(int)
    df['alpha_32'] = -df['close_pct_2D'] * (df['net_sent'] < 0).astype(int)
    df['alpha_33'] = -df['avg_price_pct_1D'] * (df['net_title_sent'] != 0).astype(int)
    df['alpha_34'] = (df['close_std_5'] - df['avg_price_std_5']) * df['net_sent']
    df['alpha_35'] = df['close_std_5'] * (df['net_sent'] - df['net_sent'].shift(1))
    df['alpha_36'] = df['avg_price_std_5'] * (df['net_sent'] - df['net_sent'].shift(2))
    df['alpha_37'] = (df['close_pct_1D'] < 0).astype(int) * df['net_sent'] * df['volume_z']
    df['alpha_38'] = (df['close_pct_1D'] > 0).astype(int) * df['net_sent'] * df['volume_z']
    df['alpha_39'] = df['close_pct_1D'].rolling(5).sum() * df['net_sent']
    df['alpha_40'] = df['close_pct_1D'].rolling(10).mean() * df['net_sent']
    df['alpha_41'] = df['close_pct_1D'] * df['net_sent'].ewm(span=5, min_periods=2).mean()
    df['alpha_42'] = df['close_pct_2D'] * df['net_sent'].ewm(span=10, min_periods=3).mean()
    df['alpha_43'] = df['avg_price_pct_1D'] * (df['net_content_sent'] + df['net_title_sent'].shift(1))
    df['alpha_44'] = df['close_pct_1D_z'] * df['net_sent'].rolling(3).sum()
    df['alpha_45'] = df['close_std_5_z'] * df['net_sent'].ewm(span=3, min_periods=2).mean()
    df['alpha_46'] = df['close_pct_1D'] * df['volume_ewm_10'] * df['net_sent']
    df['alpha_47'] = (df['close_pct_1D'] + df['avg_price_pct_1D']) * df['net_sent']
    df['alpha_48'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['net_content_sent']
    df['alpha_49'] = df['close_pct_2D'] * df['volume_std_30'] * df['net_sent']
    df['alpha_50'] = df['close_std_5'] * df['volume_ewm_20'] * df['net_title_sent']
    df['rank_close_pct_1D'] = rank_transform(df['close_pct_1D'])
    df['rank_volume'] = rank_transform(df['volume'])
    df['rank_close_std_5'] = rank_transform(df['close_std_5'])
    df['alpha_51'] = (df['rank_close_pct_1D'] - 0.5) * df['net_sent']
    df['alpha_52'] = (df['rank_volume'] - 0.5) * df['net_content_sent']
    df['alpha_53'] = (df['rank_close_pct_1D'] - df['rank_volume']) * df['net_sent']
    df['alpha_54'] = (df['rank_close_pct_1D'] + df['rank_close_std_5'] - 1) * df['net_sent']
    df['alpha_55'] = df['rank_close_pct_1D'] * df['net_sent']
    df['alpha_56'] = df['rank_close_pct_1D'] * df['net_title_sent']
    df['alpha_57'] = df['rank_close_std_5'] * df['net_sent']
    df['alpha_58'] = df['rank_volume'] * df['net_sent']
    df['alpha_59'] = (df['rank_close_pct_1D'].rolling(3).mean() - 0.5) * df['net_sent']
    df['alpha_60'] = (df['rank_close_pct_1D'] - df['rank_close_std_5']) * df['net_sent']
    df['alpha_61'] = df['close_pct_1D'] + 0.1 * df['net_sent']
    df['alpha_62'] = df['close_pct_2D'] + 0.2 * df['net_title_sent']
    df['alpha_63'] = df['avg_price_pct_1D'] + 0.15 * df['net_content_sent']
    df['alpha_64'] = df['close_pct_1D_z'] + 0.3 * df['net_sent']
    df['alpha_65'] = df['close_pct_1D'] + 0.05 * df['net_sent'].rolling(5).mean()
    df['alpha_66'] = (df['close_pct_1D'] > 0).astype(int) * df['net_sent']
    df['alpha_67'] = (df['close_pct_1D'] < 0).astype(int) * -df['net_sent']
    df['alpha_68'] = (df['close_pct_2D'] > 0).astype(int) * df['net_content_sent']
    df['alpha_69'] = (df['avg_price_pct_1D'] < 0).astype(int) * -df['net_title_sent']
    df['alpha_70'] = np.sign(df['close_pct_1D']) * df['net_sent']
    df['alpha_71'] = (df['net_sent'] > 0).astype(int) * df['close_std_5']
    df['alpha_72'] = (df['net_sent'] < 0).astype(int) * df['close_std_5']
    df['alpha_73'] = (df['net_sent'] != 0).astype(int) * df['avg_price_std_5']
    df['alpha_74'] = df['net_sent'] * df['close_std_5_z']
    df['alpha_75'] = df['net_title_sent'] * df['close_std_5'] + df['net_content_sent'] * df['avg_price_std_5']
    df['alpha_76'] = df['close_std_5'] * (df['net_sent'] - 0.5)
    df['alpha_77'] = df['avg_price_std_30'] * df['net_sent']
    df['alpha_78'] = (df['close_std_5'] - df['avg_price_std_5']) * df['net_sent']
    df['alpha_79'] = df['close_std_5'] / df['avg_price_std_30'].replace(0, np.nan) * df['net_sent']
    df['alpha_80'] = (df['close_std_5'] - df['volume_std_30']) * df['net_sent']
    df['alpha_81'] = (df['volume'] - df['volume_ewm_20']) * df['close_pct_1D'] * df['net_sent']
    df['alpha_82'] = df['volume_ewm_10'] / df['volume_ewm_20'].replace(0, np.nan) * df['close_pct_1D'] * df['net_sent']
    df['alpha_83'] = (df['volume'] / df['volume_ewm_10'].replace(0, np.nan) - 1) * df['net_sent']
    df['alpha_84'] = df['volume_std_30'] / df['volume_mean_30'].replace(0, np.nan) * df['close_pct_1D'] * df['net_sent']
    df['alpha_85'] = df['volume_z'] * df['close_pct_1D_z'] * df['net_title_sent']
    df['alpha_86'] = (df['volume'] - df['volume_mean_30']) * df['avg_price_pct_1D'] * df['net_sent']
    df['alpha_87'] = (df['volume_ewm_10'] - df['volume_mean_30']) * df['close_pct_2D'] * df['net_content_sent']
    df['alpha_88'] = df['volume_std_30'] * df['avg_price_std_5'] * df['net_sent']
    df['alpha_89'] = df['volume'] * df['close_std_5'] * df['net_sent']
    df['alpha_90'] = df['volume_mean_30'] * df['close_pct_1D'] * df['net_sent']
    df['alpha_91'] = df['close_pct_1D'] * df['net_sent'] + df['avg_price_pct_1D'] * (1 - abs(df['net_sent']))
    df['alpha_92'] = df['close_pct_1D'] * (df['net_sent'] > 0).astype(int) + df['close_pct_2D'] * (df['net_sent'] < 0).astype(int)
    df['alpha_93'] = df['net_sent'] * (df['close_pct_1D'] - df['close_pct_2D']).rolling(3).mean()
    df['alpha_94'] = (df['close_pct_1D'] > 0).astype(int) * df['net_sent'] * df['volume_ewm_10']
    df['alpha_95'] = (df['close_pct_1D'] < 0).astype(int) * df['net_sent'] * df['volume_ewm_20']
    df['alpha_96'] = df['close_pct_1D_z'] * df['net_sent'].rolling(10).std()
    df['alpha_97'] = (df['close_pct_1D_z'] + df['volume_z']) * df['net_sent']
    df['alpha_98'] = df['avg_price_std_30_z'] * df['net_sent'] * (df['volume'] > df['volume_mean_30']).astype(int)
    df['alpha_99'] = df['close_std_5'] * df['net_sent'] * (df['close_pct_1D'] > 0).astype(int)
    df['alpha_100'] = (df['close_pct_1D'] - df['avg_price_pct_1D']) * df['net_sent'] * df['volume_std_30']
    df.drop(columns=['net_title_sent', 'net_content_sent', 'net_sent', 'close_pct_1D_z', 'avg_price_pct_1D_z', 'close_std_5_z', 'volume_z', 'volume_ewm_10_z', 'avg_price_std_30_z', 'volume_mean_30_z', 'rank_close_pct_1D', 'rank_volume', 'rank_close_std_5'], inplace=True, errors='ignore')
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print('Alpha application for VPB completed.')
    return df


ALPHA_FUNCTIONS = {
    'ABB': apply_alphas_ABB,
    'ACB': apply_alphas_ACB,
    'BAB': apply_alphas_BAB,
    'BID': apply_alphas_BID,
    'BVB': apply_alphas_BVB,
    'CTG': apply_alphas_CTG,
    'EIB': apply_alphas_EIB,
    'HDB': apply_alphas_HDB,
    'KLB': apply_alphas_KLB,
    'LPB': apply_alphas_LPB,
    'MBB': apply_alphas_MBB,
    'MSB': apply_alphas_MSB,
    'NAB': apply_alphas_NAB,
    'OCB': apply_alphas_OCB,
    'PGB': apply_alphas_PGB,
    'SGB': apply_alphas_SGB,
    'SHB': apply_alphas_SHB,
    'SSB': apply_alphas_SSB,
    'STB': apply_alphas_STB,
    'TCB': apply_alphas_TCB,
    'TPB': apply_alphas_TPB,
    'VBB': apply_alphas_VBB,
    'VCB': apply_alphas_VCB,
    'VIB': apply_alphas_VIB,
    'VPB': apply_alphas_VPB,
}


def apply_alphas_company(df, ticker):
    if ticker in ALPHA_FUNCTIONS:
        return ALPHA_FUNCTIONS[ticker](df)
    print(f'No alpha function defined for {ticker}. Returning original DataFrame.')
    return df
