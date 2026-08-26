import pandas as pd
import numpy as np

#dsv4pro
sentiment_columns = [
    "polarity_score_ACB", "polarity_score_BID", "polarity_score_CTG",
    "polarity_score_HDB", "polarity_score_MBB", "polarity_score_SSB",
    "polarity_score_VCB", "polarity_score_TCB", "polarity_score_EIB",
    "polarity_score_SHB", "polarity_score_ABB", "polarity_score_SGB",
    "polarity_score_LPB", "polarity_score_BAB", "polarity_score_VPB",
    "polarity_score_NAB", "polarity_score_TPB", "polarity_score_BVB",
    "polarity_score_STB", "polarity_score_PGB", "polarity_score_VIB",
    "polarity_score_KLB", "polarity_score_OCB", "polarity_score_MSB",
    "polarity_score_VBB",
]

def zscore(series, window=60, min_periods=20):
    mu = series.rolling(window, min_periods=min_periods).mean()
    sd = series.rolling(window, min_periods=min_periods).std()
    return ((series - mu) / (sd + 1e-8)).fillna(0)

def rolling_rank_pct(series, window=60, min_periods=20):
    def last_rank_pct(x):
        return pd.Series(x).rank(pct=True).iloc[-1]
    return (
        series.rolling(window, min_periods=min_periods)
        .apply(last_rank_pct, raw=False)
        .fillna(0.5)
    )
    
def apply_alphas(df):
    sent = df[sentiment_columns].fillna(0)

    sector_mean = sent.mean(axis=1)
    sector_std = sent.std(axis=1).fillna(0)
    sector_breadth_pos = (sent > 0.05).sum(axis=1)
    sector_breadth_neg = (sent < -0.05).sum(axis=1)
    sector_breadth = sector_breadth_pos - sector_breadth_neg
    sector_range = sent.max(axis=1) - sent.min(axis=1)

    sector_mean_diff5 = sector_mean.diff(5).fillna(0)
    sector_mean_diff10 = sector_mean.diff(10).fillna(0)
    sector_breadth_diff5 = sector_breadth.diff(5).fillna(0)
    sector_std_diff5 = sector_std.diff(5).fillna(0)

    sent_diff5 = sent.diff(5).fillna(0)
    sent_diff10 = sent.diff(10).fillna(0)

    rel_sent = sent.sub(sector_mean, axis=0)
    rsi7 = df['ticker_rsi_7D'].fillna(50)
    rsi14 = df['ticker_rsi_14D'].fillna(50)
    rsi30 = df['ticker_rsi_30D'].fillna(50)
    rsi60 = df['ticker_rsi_60D'].fillna(50)
    rsi90 = df['ticker_rsi_90D'].fillna(50)

    z_close_60 = zscore(df['close'], 60)
    z_close_pct_7D_60 = zscore(df['close_pct_7D'], 60)
    z_close_pct_30D_60 = zscore(df['close_pct_30D'], 60)
    z_volume_30 = zscore(df['volume'], 30)
    z_volume_pct_7D_60 = zscore(df['volume_pct_7D'], 60)
    z_avg_price_pct_7D_60 = zscore(df['avg_price_pct_7D'], 60)
    z_close_std_30_60 = zscore(df['close_std_30'], 60)

    rank_close_pct_7D_60 = rolling_rank_pct(df['close_pct_7D'], 60)
    rank_volume_pct_7D_60 = rolling_rank_pct(df['volume_pct_7D'], 60)

    # ---------------------------------------------------------------------
    # Alphas 1-25: Raw/momentum/technical features gated by each bank's sentiment
    # ---------------------------------------------------------------------
    df['alpha_1'] = df['close_pct_1D'].fillna(0) * (1 + df['polarity_score_ACB'].fillna(0)) * (1 + sector_mean)
    df['alpha_2'] = df['close_pct_2D'].fillna(0) * (1 + df['polarity_score_BID'].fillna(0)) * (1 + sector_mean)
    df['alpha_3'] = df['close_pct_7D'].fillna(0) * (1 + df['polarity_score_CTG'].fillna(0)) * (1 + sector_mean)
    df['alpha_4'] = df['close_pct_30D'].fillna(0) * (1 + df['polarity_score_HDB'].fillna(0)) * (1 + sector_mean)
    df['alpha_5'] = df['high_pct_2D'].fillna(0) * (1 + df['polarity_score_MBB'].fillna(0)) * (1 + sector_mean)
    df['alpha_6'] = df['low_pct_7D'].fillna(0) * (1 + df['polarity_score_SSB'].fillna(0)) * (1 + sector_mean)
    df['alpha_7'] = df['open_pct_1D'].fillna(0) * (1 + df['polarity_score_VCB'].fillna(0)) * (1 + sector_mean)
    df['alpha_8'] = df['volume_pct_7D'].fillna(0) * (1 + df['polarity_score_TCB'].fillna(0)) * (1 + sector_mean)
    df['alpha_9'] = df['volume_pct_30D'].fillna(0) * (1 + df['polarity_score_EIB'].fillna(0)) * (1 + sector_mean)
    df['alpha_10'] = df['high_pct_30D'].fillna(0) * (1 + df['polarity_score_SHB'].fillna(0)) * (1 + sector_mean)
    df['alpha_11'] = ((df['ticker_rsi_14D'].fillna(50) - 50) / 50) * (1 + df['polarity_score_ABB'].fillna(0)) * (1 + sector_mean)
    df['alpha_12'] = ((df['ticker_rsi_30D'].fillna(50) - 50) / 50) * (1 + df['polarity_score_SGB'].fillna(0)) * (1 + sector_mean)
    df['alpha_13'] = df['ticker_ovn_price_pct_change'].fillna(0) * (1 + df['polarity_score_LPB'].fillna(0)) * (1 + sector_mean)
    df['alpha_14'] = (df['close_std_5'] / (df['close_std_30'] + 1e-8) - 1) * (1 + df['polarity_score_BAB'].fillna(0)) * (1 + sector_mean)
    df['alpha_15'] = (df['close_mean_ratio_5_30'] - 1) * (1 + df['polarity_score_VPB'].fillna(0)) * (1 + sector_mean)
    df['alpha_16'] = (df['volume_mean_ratio_5_30'] - 1) * (1 + df['polarity_score_NAB'].fillna(0)) * (1 + sector_mean)
    df['alpha_17'] = (df['avg_price_mean_ratio_5_30'] - 1) * (1 + df['polarity_score_TPB'].fillna(0)) * (1 + sector_mean)
    df['alpha_18'] = df['close_pct_60D'].fillna(0) * (1 + df['polarity_score_BVB'].fillna(0)) * (1 + sector_mean)
    df['alpha_19'] = df['low_pct_1D'].fillna(0) * (1 + df['polarity_score_STB'].fillna(0)) * (1 + sector_mean)
    df['alpha_20'] = df['close_pct_90D'].fillna(0) * (1 + df['polarity_score_PGB'].fillna(0)) * (1 + sector_mean)
    df['alpha_21'] = df['vn30_close_pct_7D'].fillna(0) * (1 + df['polarity_score_VIB'].fillna(0)) * (1 + sector_mean)
    df['alpha_22'] = ((df['vn30_ticker_rsi_14D'].fillna(50) - 50) / 50) * (1 + df['polarity_score_KLB'].fillna(0)) * (1 + sector_mean)
    df['alpha_23'] = df['gold_buy_price_pct_7D'].fillna(0) * (1 + df['polarity_score_OCB'].fillna(0)) * (1 + sector_mean)
    df['alpha_24'] = -df['P/E'].fillna(0) * (1 + df['polarity_score_MSB'].fillna(0)) * (1 + sector_mean)
    df['alpha_25'] = df['Net Profit Margin (%)'].fillna(0) * (1 + df['polarity_score_VBB'].fillna(0)) * (1 + sector_mean)

    # ---------------------------------------------------------------------
    # Alphas 26-35: Causal standardized technical signals with sector aggregates
    # ---------------------------------------------------------------------
    df['alpha_26'] = z_close_pct_7D_60 * (1 + sector_mean_diff5)
    df['alpha_27'] = z_volume_pct_7D_60 * (1 + sector_breadth)
    df['alpha_28'] = z_close_60 * (1 + sector_range)
    df['alpha_29'] = zscore(df['close_std_5'], 30) * (1 + sector_std)
    df['alpha_30'] = z_avg_price_pct_7D_60 * (1 + sector_mean)
    df['alpha_31'] = rank_close_pct_7D_60 * (1 + sector_mean_diff10)
    df['alpha_32'] = rank_volume_pct_7D_60 * (1 + sector_breadth_diff5)
    df['alpha_33'] = rel_sent['polarity_score_VCB'] * df['close_pct_7D'].fillna(0)
    df['alpha_34'] = rel_sent['polarity_score_BID'] * df['volume_pct_7D'].fillna(0)
    df['alpha_35'] = sector_std * df['close_pct_2D'].fillna(0)

    # ---------------------------------------------------------------------
    # Alphas 36-45: Statistical ratios and EWM deviations with sentiment
    # ---------------------------------------------------------------------
    df['alpha_36'] = df['close_mean_ratio_5_60'].fillna(0) * (1 + sector_mean)
    df['alpha_37'] = df['close_std_ratio_5_30'].fillna(0) * (1 + sector_breadth)
    df['alpha_38'] = df['volume_mean_ratio_5_30'].fillna(0) * (1 + sector_mean)
    df['alpha_39'] = df['volume_std_ratio_5_30'].fillna(0) * (1 + sector_breadth)
    df['alpha_40'] = df['avg_price_mean_ratio_5_30'].fillna(0) * (1 + sector_mean)
    df['alpha_41'] = df['avg_price_std_ratio_5_30'].fillna(0) * (1 + sector_breadth)
    df['alpha_42'] = (df['close'] / (df['close_ewm_20'] + 1e-8) - 1) * (1 + sector_mean)
    df['alpha_43'] = (df['volume'] / (df['volume_ewm_20'] + 1e-8) - 1) * (1 + sector_breadth)
    df['alpha_44'] = (df['avg_price'] / (df['avg_price_ewm_20'] + 1e-8) - 1) * (1 + sector_mean)
    df['alpha_45'] = (df['high'] / (df['low'] + 1e-8) - 1) * (1 + sector_range)

    # ---------------------------------------------------------------------
    # Alphas 46-55: Mean reversion, trend, and volatility with sentiment
    # ---------------------------------------------------------------------
    df['alpha_46'] = -z_close_60 * (1 + sector_mean)
    df['alpha_47'] = ((rsi14 - 50) / 50) * (1 + sector_mean)
    df['alpha_48'] = ((rsi30 - 50) / 50) * (1 + sector_breadth)
    df['alpha_49'] = (df['close_ewm_10'] / (df['close_ewm_50'] + 1e-8) - 1) * (1 + sector_mean)
    df['alpha_50'] = (df['high_ewm_20'] / (df['low_ewm_20'] + 1e-8) - 1) * (1 + sector_std)
    df['alpha_51'] = (df['close'] / (df['close_ewm_20'] + 1e-8) - 1) * (1 + sector_mean)
    df['alpha_52'] = (df['avg_price'] / (df['avg_price_ewm_20'] + 1e-8) - 1) * (1 + sector_mean)
    df['alpha_53'] = (df['volume'] / (df['volume_ewm_20'] + 1e-8) - 1) * (1 + sector_breadth)
    df['alpha_54'] = z_volume_pct_7D_60 * (1 + sector_mean)
    df['alpha_55'] = (df['close_std_5'] / (df['close_std_30'] + 1e-8) - 1) * (1 + sector_mean)

    # ---------------------------------------------------------------------
    # Alphas 56-65: Market and macro signals with sentiment
    # ---------------------------------------------------------------------
    df['alpha_56'] = df['vn30_close_pct_7D'].fillna(0) * (1 + sector_mean)
    df['alpha_57'] = df['vn30_close_pct_30D'].fillna(0) * (1 + sector_breadth)
    df['alpha_58'] = (df['close_pct_7D'].fillna(0) - df['vn30_close_pct_7D'].fillna(0)) * (1 + sector_mean)
    df['alpha_59'] = (df['volume_pct_7D'].fillna(0) / (df['vn30_volume_pct_7D'].fillna(0).abs() + 1e-8)) * (1 + sector_breadth)
    df['alpha_60'] = df['close_pct_2D'].fillna(0) * ((df['vn30_ticker_rsi_14D'].fillna(50) - 50) / 50) * (1 + sector_mean)
    df['alpha_61'] = df['gold_buy_price_pct_30D'].fillna(0) * (1 + sector_mean)
    df['alpha_62'] = df['gold_sell_price_pct_7D'].fillna(0) * (1 + sector_mean)
    df['alpha_63'] = df['close_pct_7D'].fillna(0) * (1 - df['gold_buy_price_pct_30D'].fillna(0))
    df['alpha_64'] = df['gold_buy_price_pct_60D'].fillna(0) * (1 + sector_range)
    df['alpha_65'] = df['vn30_ticker_ovn_price_pct_change'].fillna(0) * (1 + sector_mean)

    # ---------------------------------------------------------------------
    # Alphas 66-75: Fundamental levels with sentiment confirmation
    # ---------------------------------------------------------------------
    df['alpha_66'] = -df['P/E'].fillna(0) * (1 + sector_mean)
    df['alpha_67'] = -df['P/B'].fillna(0) * (1 + sector_breadth)
    df['alpha_68'] = df['ROE (%)'].fillna(0) * (1 + sector_mean)
    df['alpha_69'] = df['ROA (%)'].fillna(0) * (1 + sector_mean)
    df['alpha_70'] = df['Net Profit Margin (%)'].fillna(0) * (1 + sector_mean)
    df['alpha_71'] = -df['Financial Leverage'].fillna(0) * (1 + sector_mean)
    df['alpha_72'] = df['EPS (VND)'].fillna(0) * (1 + sector_mean)
    df['alpha_73'] = df['BVPS (VND)'].fillna(0) * (1 + sector_mean)
    df['alpha_74'] = df['ROA (%)_pct_1Q'].fillna(0) * (1 + sector_mean)
    df['alpha_75'] = df['Net Profit Margin (%)_pct_2Q'].fillna(0) * (1 + sector_mean)

    # ---------------------------------------------------------------------
    # Alphas 76-85: Fundamental momentum with sentiment
    # ---------------------------------------------------------------------
    df['alpha_76'] = df['ROE (%)_pct_1Q'].fillna(0) * (1 + sector_mean_diff5)
    df['alpha_77'] = df['Net Profit Margin (%)_pct_2Q'].fillna(0) * (1 + sector_mean)
    df['alpha_78'] = df['Financial Leverage_pct_1Q'].fillna(0) * (1 + sector_mean)
    df['alpha_79'] = df['P/E_pct_1Q'].fillna(0) * (1 + sector_breadth)
    df['alpha_80'] = df['EPS (VND)_pct_4Q'].fillna(0) * (1 + sector_breadth)
    df['alpha_81'] = df['BVPS (VND)_pct_4Q'].fillna(0) * (1 + sector_mean)
    df['alpha_82'] = df['Market Capital (Bn. VND)_pct_1Q'].fillna(0) * (1 + sector_mean)
    df['alpha_83'] = -df['Debt/Equity_pct_1Q'].fillna(0) * (1 + sector_mean)
    df['alpha_84'] = df['Net Profit Margin (%)_pct_4Q'].fillna(0) * (1 + sector_mean)
    df['alpha_85'] = df['P/B_pct_4Q'].fillna(0) * (1 + sector_mean)

    # ---------------------------------------------------------------------
    # Alphas 86-95: Cross-bank sentiment aggregates and relative sentiment
    # ---------------------------------------------------------------------
    df['alpha_86'] = sector_mean * df['close_pct_1D'].fillna(0)
    df['alpha_87'] = sector_mean_diff5 * df['close_pct_7D'].fillna(0)
    df['alpha_88'] = sector_mean_diff10 * df['volume_pct_7D'].fillna(0)
    df['alpha_89'] = sector_breadth * df['close_pct_7D'].fillna(0)
    df['alpha_90'] = sector_range * df['volume_pct_7D'].fillna(0)
    df['alpha_91'] = sector_std * (df['close_std_5'] / (df['close_std_30'] + 1e-8) - 1)
    df['alpha_92'] = rel_sent['polarity_score_VCB'] * df['close_pct_7D'].fillna(0)
    df['alpha_93'] = rel_sent['polarity_score_BID'] * df['close_pct_7D'].fillna(0)
    df['alpha_94'] = sent_diff5['polarity_score_ACB'] * df['close_pct_7D'].fillna(0)
    df['alpha_95'] = sector_breadth * df['close_pct_2D'].fillna(0)

    # ---------------------------------------------------------------------
    # Alphas 96-100: Composite formulaic signals
    # ---------------------------------------------------------------------
    df['alpha_96'] = (
        z_close_pct_7D_60 * (1 + sector_mean_diff5)
        + z_volume_pct_7D_60 * (1 + sector_breadth)
    )
    df['alpha_97'] = (
        (df['close'] / (df['close_ewm_20'] + 1e-8) - 1) * (1 + sector_mean)
        + (df['volume'] / (df['volume_ewm_20'] + 1e-8) - 1) * (1 + sector_breadth)
    )
    df['alpha_98'] = (
        ((df['ticker_rsi_14D'].fillna(50) - 50) / 50) * (1 + sector_mean)
        + df['close_pct_7D'].fillna(0) * (1 + sector_mean_diff5)
    )
    df['alpha_99'] = (
        zscore(df['vn30_close_pct_7D'], 60) * (1 + sector_mean)
        + zscore(df['gold_buy_price_pct_7D'], 60) * (1 + sector_range)
    )
    df['alpha_100'] = (
        (0.5 * rank_close_pct_7D_60 + 0.5 * rank_volume_pct_7D_60) * (1 + sector_mean)
        + sector_mean_diff5 * df['close_pct_1D'].fillna(0)
    )
    return df

TICKER_DICT = {
    "ACB": "Asia Commercial Bank",
    "BID": "Bank for Investment and Development of Vietnam",
    "CTG": "VietinBank",
    "HDB": "Ho Chi Minh City Development Bank",
    "MBB": "Military Bank",
    "SSB": "Southeast Asia Commercial Bank",
    "VCB": "Vietcombank",
    "TCB": "Techcombank",
    "EIB": "Eximbank",
    "SHB": "Saigon - Hanoi Bank",
    "ABB": "An Binh Bank",
    "SGB": "Saigonbank", 
    "LPB": "Loc Phat Bank",
    "BAB": "Bac A Bank",
    "VPB": "Vietnam Prosperity Bank",
    "NAB": "Nam A Bank",
    "TPB": "Tien Phong Bank",
    "BVB": "Ban Viet Bank",
    "STB": "Sacombank",
    "PGB": "Prosperity and Growth Bank",
    "VIB": "Vietnam International Bank",
    "NCB": "National Citizen Bank",
    "KLB": "Kien Long Bank",
    "OCB":"Orient Commercial Bank",
    "MSB": "Vietnam Maritime Bank",
    "VBB": "VietBank"
}

def apply_alphas_company(df, ticker):
    if ticker not in TICKER_DICT:
        raise ValueError(f"Ticker {ticker} not found in TICKER_DICT.")
    df = apply_alphas(df)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    return df
