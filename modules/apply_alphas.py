import pandas as pd
import numpy as np

   
def apply_alphas(df):
    sent_cols = ['polarity_score_ACB','polarity_score_CTG','polarity_score_VCB','polarity_score_MBB',
                'polarity_score_STB','polarity_score_LPB','polarity_score_HDB','polarity_score_TCB',
                'polarity_score_VPB','polarity_score_BID','polarity_score_TPB','polarity_score_OCB',
                'polarity_score_SSB','polarity_score_EIB','polarity_score_MSB','polarity_score_VIB',
                'polarity_score_SHB','polarity_score_ABB','polarity_score_KLB', 'polarity_score_NVB',
                'polarity_score_VBB','polarity_score_PGB','polarity_score_NAB','polarity_score_BAB',
                'polarity_score_SGB','polarity_score_BVB', 'polarity_score_VAB']

    # Compute sector-level sentiment aggregates (contemporaneous, no future info)
    sector_mean = df[sent_cols].mean(axis=1).fillna(0)
    sector_std = df[sent_cols].std(axis=1).fillna(0)
    sector_max = df[sent_cols].max(axis=1).fillna(0)
    sector_min = df[sent_cols].min(axis=1).fillna(0)
    sector_pos_count = (df[sent_cols] > 0).sum(axis=1)
    sector_neg_count = (df[sent_cols] < 0).sum(axis=1)
    sector_breadth = sector_pos_count / (sector_pos_count + sector_neg_count + 1e-9)
    sector_abs_sum = df[sent_cols].abs().sum(axis=1).fillna(0)

    # Rolling versions (trailing windows only)
    sector_mean_5 = sector_mean.rolling(5).mean()
    sector_mean_10 = sector_mean.rolling(10).mean()
    sector_std_5 = sector_std.rolling(5).mean()
    sector_breadth_5 = sector_breadth.rolling(5).mean()

    # Target stock price transformations (using avg_price as proxy for close)
    ret_1d = df['avg_price'].pct_change()
    ret_5d = df['avg_price'].pct_change(5)
    ret_10d = df['avg_price'].pct_change(10)
    vol_chg = df['volume'].pct_change()
    range_1d = (df['high'] - df['low']) / df['avg_price']
    intraday_momentum = (df['avg_price'] - df['open']) / df['open']
    vwap_deviation = (df['avg_price'] - df['open']) / (df['high'] - df['low'] + 1e-9)

    # Market and macro returns
    vn30_ret_1d = df['vn30_close'].pct_change()
    gold_ret_1d = df['gold_buy_price'].pct_change()

    # Fundamental ratios (static or slowly changing)
    pe = df['P/E']
    pb = df['P/B']
    roe = df['ROE (%)']
    roa = df['ROA (%)']
    debt_eq = df['Debt/Equity']
    mcap = df['Market Capital (Bn. VND)']

    # ---- Alpha definitions ----
    # Hypothesis 1: Short-term momentum confirmed by positive sector sentiment
    df['alpha_1'] = ret_1d * (1 + sector_mean)
    df['alpha_2'] = ret_1d * (1 + sector_mean_5)
    df['alpha_3'] = ret_5d * (1 + sector_mean)
    df['alpha_4'] = ret_5d * (1 + sector_mean_5)

    # Hypothesis 2: Reversal after extreme moves, moderated by sentiment dispersion
    df['alpha_5'] = -ret_5d * (1 + sector_std)
    df['alpha_6'] = -ret_10d * (1 + sector_std_5)

    # Hypothesis 3: Volume surge with positive sentiment indicates accumulation
    df['alpha_7'] = vol_chg * (1 + sector_mean)
    df['alpha_8'] = vol_chg * (1 + sector_breadth)
    df['alpha_9'] = (df['volume'] / df['volume'].rolling(20).mean()) * (1 + sector_mean)

    # Hypothesis 4: High volatility with negative sentiment suggests fear
    df['alpha_10'] = range_1d * (1 - sector_mean.abs())
    df['alpha_11'] = range_1d * (1 - sector_breadth)

    # Hypothesis 5: Intraday strength (avg vs open) combined with peer sentiment
    df['alpha_12'] = intraday_momentum * (1 + sector_mean)
    df['alpha_13'] = intraday_momentum * (1 + sector_mean_5)

    # Hypothesis 6: VWAP deviation with sector sentiment
    df['alpha_14'] = vwap_deviation * (1 + sector_mean)
    df['alpha_15'] = vwap_deviation * (1 + sector_std)

    # Hypothesis 7: Market index momentum with bank sector sentiment
    df['alpha_16'] = vn30_ret_1d * (1 + sector_mean)
    df['alpha_17'] = vn30_ret_1d * (1 + sector_breadth)

    # Hypothesis 8: Gold as safe haven – when gold rises, bank stocks underperform unless sentiment is positive
    df['alpha_18'] = -gold_ret_1d * (1 + sector_mean)
    df['alpha_19'] = -gold_ret_1d * (1 + sector_breadth)

    # Hypothesis 9: Valuation (P/E) adjusted by sentiment
    df['alpha_20'] = (1 / pe) * (1 + sector_mean)
    df['alpha_21'] = (1 / pe) * (1 + sector_std)
    df['alpha_22'] = (1 / pb) * (1 + sector_mean)
    df['alpha_23'] = (1 / pb) * (1 + sector_breadth)

    # Hypothesis 10: Profitability (ROE) with sentiment confirmation
    df['alpha_24'] = roe * (1 + sector_mean)
    df['alpha_25'] = roe * (1 + sector_breadth)
    df['alpha_26'] = roa * (1 + sector_mean)

    # Hypothesis 11: Leverage risk with sentiment buffer
    df['alpha_27'] = -debt_eq * (1 + sector_mean)
    df['alpha_28'] = -debt_eq * (1 - sector_std)

    # Hypothesis 12: Size effect – large caps less sensitive to sentiment swings
    df['alpha_29'] = mcap * (1 + sector_std)
    df['alpha_30'] = mcap * (1 - sector_mean)

    # Hypothesis 13: Cross-sectional relative sentiment (target vs sector) – using specific peer as proxy
    df['alpha_31'] = ret_1d * (1 + (df['polarity_score_ACB'].fillna(0) - sector_mean))
    df['alpha_32'] = ret_5d * (1 + (df['polarity_score_CTG'].fillna(0) - sector_mean))

    # Hypothesis 14: Sentiment momentum – change in sector sentiment over 5 days
    sent_mom_5 = sector_mean - sector_mean.shift(5)
    df['alpha_33'] = ret_1d * (1 + sent_mom_5)
    df['alpha_34'] = ret_5d * (1 + sent_mom_5)

    # Hypothesis 15: Sentiment breadth trend
    breadth_mom_5 = sector_breadth - sector_breadth.shift(5)
    df['alpha_35'] = ret_1d * (1 + breadth_mom_5)
    df['alpha_36'] = ret_5d * (1 + breadth_mom_5)

    # Hypothesis 16: Contrarian – fade extreme sector sentiment
    df['alpha_37'] = -ret_5d * (1 + (sector_mean - sector_mean.rolling(20).mean()))
    df['alpha_38'] = -ret_10d * (1 + (sector_mean - sector_mean.rolling(20).mean()))

    # Hypothesis 17: Volume + sentiment divergence
    df['alpha_39'] = vol_chg * (1 - sector_mean)
    df['alpha_40'] = vol_chg * (1 - sector_breadth)

    # Hypothesis 18: Range expansion with sentiment
    df['alpha_41'] = range_1d * (1 + sector_mean)
    df['alpha_42'] = range_1d * (1 + sector_std)

    # Hypothesis 19: Market vs gold interplay with sentiment
    df['alpha_43'] = (vn30_ret_1d - gold_ret_1d) * (1 + sector_mean)
    df['alpha_44'] = (vn30_ret_1d - gold_ret_1d) * (1 + sector_breadth)

    # Hypothesis 20: Fundamental value with sentiment momentum
    df['alpha_45'] = (1 / pe) * (1 + sent_mom_5)
    df['alpha_46'] = (1 / pb) * (1 + breadth_mom_5)

    # Hypothesis 21: Leverage and sentiment dispersion
    df['alpha_47'] = debt_eq * (1 + sector_std)
    df['alpha_48'] = debt_eq * (1 - sector_mean)

    # Hypothesis 22: Profitability with sentiment breadth
    df['alpha_49'] = roe * (1 + sector_breadth)
    df['alpha_50'] = roa * (1 + sector_breadth)

    # Hypothesis 23: Price deviation from VWAP with sentiment
    df['alpha_51'] = (df['avg_price'] - df['open']) / df['open'] * (1 + sector_mean)
    df['alpha_52'] = (df['avg_price'] - df['open']) / df['open'] * (1 + sector_std)

    # Hypothesis 24: Volume spike with sentiment extreme (using max/min)
    df['alpha_53'] = vol_chg * (1 + sector_max)
    df['alpha_54'] = vol_chg * (1 - sector_min)

    # Hypothesis 25: Sector sentiment asymmetry (positive vs negative)
    sent_asym = (sector_pos_count - sector_neg_count) / (sector_pos_count + sector_neg_count + 1e-9)
    df['alpha_55'] = ret_1d * (1 + sent_asym)
    df['alpha_56'] = ret_5d * (1 + sent_asym)

    # Hypothesis 26: Absolute sentiment intensity
    df['alpha_57'] = ret_1d * (1 + sector_abs_sum / (len(sent_cols)))
    df['alpha_58'] = ret_5d * (1 + sector_abs_sum / (len(sent_cols)))

    # Hypothesis 27: Sentiment persistence (autocorrelation)
    sent_autocorr = sector_mean * sector_mean.shift(1)
    df['alpha_59'] = ret_1d * (1 + sent_autocorr)
    df['alpha_60'] = ret_5d * (1 + sent_autocorr)

    # Hypothesis 28: Combination of price momentum, volume, and sentiment
    df['alpha_61'] = ret_5d * vol_chg * (1 + sector_mean)
    df['alpha_62'] = ret_5d * vol_chg * (1 + sector_breadth)

    # Hypothesis 29: Volatility-adjusted momentum with sentiment
    df['alpha_63'] = ret_5d / (range_1d.rolling(5).mean() + 1e-9) * (1 + sector_mean)
    df['alpha_64'] = ret_5d / (range_1d.rolling(5).mean() + 1e-9) * (1 + sector_std)

    # Hypothesis 30: Market-relative strength with sentiment
    rel_strength = ret_1d - vn30_ret_1d
    df['alpha_65'] = rel_strength * (1 + sector_mean)
    df['alpha_66'] = rel_strength * (1 + sector_breadth)

    # Hypothesis 31: Gold hedge – long when gold falls and sentiment positive
    df['alpha_67'] = (-gold_ret_1d) * (1 + sector_mean)
    df['alpha_68'] = (-gold_ret_1d) * (1 + sector_breadth)

    # Hypothesis 32: Fundamental quality (ROE/PE) with sentiment
    quality = roe / (pe + 1e-9)
    df['alpha_69'] = quality * (1 + sector_mean)
    df['alpha_70'] = quality * (1 + sector_std)

    # Hypothesis 33: Leverage-adjusted momentum
    df['alpha_71'] = ret_5d * (1 - debt_eq) * (1 + sector_mean)
    df['alpha_72'] = ret_5d * (1 - debt_eq) * (1 + sector_breadth)

    # Hypothesis 34: Size and sentiment dispersion
    df['alpha_73'] = mcap * (1 + sector_std) * ret_1d
    df['alpha_74'] = mcap * (1 - sector_mean) * ret_1d

    # Hypothesis 35: Sentiment-driven volume pressure
    df['alpha_75'] = (df['volume'] / df['volume'].rolling(20).mean()) * (1 - sector_mean)
    df['alpha_76'] = (df['volume'] / df['volume'].rolling(20).mean()) * (1 - sector_breadth)

    # Hypothesis 36: Intraday reversal with sentiment
    df['alpha_77'] = -intraday_momentum * (1 + sector_mean)
    df['alpha_78'] = -intraday_momentum * (1 + sector_std)

    # Hypothesis 37: Range breakout with sentiment confirmation
    df['alpha_79'] = ((df['high'] - df['low']) / df['avg_price']) * (1 + sector_mean)
    df['alpha_80'] = ((df['high'] - df['low']) / df['avg_price']) * (1 + sector_breadth)

    # Hypothesis 38: VN30 volume with sentiment
    df['alpha_81'] = df['vn30_volume'].pct_change() * (1 + sector_mean)
    df['alpha_82'] = df['vn30_volume'].pct_change() * (1 + sector_std)

    # Hypothesis 39: Gold volume? Not available, so use gold price change with sentiment
    df['alpha_83'] = gold_ret_1d * (1 + sector_mean)
    df['alpha_84'] = gold_ret_1d * (1 - sector_breadth)

    # Hypothesis 40: Earnings yield (1/PE) with sentiment momentum
    df['alpha_85'] = (1 / pe) * (1 + sent_mom_5)
    df['alpha_86'] = (1 / pb) * (1 + breadth_mom_5)

    # Hypothesis 41: Book-to-market with sentiment
    bm = 1 / pb
    df['alpha_87'] = bm * (1 + sector_mean)
    df['alpha_88'] = bm * (1 + sector_std)

    # Hypothesis 42: Sales multiple (P/S) with sentiment
    ps = df['P/S']
    df['alpha_89'] = (1 / ps) * (1 + sector_mean)
    df['alpha_90'] = (1 / ps) * (1 + sector_breadth)

    # Hypothesis 43: Cash flow yield with sentiment
    pcf = df['P/Cash Flow']
    df['alpha_91'] = (1 / pcf) * (1 + sector_mean)
    df['alpha_92'] = (1 / pcf) * (1 + sector_std)

    # Hypothesis 44: EPS growth proxy? We have EPS level, use with sentiment
    eps = df['EPS (VND)']
    df['alpha_93'] = eps.pct_change() * (1 + sector_mean)
    df['alpha_94'] = eps.pct_change() * (1 + sector_breadth)

    # Hypothesis 45: BVPS growth with sentiment
    bvps = df['BVPS (VND)']
    df['alpha_95'] = bvps.pct_change() * (1 + sector_mean)
    df['alpha_96'] = bvps.pct_change() * (1 + sector_std)

    # Hypothesis 46: Financial leverage change (if available, but static here) – use level
    df['alpha_97'] = -debt_eq * (1 + sector_mean) * ret_1d
    df['alpha_98'] = -debt_eq * (1 + sector_breadth) * ret_5d

    # Hypothesis 47: Market cap weighted sentiment (size effect)
    df['alpha_99'] = mcap * sector_mean * ret_1d
    df['alpha_100'] = mcap * sector_breadth * ret_5d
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
    "NVB": "National Citizen Bank",
    "KLB": "Kien Long Bank",
    "OCB":"Orient Commercial Bank",
    "MSB": "Vietnam Maritime Bank",
    "VBB": "VietBank",
    "VAB": "Vietnam Asia Bank",
}

def apply_alphas_company(df, ticker):
    if ticker not in TICKER_DICT:
        raise ValueError(f"Ticker {ticker} not found in TICKER_DICT.")
    df = apply_alphas(df)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    return df
