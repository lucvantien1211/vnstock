import pandas as pd
import numpy as np

   
def apply_alphas(df):
    sent_cols = [
        'polarity_score_ACB', 'polarity_score_BID', 'polarity_score_CTG',
        'polarity_score_HDB', 'polarity_score_MBB', 'polarity_score_SSB',
        'polarity_score_VCB', 'polarity_score_TCB', 'polarity_score_EIB',
        'polarity_score_SHB', 'polarity_score_ABB', 'polarity_score_SGB',
        'polarity_score_LPB', 'polarity_score_BAB', 'polarity_score_VPB',
        'polarity_score_NAB', 'polarity_score_TPB', 'polarity_score_BVB',
        'polarity_score_STB', 'polarity_score_PGB', 'polarity_score_VIB',
        'polarity_score_KLB', 'polarity_score_OCB', 'polarity_score_MSB',
        'polarity_score_VBB'
    ]

    # --- Aggregate sentiment signals ---
    sector_mean = df[sent_cols].mean(axis=1, skipna=True).fillna(0)
    sector_std = df[sent_cols].std(axis=1, skipna=True).fillna(0)
    sector_pos = (df[sent_cols] > 0).sum(axis=1)
    sector_neg = (df[sent_cols] < 0).sum(axis=1)
    sector_breadth = (sector_pos - sector_neg).fillna(0)
    sector_max = df[sent_cols].max(axis=1).fillna(0)
    sector_min = df[sent_cols].min(axis=1).fillna(0)

    # --- Sentiment momentum (daily change) for selected banks ---
    mom_ACB = df['polarity_score_ACB'].diff()
    mom_BID = df['polarity_score_BID'].diff()
    mom_CTG = df['polarity_score_CTG'].diff()
    mom_VCB = df['polarity_score_VCB'].diff()
    mom_TCB = df['polarity_score_TCB'].diff()

    # --- Relative sentiment (bank vs sector mean) ---
    rel_ACB = df['polarity_score_ACB'] - sector_mean
    rel_BID = df['polarity_score_BID'] - sector_mean
    rel_CTG = df['polarity_score_CTG'] - sector_mean
    rel_VCB = df['polarity_score_VCB'] - sector_mean
    rel_TCB = df['polarity_score_TCB'] - sector_mean

    # ============================================================
    # ALPHAS 1–25: Individual sentiment × diverse regular features
    # ============================================================
    df['alpha_1'] = df['close_pct_2D'] * (1 + df['polarity_score_ACB'].fillna(0))
    df['alpha_2'] = df['close_pct_7D'] * (1 + df['polarity_score_BID'].fillna(0))
    df['alpha_3'] = df['close_pct_30D'] * (1 + df['polarity_score_CTG'].fillna(0))
    df['alpha_4'] = df['volume_pct_1D'] * (1 + df['polarity_score_HDB'].fillna(0))
    df['alpha_5'] = df['volume_pct_7D'] * (1 + df['polarity_score_MBB'].fillna(0))
    df['alpha_6'] = df['close_std_ratio_5_30'] * (1 + df['polarity_score_SSB'].fillna(0))
    df['alpha_7'] = df['volume_mean_ratio_5_30'] * (1 + df['polarity_score_VCB'].fillna(0))
    df['alpha_8'] = df['ticker_rsi_14D'] * (1 + df['polarity_score_TCB'].fillna(0))
    df['alpha_9'] = (70 - df['ticker_rsi_14D']) * (1 + df['polarity_score_EIB'].fillna(0))
    df['alpha_10'] = df['ticker_ovn_price_pct_change'] * (1 + df['polarity_score_SHB'].fillna(0))
    df['alpha_11'] = df['vn30_close_pct_1D'] * (1 + df['polarity_score_ABB'].fillna(0))
    df['alpha_12'] = df['gold_buy_price_pct_7D'] * (1 + df['polarity_score_SGB'].fillna(0))
    df['alpha_13'] = df['ROE (%)_pct_1Q'] * (1 + df['polarity_score_LPB'].fillna(0))
    df['alpha_14'] = df['P/E_pct_1Q'] * (1 + df['polarity_score_BAB'].fillna(0))
    df['alpha_15'] = (df['close_ewm_10'] / df['close'] - 1) * (1 + df['polarity_score_VPB'].fillna(0))
    df['alpha_16'] = (df['close'] / df['close_ewm_50'] - 1) * (1 + df['polarity_score_NAB'].fillna(0))
    df['alpha_17'] = ((df['close'] - df['close_ewm_20']) / df['close_ewm_20']) * (1 + df['polarity_score_TPB'].fillna(0))
    df['alpha_18'] = df['close_pct_60D'] * (1 + df['polarity_score_BVB'].fillna(0))
    df['alpha_19'] = df['high_pct_2D'] * (1 + df['polarity_score_STB'].fillna(0))
    df['alpha_20'] = df['low_pct_2D'] * (1 + df['polarity_score_PGB'].fillna(0))
    df['alpha_21'] = df['open_pct_2D'] * (1 + df['polarity_score_VIB'].fillna(0))
    df['alpha_22'] = df['avg_price_pct_2D'] * (1 + df['polarity_score_KLB'].fillna(0))
    df['alpha_23'] = (df['close_std_5'] / df['close_mean_5']) * (1 + df['polarity_score_OCB'].fillna(0))
    df['alpha_24'] = (df['volume_std_5'] / df['volume_mean_5']) * (1 + df['polarity_score_MSB'].fillna(0))
    df['alpha_25'] = (df['avg_price_std_5'] / df['avg_price_mean_5']) * (1 + df['polarity_score_VBB'].fillna(0))

    # ============================================================
    # ALPHAS 26–100: Aggregated sentiment and multi‑factor signals
    # ============================================================

    # --- Momentum + sector sentiment ---
    df['alpha_26'] = df['close_pct_7D'] * (1 + sector_mean)
    df['alpha_27'] = df['close_pct_7D'] * (1 - sector_std)          # high dispersion dampens
    df['alpha_28'] = df['close_pct_30D'] * (1 + sector_breadth)
    df['alpha_29'] = df['close_pct_1D'] * (1 + sector_mean - sector_std)
    df['alpha_30'] = df['close_pct_2D'] * (1 + sector_max)           # best sentiment boost

    # --- Reversal / RSI + sentiment ---
    df['alpha_31'] = (70 - df['ticker_rsi_14D']) * (1 + sector_mean) # oversold + positive sentiment
    df['alpha_32'] = (df['ticker_rsi_14D'] - 30) * (1 - sector_mean) # overbought + negative sentiment
    df['alpha_33'] = (df['ticker_rsi_7D'] - 50) * (1 + sector_breadth)

    # --- Volume + sentiment ---
    df['alpha_34'] = df['volume_pct_1D'] * (1 + sector_mean)
    df['alpha_35'] = df['volume_pct_7D'] * (1 + sector_breadth)
    df['alpha_36'] = df['volume_pct_30D'] * (1 + sector_mean)
    df['alpha_37'] = df['volume_mean_ratio_5_30'] * (1 + sector_mean)
    df['alpha_38'] = df['volume_mean_ratio_5_60'] * (1 + sector_breadth)

    # --- Volatility + sentiment ---
    df['alpha_39'] = df['close_std_ratio_5_30'] * (1 + sector_mean)
    df['alpha_40'] = df['close_std_ratio_5_60'] * (1 - sector_std)
    df['alpha_41'] = (df['close_std_5'] / df['close_mean_5']) * (1 - sector_std)
    df['alpha_42'] = (df['volume_std_5'] / df['volume_mean_5']) * (1 + sector_mean)

    # --- Market (VN30) + sentiment ---
    df['alpha_43'] = df['vn30_close_pct_1D'] * (1 + sector_mean)
    df['alpha_44'] = df['vn30_close_pct_7D'] * (1 + sector_breadth)
    df['alpha_45'] = df['vn30_close_pct_30D'] * (1 + sector_mean)
    df['alpha_46'] = df['vn30_avg_price_pct_7D'] * (1 + sector_mean)

    # --- Gold + sentiment (safe haven) ---
    df['alpha_47'] = df['gold_buy_price_pct_7D'] * (1 - sector_mean) # gold up + negative sentiment → risk‑off
    df['alpha_48'] = df['gold_sell_price_pct_7D'] * (1 - sector_mean)
    df['alpha_49'] = df['gold_buy_price_pct_30D'] * (1 - sector_breadth)

    # --- Fundamentals + sentiment ---
    df['alpha_50'] = df['ROE (%)_pct_1Q'] * (1 + sector_mean)
    df['alpha_51'] = df['Net Profit Margin (%)_pct_1Q'] * (1 + sector_mean)
    df['alpha_52'] = df['EPS (VND)_pct_1Q'] * (1 + sector_breadth)
    df['alpha_53'] = df['BVPS (VND)_pct_1Q'] * (1 + sector_mean)
    df['alpha_54'] = df['P/E_pct_1Q'] * (1 - sector_mean)            # cheaper + positive sentiment
    df['alpha_55'] = df['P/B_pct_1Q'] * (1 - sector_mean)

    # --- Technical (EWMA, OVN) + sentiment ---
    df['alpha_56'] = (df['close_ewm_10'] / df['close'] - 1) * (1 + sector_mean)
    df['alpha_57'] = (df['close'] / df['close_ewm_50'] - 1) * (1 + sector_mean)
    df['alpha_58'] = ((df['close'] - df['close_ewm_20']) / df['close_ewm_20']) * (1 + sector_breadth)
    df['alpha_59'] = ((df['close'] - df['close_ewm_100']) / df['close_ewm_100']) * (1 + sector_mean)
    df['alpha_60'] = df['ticker_ovn_price_pct_change'] * (1 + sector_mean)

    # --- Cross‑sectional dispersion / breadth ---
    df['alpha_61'] = df['close_pct_2D'] * (1 + sector_std)           # high dispersion = uncertainty
    df['alpha_62'] = df['close_pct_7D'] * (1 - sector_std)           # low dispersion = calm
    df['alpha_63'] = df['close_pct_30D'] * (1 + sector_breadth)
    df['alpha_64'] = df['close_pct_2D'] * (1 + sector_pos)           # many positive banks
    df['alpha_65'] = df['close_pct_2D'] * (1 - sector_neg)           # few negative banks

    # --- Price‑volume interaction + sentiment ---
    df['alpha_66'] = (df['close_pct_1D'] * df['volume_pct_1D']) * (1 + sector_mean)
    df['alpha_67'] = (df['close_pct_2D'] * df['volume_pct_2D']) * (1 + sector_breadth)
    df['alpha_68'] = (df['close_pct_7D'] * df['volume_pct_7D']) * (1 + sector_mean)
    df['alpha_69'] = (df['close_pct_30D'] * df['volume_pct_30D']) * (1 + sector_mean)
    df['alpha_70'] = (df['close_pct_60D'] * df['volume_pct_60D']) * (1 + sector_mean)

    # --- Multi‑factor combinations ---
    df['alpha_71'] = (df['close_pct_2D'] - df['close_pct_7D']) * (1 + sector_mean)  # short‑term acceleration
    df['alpha_72'] = (df['close_pct_7D'] - df['close_pct_30D']) * (1 + sector_mean)
    df['alpha_73'] = (df['close_pct_30D'] - df['close_pct_60D']) * (1 + sector_breadth)
    df['alpha_74'] = (df['close_pct_60D'] - df['close_pct_90D']) * (1 + sector_mean)
    df['alpha_75'] = (df['close_pct_2D'] - df['close_pct_1D']) * (1 + sector_mean)  # momentum change

    # --- Sentiment momentum (daily change) ---
    df['alpha_76'] = df['close_pct_2D'] * (1 + mom_ACB.fillna(0))
    df['alpha_77'] = df['close_pct_2D'] * (1 + mom_BID.fillna(0))
    df['alpha_78'] = df['close_pct_2D'] * (1 + mom_CTG.fillna(0))
    df['alpha_79'] = df['close_pct_2D'] * (1 + mom_VCB.fillna(0))
    df['alpha_80'] = df['close_pct_2D'] * (1 + mom_TCB.fillna(0))

    # --- Relative sentiment (bank vs sector mean) ---
    df['alpha_81'] = df['close_pct_2D'] * (1 + rel_ACB.fillna(0))
    df['alpha_82'] = df['close_pct_2D'] * (1 + rel_BID.fillna(0))
    df['alpha_83'] = df['close_pct_2D'] * (1 + rel_CTG.fillna(0))
    df['alpha_84'] = df['close_pct_2D'] * (1 + rel_VCB.fillna(0))
    df['alpha_85'] = df['close_pct_2D'] * (1 + rel_TCB.fillna(0))

    # --- Calendar + sentiment ---
    df['alpha_86'] = df['2_calendar_rolling_avg_price'] * (1 + sector_mean)
    df['alpha_87'] = (df['close'] - df['2_calendar_rolling_avg_price']) * (1 + sector_breadth)
    df['alpha_88'] = (df['close'] / df['2_calendar_rolling_avg_price'] - 1) * (1 + sector_mean)

    # --- Additional diversified signals ---
    df['alpha_89'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + sector_breadth)
    df['alpha_90'] = df['close_pct_7D'] * (1 + sector_mean) * (1 - sector_std)
    df['alpha_91'] = df['volume_pct_1D'] * (1 + sector_mean) * (1 + sector_breadth)
    df['alpha_92'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_ACB'].fillna(0))
    df['alpha_93'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_BID'].fillna(0))
    df['alpha_94'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_CTG'].fillna(0))
    df['alpha_95'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_VCB'].fillna(0))
    df['alpha_96'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_TCB'].fillna(0))
    df['alpha_97'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_HDB'].fillna(0))
    df['alpha_98'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_MBB'].fillna(0))
    df['alpha_99'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_SSB'].fillna(0))
    df['alpha_100'] = df['close_pct_2D'] * (1 + sector_mean) * (1 + df['polarity_score_EIB'].fillna(0))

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
