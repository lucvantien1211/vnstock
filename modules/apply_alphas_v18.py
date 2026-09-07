import pandas as pd
import numpy as np

   
def apply_alphas(df):
    sent_cols = [c for c in df.columns if c.startswith('polarity_score_')]
    for c in sent_cols:
        df[c] = df[c].fillna(0)

    sent_mean = df[sent_cols].mean(axis=1)
    sent_std = df[sent_cols].std(axis=1)
    sent_max = df[sent_cols].max(axis=1)
    sent_min = df[sent_cols].min(axis=1)
    sent_median = df[sent_cols].median(axis=1)
    sent_pos = (df[sent_cols] > 0).sum(axis=1)
    sent_neg = (df[sent_cols] < 0).sum(axis=1)
    sent_neu = len(sent_cols) - sent_pos - sent_neg
    sent_range = sent_max - sent_min
    sent_mean_1d = sent_mean.diff()
    sent_mean_7d = sent_mean - sent_mean.shift(7)
    sent_mean_30d = sent_mean - sent_mean.shift(30)
    sent_breadth = sent_pos / len(sent_cols)

    # Additional causal aggregates
    sent_std_1d = sent_std.diff()
    sent_max_1d = sent_max.diff()
    sent_min_1d = sent_min.diff()

    # Alpha definitions
    df['alpha_1'] = df['close_pct_2D'] * (1 + sent_mean)
    df['alpha_2'] = df['close_pct_7D'] * (1 + sent_std)
    df['alpha_3'] = df['close_pct_30D'] * (1 + sent_median)
    df['alpha_4'] = df['close_pct_60D'] * (1 + sent_range)
    df['alpha_5'] = df['close_pct_90D'] * (1 + sent_breadth)
    df['alpha_6'] = df['close_pct_1D'] * (1 + sent_pos)
    df['alpha_7'] = df['close_pct_2D'] * (1 + sent_neg)
    df['alpha_8'] = df['close_pct_7D'] * (1 + sent_mean_1d)
    df['alpha_9'] = df['close_pct_30D'] * (1 + sent_mean_7d)
    df['alpha_10'] = df['close_pct_60D'] * (1 + sent_mean_30d)

    df['alpha_11'] = df['volume_pct_1D'] * (1 + sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_12'] = df['volume_pct_7D'] * (1 + sent_std) * (1 + df['close_pct_7D'])
    df['alpha_13'] = df['volume_pct_30D'] * (1 + sent_median) * (1 + df['close_pct_30D'])
    df['alpha_14'] = df['volume_mean_ratio_5_30'] * (1 + sent_range)
    df['alpha_15'] = df['volume_std_ratio_5_30'] * (1 + sent_breadth)
    df['alpha_16'] = df['volume_mean_ratio_5_60'] * (1 + sent_mean_1d)
    df['alpha_17'] = df['volume_std_ratio_5_60'] * (1 + sent_mean_7d)
    df['alpha_18'] = df['volume_mean_ratio_30_60'] * (1 + sent_std_1d)
    df['alpha_19'] = df['volume_std_ratio_30_60'] * (1 + sent_max_1d)
    df['alpha_20'] = df['volume_pct_2D'] * (1 + sent_min_1d)

    df['alpha_21'] = (df['ticker_rsi_14D'] - 50) * (1 + sent_mean)
    df['alpha_22'] = (df['ticker_rsi_30D'] - 50) * (1 + sent_std)
    df['alpha_23'] = (50 - df['ticker_rsi_7D']) * (1 + sent_median)
    df['alpha_24'] = (df['ticker_rsi_60D'] - 50) * (1 + sent_range)
    df['alpha_25'] = (df['ticker_rsi_90D'] - 50) * (1 + sent_breadth)
    df['alpha_26'] = df['ticker_ovn_price_pct_change'] * (1 + sent_mean_1d)
    df['alpha_27'] = (df['close'] - df['close_ewm_10']) / df['close_ewm_10'] * (1 + sent_mean)
    df['alpha_28'] = (df['close_ewm_10'] - df['close_ewm_20']) / df['close_ewm_20'] * (1 + sent_std)
    df['alpha_29'] = (df['close_ewm_20'] - df['close_ewm_50']) / df['close_ewm_50'] * (1 + sent_median)
    df['alpha_30'] = (df['close_ewm_50'] - df['close_ewm_100']) / df['close_ewm_100'] * (1 + sent_range)

    df['alpha_31'] = df['vn30_close_pct_1D'] * (1 + sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_32'] = df['vn30_close_pct_7D'] * (1 + sent_std) * (1 + df['close_pct_7D'])
    df['alpha_33'] = df['vn30_close_pct_30D'] * (1 + sent_median) * (1 + df['close_pct_30D'])
    df['alpha_34'] = (df['vn30_ticker_rsi_14D'] - 50) * (1 + sent_mean_1d)
    df['alpha_35'] = (df['vn30_close_ewm_10'] - df['vn30_close_ewm_20']) / df['vn30_close_ewm_20'] * (1 + sent_breadth)
    df['alpha_36'] = df['gold_buy_price_pct_1D'] * (1 + sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_37'] = df['gold_sell_price_pct_7D'] * (1 + sent_std) * (1 + df['close_pct_7D'])
    df['alpha_38'] = df['gold_buy_price_pct_30D'] * (1 + sent_median) * (1 + df['close_pct_30D'])
    df['alpha_39'] = df['gold_sell_price_pct_60D'] * (1 + sent_range) * (1 + df['close_pct_60D'])
    df['alpha_40'] = df['gold_buy_price_pct_90D'] * (1 + sent_mean_7d) * (1 + df['close_pct_90D'])

    df['alpha_41'] = df['P/E'] * (1 + sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_42'] = df['P/B'] * (1 + sent_std) * (1 + df['close_pct_7D'])
    df['alpha_43'] = df['ROE (%)'] * (1 + sent_median) * (1 + df['close_pct_30D'])
    df['alpha_44'] = df['ROA (%)'] * (1 + sent_range) * (1 + df['close_pct_60D'])
    df['alpha_45'] = df['EPS (VND)'] * (1 + sent_breadth) * (1 + df['close_pct_90D'])
    df['alpha_46'] = df['BVPS (VND)'] * (1 + sent_mean_1d) * (1 + df['close_pct_2D'])
    df['alpha_47'] = df['Debt/Equity'] * (1 + sent_std_1d) * (1 + df['close_pct_7D'])
    df['alpha_48'] = df['Market Capital (Bn. VND)'] * (1 + sent_mean_7d) * (1 + df['close_pct_30D'])
    df['alpha_49'] = df['Net Profit Margin (%)'] * (1 + sent_max_1d) * (1 + df['close_pct_60D'])
    df['alpha_50'] = df['Financial Leverage'] * (1 + sent_min_1d) * (1 + df['close_pct_90D'])

    df['alpha_51'] = (sent_mean - sent_median) / (sent_std + 1e-9) * df['close_pct_2D']
    df['alpha_52'] = (sent_max - sent_min) / (sent_mean.abs() + 1e-9) * df['close_pct_7D']
    df['alpha_53'] = (sent_pos - sent_neg) / len(sent_cols) * df['close_pct_30D']
    df['alpha_54'] = (sent_neu / len(sent_cols)) * df['close_pct_60D']
    df['alpha_55'] = (sent_std / (sent_mean.abs() + 1e-9)) * df['close_pct_90D']
    df['alpha_56'] = (sent_mean - sent_mean.shift(1)) * (1 + df['close_pct_1D'])
    df['alpha_57'] = (sent_mean - sent_mean.shift(7)) * (1 + df['close_pct_7D'])
    df['alpha_58'] = (sent_mean - sent_mean.shift(30)) * (1 + df['close_pct_30D'])
    df['alpha_59'] = (sent_std - sent_std.shift(7)) * (1 + df['close_pct_60D'])
    df['alpha_60'] = (sent_range - sent_range.shift(30)) * (1 + df['close_pct_90D'])

    df['alpha_61'] = (df['polarity_score_ACB'] - sent_mean) * (1 + df['close_pct_2D'])
    df['alpha_62'] = (df['polarity_score_BID'] - sent_mean) * (1 + df['close_pct_7D'])
    df['alpha_63'] = (df['polarity_score_CTG'] - sent_mean) * (1 + df['close_pct_30D'])
    df['alpha_64'] = (df['polarity_score_HDB'] - sent_mean) * (1 + df['close_pct_60D'])
    df['alpha_65'] = (df['polarity_score_MBB'] - sent_mean) * (1 + df['close_pct_90D'])
    df['alpha_66'] = (df['polarity_score_SSB'] - sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_67'] = (df['polarity_score_VCB'] - sent_mean) * (1 + df['close_pct_2D'])
    df['alpha_68'] = (df['polarity_score_TCB'] - sent_mean) * (1 + df['close_pct_7D'])
    df['alpha_69'] = (df['polarity_score_EIB'] - sent_mean) * (1 + df['close_pct_30D'])
    df['alpha_70'] = (df['polarity_score_SHB'] - sent_mean) * (1 + df['close_pct_60D'])

    df['alpha_71'] = (df['polarity_score_ABB'] - sent_mean) * (1 + df['close_pct_90D'])
    df['alpha_72'] = (df['polarity_score_SGB'] - sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_73'] = (df['polarity_score_LPB'] - sent_mean) * (1 + df['close_pct_2D'])
    df['alpha_74'] = (df['polarity_score_BAB'] - sent_mean) * (1 + df['close_pct_7D'])
    df['alpha_75'] = (df['polarity_score_VPB'] - sent_mean) * (1 + df['close_pct_30D'])
    df['alpha_76'] = (df['polarity_score_NAB'] - sent_mean) * (1 + df['close_pct_60D'])
    df['alpha_77'] = (df['polarity_score_TPB'] - sent_mean) * (1 + df['close_pct_90D'])
    df['alpha_78'] = (df['polarity_score_BVB'] - sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_79'] = (df['polarity_score_STB'] - sent_mean) * (1 + df['close_pct_2D'])
    df['alpha_80'] = (df['polarity_score_PGB'] - sent_mean) * (1 + df['close_pct_7D'])

    df['alpha_81'] = (df['polarity_score_VIB'] - sent_mean) * (1 + df['close_pct_30D'])
    df['alpha_82'] = (df['polarity_score_KLB'] - sent_mean) * (1 + df['close_pct_60D'])
    df['alpha_83'] = (df['polarity_score_OCB'] - sent_mean) * (1 + df['close_pct_90D'])
    df['alpha_84'] = (df['polarity_score_MSB'] - sent_mean) * (1 + df['close_pct_1D'])
    df['alpha_85'] = (df['polarity_score_VBB'] - sent_mean) * (1 + df['close_pct_2D'])
    df['alpha_86'] = (df['polarity_score_ACB'] - sent_median) * (1 + df['close_pct_7D'])
    df['alpha_87'] = (df['polarity_score_BID'] - sent_median) * (1 + df['close_pct_30D'])
    df['alpha_88'] = (df['polarity_score_CTG'] - sent_median) * (1 + df['close_pct_60D'])
    df['alpha_89'] = (df['polarity_score_HDB'] - sent_median) * (1 + df['close_pct_90D'])
    df['alpha_90'] = (df['polarity_score_MBB'] - sent_median) * (1 + df['close_pct_1D'])

    df['alpha_91'] = (df['polarity_score_SSB'] - sent_median) * (1 + df['close_pct_2D'])
    df['alpha_92'] = (df['polarity_score_VCB'] - sent_median) * (1 + df['close_pct_7D'])
    df['alpha_93'] = (df['polarity_score_TCB'] - sent_median) * (1 + df['close_pct_30D'])
    df['alpha_94'] = (df['polarity_score_EIB'] - sent_median) * (1 + df['close_pct_60D'])
    df['alpha_95'] = (df['polarity_score_SHB'] - sent_median) * (1 + df['close_pct_90D'])
    df['alpha_96'] = (df['polarity_score_ABB'] - sent_median) * (1 + df['close_pct_1D'])
    df['alpha_97'] = (df['polarity_score_SGB'] - sent_median) * (1 + df['close_pct_2D'])
    df['alpha_98'] = (df['polarity_score_LPB'] - sent_median) * (1 + df['close_pct_7D'])
    df['alpha_99'] = (df['polarity_score_BAB'] - sent_median) * (1 + df['close_pct_30D'])
    df['alpha_100'] = (df['polarity_score_VPB'] - sent_median) * (1 + df['close_pct_60D'])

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
