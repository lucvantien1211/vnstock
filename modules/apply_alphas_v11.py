import numpy as np
import pandas as pd


def apply_alphas(df):
# 1-10: Momentum (close pct) × sentiment
    df['alpha_1'] = df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_2'] = df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_3'] = df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_4'] = df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_5'] = df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_6'] = df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_7'] = df['close_pct_7D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_8'] = df['close_pct_7D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_9'] = df['close_pct_7D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_10'] = df['close_pct_2D'] * (1 + 0.5 * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']) + 0.5 * (df['title_sent_neg_disc'] + df['content_sent_neg_disc']))

    # 11-20: High/Low/Open pct × sentiment
    df['alpha_11'] = df['high_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_12'] = df['low_pct_1D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_13'] = df['open_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_14'] = df['high_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_15'] = df['low_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_16'] = df['open_pct_2D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_17'] = df['high_pct_7D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_18'] = df['low_pct_7D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_19'] = df['open_pct_7D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_20'] = (df['high_pct_1D'] - df['low_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_neg_disc'])

    # 21-30: EWM differences × sentiment
    df['alpha_21'] = (df['close_ewm_10'] - df['close_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_22'] = (df['close_ewm_10'] - df['close_ewm_20']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_23'] = (df['high_ewm_10'] - df['high_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_24'] = (df['low_ewm_10'] - df['low_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_25'] = (df['open_ewm_10'] - df['open_ewm_20']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_26'] = (df['avg_price_ewm_10'] - df['avg_price_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_27'] = (df['close_ewm_10'] - df['close_ewm_20']) * (1 + 0.5 * (df['title_sent_pos_disc'] + df['content_sent_pos_disc']) + 0.5 * (df['title_sent_neg_disc'] + df['content_sent_neg_disc']))
    df['alpha_28'] = (df['high_ewm_10'] - df['high_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_29'] = (df['low_ewm_10'] - df['low_ewm_20']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_30'] = (df['volume_ewm_10'] - df['volume_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])

    # 31-40: Volatility (std) × sentiment
    df['alpha_31'] = df['close_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_32'] = df['avg_price_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_33'] = df['avg_price_std_30'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_34'] = df['close_std_5'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_35'] = df['avg_price_std_5'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_36'] = df['volume_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_37'] = df['volume_std_30'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_38'] = (df['close_std_5'] / df['close_mean_5']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_39'] = (df['avg_price_std_30'] - df['avg_price_std_5']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_40'] = (df['volume_std_30'] - df['volume_std_5']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])

    # 41-50: Volume-price interaction × sentiment
    df['alpha_41'] = df['volume_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_42'] = df['volume_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_43'] = df['volume_pct_7D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_44'] = (df['close_pct_1D'] * df['volume_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_45'] = (df['close_pct_2D'] * df['volume_pct_2D']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_46'] = (df['close_pct_7D'] * df['volume_pct_7D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_47'] = (df['volume_mean_5'] - df['volume_mean_30']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_48'] = (df['volume_ewm_10'] - df['volume_mean_30']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_49'] = (df['volume_pct_1D'] - df['close_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_50'] = (df['volume_pct_2D'] - df['close_pct_2D']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])

    # 51-60: VN30 index-related × sentiment
    df['alpha_51'] = df['vn30_close_pct_1D'] * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_52'] = df['vn30_close_pct_2D'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_53'] = df['vn30_close_pct_7D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_54'] = (df['vn30_high_pct_1D'] - df['vn30_low_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_55'] = (df['vn30_open_pct_2D'] - df['vn30_close_pct_2D']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_56'] = (df['vn30_close_ewm_10'] - df['vn30_close_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_57'] = (df['vn30_avg_price_pct_1D'] - df['close_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_58'] = (df['vn30_volume_ewm_10'] - df['vn30_volume_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_59'] = (df['vn30_high_pct_7D'] - df['high_pct_7D']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_60'] = (df['vn30_close_pct_2D'] - df['close_pct_2D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])

    # 61-70: Mean-based × sentiment
    df['alpha_61'] = (df['close'] - df['close_mean_5']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_62'] = (df['close'] - df['close_mean_5']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_63'] = (df['avg_price_mean_5'] - df['avg_price_std_5']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_64'] = (df['close_mean_5'] - df['avg_price_mean_5']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_65'] = (df['avg_price_mean_5'] - df['close_mean_5']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_66'] = (df['volume_mean_5'] - df['volume_mean_30']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_67'] = (df['avg_price_mean_5'] - df['avg_price_ewm_10']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_68'] = (df['close'] - df['avg_price_ewm_10']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_69'] = (df['close'] - df['avg_price_ewm_20']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_70'] = (df['avg_price_mean_5'] - df['avg_price_std_30']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])

    # 71-80: Combined signals × sentiment
    df['alpha_71'] = (df['close_pct_1D'] + df['close_pct_2D']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_72'] = (df['close_pct_1D'] - df['close_pct_7D']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_73'] = (df['high_pct_1D'] + df['low_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_74'] = (df['open_pct_1D'] - df['close_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_75'] = (df['close_ewm_10'] - df['close_mean_5']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_76'] = (df['avg_price_ewm_10'] - df['avg_price_mean_5']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_77'] = (df['close_pct_2D'] * df['volume_ewm_10']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_78'] = (df['close_pct_1D'] * df['avg_price_std_5']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_79'] = (df['close_pct_7D'] * df['avg_price_std_30']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
    df['alpha_80'] = (df['close_pct_1D'] + df['volume_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])

    # 81-90: Conditional filters based on sentiment (using np.where equivalent via multiplication)
    df['alpha_81'] = df['close_pct_2D'] * (df['title_sent_pos_disc'] + df['title_sent_neg_disc'] + 1) * ((df['title_sent_pos_disc'] + df['title_sent_neg_disc']) != 0)
    df['alpha_82'] = df['close_pct_2D'] * (df['content_sent_pos_disc'] + df['content_sent_neg_disc'] + 1) * ((df['content_sent_pos_disc'] + df['content_sent_neg_disc']) != 0)
    df['alpha_83'] = df['close_pct_1D'] * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']) * ((df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']) != 0)
    df['alpha_84'] = df['close_pct_7D'] * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']) * ((df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']) != 0)
    df['alpha_85'] = df['close_pct_1D'] * (1 + 2 * (df['title_sent_pos_disc'] + df['content_sent_pos_disc'])) * (1 + 2 * (df['title_sent_neg_disc'] + df['content_sent_neg_disc']))
    df['alpha_86'] = df['close_pct_2D'] * (1 + df['title_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_87'] = df['close_pct_2D'] * (1 + df['content_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_88'] = df['close_pct_1D'] * (1 + df['title_sent_pos_disc'] - df['content_sent_neg_disc'])
    df['alpha_89'] = df['close_pct_1D'] * (1 + df['content_sent_pos_disc'] - df['title_sent_neg_disc'])
    df['alpha_90'] = df['close_pct_7D'] * (1 + df['title_sent_pos_disc'] - df['title_sent_neg_disc'] + df['content_sent_pos_disc'] - df['content_sent_neg_disc'])

    # 91-100: Other mixed signals
    df['alpha_91'] = (df['close_pct_1D'] / (df['avg_price_std_5'] + 1e-9)) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_92'] = (df['close_pct_2D'] / (df['avg_price_std_30'] + 1e-9)) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_93'] = (df['close_pct_1D'] - df['vn30_close_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_94'] = (df['close_pct_2D'] - df['vn30_close_pct_2D']) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_95'] = (df['close_ewm_10'] - df['close_ewm_20']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']) * (df['volume_ewm_10'] / (df['volume_mean_30'] + 1e-9))
    df['alpha_96'] = (df['close_pct_1D'] * df['volume_mean_5'] / (df['volume_mean_30'] + 1e-9)) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_97'] = (df['close_pct_2D'] * df['avg_price_ewm_10'] / (df['avg_price_mean_5'] + 1e-9)) * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    df['alpha_98'] = (df['high_pct_1D'] - df['low_pct_1D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc']) * (df['close_std_5'] / (df['close_mean_5'] + 1e-9))
    df['alpha_99'] = (df['close_pct_7D'] * df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-9)) * (1 + df['title_sent_pos_disc'] + df['title_sent_neg_disc'])
    df['alpha_100'] = (df['close_pct_1D'] + df['close_pct_2D'] + df['close_pct_7D']) * (1 + df['title_sent_pos_disc'] + df['content_sent_pos_disc'] + df['title_sent_neg_disc'] + df['content_sent_neg_disc'])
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