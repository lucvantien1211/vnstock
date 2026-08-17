import pandas as pd
import numpy as np

sent_cols = [
    "polarity_score_ACB",
    "polarity_score_BID",
    "polarity_score_CTG",
    "polarity_score_HDB",
    "polarity_score_MBB",
    "polarity_score_SSB",
    "polarity_score_VCB",
    "polarity_score_TCB",
    "polarity_score_EIB",
    "polarity_score_SHB",
    "polarity_score_ABB",
    "polarity_score_SGB",
    "polarity_score_LPB",
    "polarity_score_BAB",
    "polarity_score_VPB",
    "polarity_score_NAB",
    "polarity_score_TPB",
    "polarity_score_BVB",
    "polarity_score_STB",
    "polarity_score_PGB",
    "polarity_score_VIB",
    "polarity_score_KLB",
    "polarity_score_OCB",
    "polarity_score_MSB",
    "polarity_score_VBB",
]
def apply_alphas(df):
    # Causal missing-news indicator before neutral fill
    missing_flags = df[sent_cols].isna().astype(float)
    missing_ratio = missing_flags.sum(axis=1) / len(sent_cols)

    for c in sent_cols:
        df[c] = df[c].fillna(0.0)

    # Individual sentiment views
    s = {c.replace("polarity_score_", ""): df[c] for c in sent_cols}

    # Cross-bank sentiment aggregates
    sector_sent_mean = df[sent_cols].mean(axis=1)
    sector_sent_std = df[sent_cols].std(axis=1)
    sector_sent_disp = df[sent_cols].max(axis=1) - df[sent_cols].min(axis=1)
    sector_sent_breadth = (df[sent_cols] > 0).sum(axis=1) / len(sent_cols)
    sector_sent_mom_1 = sector_sent_mean.diff(1)
    sector_sent_mom_5 = sector_sent_mean.diff(5)
    sector_sent_z = (
        (sector_sent_mean - sector_sent_mean.expanding().mean())
        / sector_sent_mean.expanding().std().replace(0, np.nan)
    ).fillna(0)
    sector_sent_roll_std = sector_sent_mean.rolling(10).std()
    sector_sent_roll_mean = sector_sent_mean.rolling(10).mean()
    sector_sent_roll_z = (
        (sector_sent_mean - sector_sent_roll_mean)
        / sector_sent_roll_std.replace(0, np.nan)
    ).fillna(0)
    sector_sent_rel_max = df[sent_cols].max(axis=1) - sector_sent_mean
    sector_sent_rel_min = sector_sent_mean - df[sent_cols].min(axis=1)


    def zroll(s0, w):
        m = s0.rolling(w).mean()
        sd = s0.rolling(w).std()
        return ((s0 - m) / sd.replace(0, np.nan)).fillna(0)


    def ts_rank(s0, w):
        return s0.rolling(w).apply(lambda x: x.rank(pct=True).iloc[-1], raw=False)


    def cap(x):
        return pd.Series(x).astype(float).replace([np.inf, -np.inf], np.nan).fillna(0)


    # Causal price/volume normalization helpers
    price_z5 = ((df["close"] - df["close_mean_5"]) / df["close_std_5"].replace(0, np.nan)).fillna(0)
    price_z30 = ((df["close"] - df["close_mean_30"]) / df["close_std_30"].replace(0, np.nan)).fillna(0)
    price_z60 = ((df["close"] - df["close_mean_60"]) / df["close_std_60"].replace(0, np.nan)).fillna(0)
    price_z90 = ((df["close"] - df["close_mean_90"]) / df["close_std_90"].replace(0, np.nan)).fillna(0)
    volume_z5 = ((df["volume"] - df["volume_mean_5"]) / df["volume_std_5"].replace(0, np.nan)).fillna(0)
    volume_z30 = ((df["volume"] - df["volume_mean_30"]) / df["volume_std_30"].replace(0, np.nan)).fillna(0)
    avg_price_z30 = ((df["avg_price"] - df["avg_price_mean_30"]) / df["avg_price_std_30"].replace(0, np.nan)).fillna(0)

    # ----- Alpha formulas -----
    df["alpha_1"] = cap(df["close_pct_1D"] * (1 + s["ACB"]))
    df["alpha_2"] = cap(df["close_pct_2D"] * (1 + s["BID"]))
    df["alpha_3"] = cap(df["close_pct_7D"] * (1 + s["CTG"]))
    df["alpha_4"] = cap(df["volume_pct_1D"] * (1 + s["HDB"]))
    df["alpha_5"] = cap(df["avg_price_pct_7D"] * (1 + s["MBB"]))
    df["alpha_6"] = cap(price_z5 * (1 + s["SSB"]))
    df["alpha_7"] = cap(price_z30 * (1 + s["VCB"]))
    df["alpha_8"] = cap(volume_z5 * (1 + s["TCB"]))
    df["alpha_9"] = cap(df["close_pct_30D"] * (1 + s["EIB"]))
    df["alpha_10"] = cap(df["close_pct_60D"] * (1 + s["SHB"]))
    df["alpha_11"] = cap(df["close_pct_90D"] * (1 + s["ABB"]))
    df["alpha_12"] = cap((df["ticker_rsi_7D"] - 50) * (1 + s["SGB"]))
    df["alpha_13"] = cap((df["ticker_rsi_14D"] - 50) * (1 + s["LPB"]))
    df["alpha_14"] = cap(price_z60 * (1 + s["BAB"]))
    df["alpha_15"] = cap(volume_z30 * (1 + s["VPB"]))
    df["alpha_16"] = cap(((df["close"] / df["close_ewm_20"].replace(0, np.nan)) - 1) * (1 + s["NAB"]))
    df["alpha_17"] = cap(((df["close"] / df["close_ewm_50"].replace(0, np.nan)) - 1) * (1 + s["TPB"]))
    df["alpha_18"] = cap(df["high_pct_7D"] * (1 + s["BVB"]))
    df["alpha_19"] = cap(df["low_pct_7D"] * (1 + s["STB"]))
    df["alpha_20"] = cap(df["open_pct_1D"] * (1 + s["PGB"]))
    df["alpha_21"] = cap(df["avg_price_pct_30D"] * (1 + s["VIB"]))
    df["alpha_22"] = cap((df["close_mean_ratio_5_30"] - 1) * (1 + s["KLB"]))
    df["alpha_23"] = cap((df["volume_mean_ratio_5_30"] - 1) * (1 + s["OCB"]))
    df["alpha_24"] = cap(df["gold_buy_price_pct_30D"] * (1 + s["MSB"]))
    df["alpha_25"] = cap(df["vn30_close_pct_7D"] * (1 + s["VBB"]))

    df["alpha_26"] = cap(
        df["close_pct_7D"] * (1 + sector_sent_mean) +
        df["close_pct_1D"] * sector_sent_mom_1
    )
    df["alpha_27"] = cap(df["close_std_ratio_5_30"] * sector_sent_disp)
    df["alpha_28"] = cap(df["close_pct_2D"] * sector_sent_breadth)
    df["alpha_29"] = cap(df["close"].pct_change(5) * sector_sent_mom_5)
    df["alpha_30"] = cap(price_z30 * sector_sent_z)
    df["alpha_31"] = cap(price_z5 * (1 + sector_sent_mean))
    df["alpha_32"] = cap(volume_z5 * sector_sent_breadth)
    df["alpha_33"] = cap((df["ticker_rsi_7D"] - 50) * sector_sent_std)
    df["alpha_34"] = cap(
        df["gold_buy_price_pct_30D"] * (1 + sector_sent_mean) -
        df["gold_sell_price_pct_30D"] * sector_sent_std
    )
    df["alpha_35"] = cap(df["vn30_close_pct_7D"] * sector_sent_breadth)
    df["alpha_36"] = cap(
        ((df["high"] - df["low"]) / df["close"].replace(0, np.nan)) *
        sector_sent_disp
    )
    df["alpha_37"] = cap(
        ((df["close"] / df["close_ewm_20"].replace(0, np.nan)) - 1) *
        (1 + sector_sent_mean)
    )
    df["alpha_38"] = cap((df["volume_mean_ratio_5_30"] - 1) * (1 + sector_sent_mean))
    df["alpha_39"] = cap(avg_price_z30 * sector_sent_z)
    df["alpha_40"] = cap(
        ((df["vn30_close"] / df["vn30_close_ewm_20"].replace(0, np.nan)) - 1) *
        (1 + sector_sent_mean)
    )
    df["alpha_41"] = cap(price_z30 * sector_sent_disp)
    df["alpha_42"] = cap(
        (df["close_pct_7D"] - df["vn30_close_pct_7D"]) *
        (1 + sector_sent_mean)
    )
    df["alpha_43"] = cap(df["close_std_ratio_5_30"] * sector_sent_breadth)
    df["alpha_44"] = cap(df["volume_pct_7D"] * sector_sent_mom_5)
    df["alpha_45"] = cap((df["ticker_rsi_14D"] - 50) * sector_sent_roll_std)
    df["alpha_46"] = cap(df["ROE (%)"] * sector_sent_mean)
    df["alpha_47"] = cap(df["ROA (%)"] * sector_sent_breadth)
    df["alpha_48"] = cap(df["Net Profit Margin (%)"] * sector_sent_disp)
    df["alpha_49"] = cap(-df["P/E"] * sector_sent_mean)
    df["alpha_50"] = cap(df["Financial Leverage"] * sector_sent_std)

    df["alpha_51"] = cap(ts_rank(df["close_pct_2D"], 20) * (1 + sector_sent_mean))
    df["alpha_52"] = cap(zroll(df["close_pct_7D"], 20) * sector_sent_z)
    df["alpha_53"] = cap(zroll(df["volume_pct_1D"], 20) * sector_sent_breadth)
    df["alpha_54"] = cap(ts_rank(df["close_pct_7D"], 30) * sector_sent_mom_5)
    df["alpha_55"] = cap(price_z5 * sector_sent_rel_max)
    df["alpha_56"] = cap(-price_z5 * sector_sent_rel_min)
    df["alpha_57"] = cap(zroll(sector_sent_mean, 20) * df["close"].pct_change(5))
    df["alpha_58"] = cap(zroll(sector_sent_breadth, 20) * df["close_pct_7D"])
    df["alpha_59"] = cap(ts_rank(df["volume_mean_ratio_5_30"], 20) * sector_sent_disp)
    df["alpha_60"] = cap(zroll(df["volume_mean_ratio_5_30"], 30) * sector_sent_std)
    df["alpha_61"] = cap(zroll(df["close_std_ratio_5_30"], 20) * sector_sent_mean)
    df["alpha_62"] = cap(ts_rank(df["close_pct_30D"], 60) * (1 + sector_sent_breadth))
    df["alpha_63"] = cap(zroll(df["avg_price_pct_7D"], 30) * sector_sent_z)
    df["alpha_64"] = cap(zroll(df["vn30_close_pct_7D"], 20) * sector_sent_std)
    df["alpha_65"] = cap(zroll(df["gold_buy_price_pct_30D"], 30) * sector_sent_mean)
    df["alpha_66"] = cap(zroll(df["open_pct_7D"], 20) * sector_sent_breadth)
    df["alpha_67"] = cap(zroll(df["high_pct_7D"] - df["low_pct_7D"], 20) * sector_sent_disp)
    df["alpha_68"] = cap(ts_rank(df["volume_pct_7D"], 30) * sector_sent_rel_max)
    df["alpha_69"] = cap(zroll(df["close_mean_ratio_5_30"] - 1, 30) * sector_sent_mean)
    df["alpha_70"] = cap(ts_rank(df["close"] / df["close_ewm_20"], 20) * sector_sent_std)

    df["alpha_71"] = cap(-df["P/E"] * sector_sent_z)
    df["alpha_72"] = cap(df["EPS (VND)"] * (1 + sector_sent_mean))
    df["alpha_73"] = cap(df["BVPS (VND)"] * sector_sent_breadth)
    df["alpha_74"] = cap(-df["P/B"] * sector_sent_mean)
    df["alpha_75"] = cap(df["Market Capital (Bn. VND)"] * sector_sent_std)
    df["alpha_76"] = cap(df["Outstanding Share (Mil. Shares)"] * sector_sent_mom_5)
    df["alpha_77"] = cap(df["EPS (VND)_pct_1Q"] * (1 + sector_sent_mean))
    df["alpha_78"] = cap(df["ROE (%)_pct_2Q"] * sector_sent_z)
    df["alpha_79"] = cap(df["Net Profit Margin (%)_pct_4Q"] * sector_sent_breadth)
    df["alpha_80"] = cap(-df["Debt/Equity_pct_4Q"] * sector_sent_disp)

    df["alpha_81"] = cap(df["gold_buy_price_pct_7D"] * sector_sent_breadth)
    df["alpha_82"] = cap((df["gold_sell_price_pct_7D"] - df["gold_buy_price_pct_7D"]) * sector_sent_mean)
    df["alpha_83"] = cap(df["vn30_high_pct_7D"] * sector_sent_z)
    df["alpha_84"] = cap((df["vn30_close_pct_7D"] - df["vn30_open_pct_7D"]) * sector_sent_mean)
    df["alpha_85"] = cap(df["vn30_ticker_rsi_7D"] * sector_sent_std)
    df["alpha_86"] = cap(df["gold_buy_price_pct_60D"] * sector_sent_roll_z)
    df["alpha_87"] = cap(df["gold_sell_price_pct_90D"] * sector_sent_disp)
    df["alpha_88"] = cap(df["vn30_volume_pct_7D"] * sector_sent_breadth)
    df["alpha_89"] = cap(
        ((df["vn30_close"] / df["vn30_close_ewm_50"].replace(0, np.nan)) - 1) *
        sector_sent_mean
    )
    df["alpha_90"] = cap(df["vn30_ticker_rsi_14D"] * sector_sent_mom_5)

    df["alpha_91"] = cap(price_z30 * volume_z5 * sector_sent_mean)
    df["alpha_92"] = cap(price_z5 * df["close_std_ratio_5_30"] * sector_sent_breadth)
    df["alpha_93"] = cap(volume_z30 * df["volume_mean_ratio_5_30"] * sector_sent_std)
    df["alpha_94"] = cap(
        ((df["close"] - df["close_ewm_20"]) /
        df["close_ewm_20"].replace(0, np.nan)) * sector_sent_z
    )
    df["alpha_95"] = cap(
        df["ticker_ovn_price_pct_change"].fillna(0) *
        (1 + sector_sent_mean)
    )
    df["alpha_96"] = cap((df["ticker_rsi_30D"] - 50) * sector_sent_z)
    df["alpha_97"] = cap(df["avg_price_mean_ratio_5_30"] * sector_sent_mean)
    df["alpha_98"] = cap(df["avg_price_std_ratio_5_30"] * sector_sent_disp)
    df["alpha_99"] = cap(df["2_calendar_rolling_avg_price"] * sector_sent_breadth)
    df["alpha_100"] = cap(
        ((df["close"] - df["low_ewm_20"]) /
        df["close"].replace(0, np.nan)) *
        (1 + sector_sent_mean) *
        (1 - missing_ratio)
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
