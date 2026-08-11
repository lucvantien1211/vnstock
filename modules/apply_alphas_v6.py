#claude-opus-5

import numpy as np
import pandas as pd


def apply_alphas_ABB(df):
    df = df.copy()
    print("Applying alphas for ABB...")


    EPS = 1e-8
    df = df.sort_index()

    # ---------- helpers ----------
    def ts_z(s, w):
        """Causal rolling z-score, NaN/inf-safe, clipped."""
        s = pd.Series(s, index=df.index).astype(float)
        m  = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std()
        z  = (s - m) / (sd + EPS)
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-3, 3)

    def ts_rank(s, w):
        """Causal rolling percentile rank in [0,1]; 0.5 = neutral when undefined."""
        s = pd.Series(s, index=df.index).astype(float)
        r = s.rolling(w, min_periods=max(2, w // 2)).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return r.replace([np.inf, -np.inf], np.nan).fillna(0.5)

    def clean(s):
        return pd.Series(s, index=df.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def finalize(s, w=20):
        """Clip, then standardise the alpha itself so all 5 signals are comparable."""
        s = clean(s).clip(-5, 5)
        return clean((s - s.rolling(w, min_periods=3).mean()) /
                     (s.rolling(w, min_periods=3).std() + EPS)).clip(-3, 3)

    # ---------- sentiment blocks (never used as a denominator) ----------
    t_pos = df['title_sent_pos_disc'].fillna(0.0)
    t_neg = df['title_sent_neg_disc'].fillna(0.0)
    c_pos = df['content_sent_pos_disc'].fillna(0.0)
    c_neg = df['content_sent_neg_disc'].fillna(0.0)

    title_net   = (t_pos + t_neg).clip(-1, 1)                  # {-1,0,1}
    content_net = (c_pos + c_neg).clip(-1, 1)                  # {-1,0,1}
    net_sent    = ((title_net + content_net) / 2.0).clip(-1, 1)  # [-1,1]
    sent_decay  = net_sent.ewm(halflife=3, adjust=False).mean()  # news memory
    sent_gate   = net_sent.abs()                                 # 1 = news day, 0 = quiet
    sent_sum_5  = net_sent.rolling(5, min_periods=1).sum().clip(-2, 2)

    # ---------- normalised raw building blocks ----------
    rng          = (df['high'] - df['low']).abs()
    close_loc    = clean((df['close'] - df['low']) / (rng + EPS)) - 0.5      # intraday close position
    vol_surprise = clean((df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + EPS)).clip(-3, 3)
    vol_ratio    = clean(df['volume'] / (df['volume_mean_30'] + EPS)) - 1.0
    vol_trend    = clean(df['volume_ewm_10'] / (df['volume_ewm_20'] + EPS)) - 1.0
    rel_vol_5    = clean(df['avg_price_std_5'] / (df['close'] + EPS))
    rel_vol_30   = clean(df['avg_price_std_30'] / (df['close'] + EPS))
    vol_of_vol   = clean(df['avg_price_std_5'] / (df['avg_price_std_30'] + EPS)) - 1.0
    mom1_z       = ts_z(df['close_pct_1D'], 20)
    mom2_z       = ts_z(df['close_pct_2D'], 20)
    avgmom_z     = ts_z(df['avg_price_pct_1D'], 20)
    risk_adj_mom = clean(df['close_pct_2D'] / (rel_vol_5 + 0.005))           # vol-scaled momentum
    signed_flow  = clean(np.sign(df['close_pct_1D']) * (df['volume'] / (df['volume_mean_30'] + EPS)))
    flow_5       = signed_flow.rolling(5, min_periods=2).sum()

    # ================= ALPHAS =================

    # 1) Sentiment direction confirmed by abnormal volume + same-day drift
    df['alpha_1'] = finalize(net_sent * (0.7 * vol_surprise + 0.3 * mom1_z))

    # 2) Volatility-scaled 2-day momentum with an additive, decayed sentiment tilt
    df['alpha_2'] = finalize(ts_z(risk_adj_mom, 20) + 1.5 * sent_decay
                             - 0.5 * ts_z(rel_vol_30, 20) * sent_gate)

    # 3) Intraday buying pressure * headline polarity, scaled by volume acceleration
    df['alpha_3'] = finalize(close_loc * (1.0 + title_net) * (1.0 + ts_z(vol_trend, 20))
                             + 0.5 * content_net * ts_z(vol_ratio, 20))

    # 4) Regime switch: trend-with-news on news days, mean-revert on quiet days
    df['alpha_4'] = finalize(sent_gate * net_sent * (1.0 + ts_z(vol_of_vol, 20))
                             - (1.0 - sent_gate) * (2.0 * (ts_rank(df['close'], 20) - 0.5)
                                                    + 0.5 * mom2_z))

    # 5) Sentiment-persistence weighted money flow vs. stretched short-term volatility
    df['alpha_5'] = finalize(ts_z(flow_5, 20) * (1.0 + 0.5 * sent_sum_5)
                             + 0.3 * avgmom_z * net_sent
                             - 0.3 * ts_z(rel_vol_5, 20) * (net_sent < 0).astype(float))

    # ---------- final safety net ----------
    for c in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for ABB completed.")
    return df


def apply_alphas_ACB(df):
    df = df.copy()
    print("Applying alphas for ACB...")


    eps = 1e-12
    df = df.sort_index().copy()

    # ---------- 0) housekeeping -------------------------------------------------
    for c in ['open', 'high', 'low', 'close', 'volume']:
        df[c] = df[c].ffill()

    def ts_z(x, n):
        """Causal rolling z-score; zero-variance windows -> NaN -> later filled with 0."""
        m = x.rolling(n, min_periods=max(2, n // 2)).mean()
        s = x.rolling(n, min_periods=max(2, n // 2)).std().replace(0.0, np.nan)
        return (x - m) / (s + eps)

    def ts_rank(x, n):
        """Causal rolling percentile rank in [0,1]."""
        return x.rolling(n, min_periods=max(2, n // 2)).apply(
            lambda w: pd.Series(w).rank(pct=True).iloc[-1], raw=False)

    def clean(x, lo=0.01, hi=0.99):
        x = x.replace([np.inf, -np.inf], np.nan)
        return x.clip(x.quantile(lo), x.quantile(hi)).fillna(0.0)

    # ---------- 1) sentiment blocks --------------------------------------------
    df['net_title']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']    # {-1,0,1}
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']  # {-1,0,1}
    df['net_sent']    = df['net_title'] + df['net_content']                        # {-2..2}
    df['sent_abs']    = df['net_sent'].abs()
    df['news_flag']   = (df['sent_abs'] > 0).astype(float)                          # 1 if news day
    df['no_news']     = 1.0 - df['news_flag']
    df['sent_ewm']    = df['net_sent'].ewm(halflife=3, min_periods=1).mean()        # decaying news memory

    # ---------- 2) auxiliary technical blocks ----------------------------------
    df['vol_ratio']    = df['volume'] / (df['volume_mean_30'] + eps)                # volume surprise
    df['vol_thrust']   = df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0    # short vs long liquidity
    df['vol_surp_z']   = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps)
    df['vol_regime']   = df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)     # vol expansion/contraction
    df['clv']          = (2 * df['close'] - df['high'] - df['low']) / \
                         ((df['high'] - df['low']).replace(0, np.nan) + eps)        # close location in range
    df['dist_ma5']     = (df['close'] - df['close'].rolling(5, min_periods=2).mean()) / \
                         (df['close_std_5'] + eps)                                  # stretch vs 5d mean

    # ---------- ALPHA 1: sentiment-directed, volume-confirmed momentum ----------
    df['alpha_1'] = clean(ts_z(df['close_pct_1D'], 10) *
                          np.tanh(df['vol_surp_z']) *
                          df['net_sent'])

    # ---------- ALPHA 2: news-overreaction fade (additive sentiment shift) ------
    df['alpha_2'] = clean(-1.0 * df['dist_ma5'] * (1.0 + df['net_content']) *
                          ts_rank(df['vol_ratio'], 10).fillna(0.5))

    # ---------- ALPHA 3: persistent-news drift scaled by volatility regime ------
    df['alpha_3'] = clean(df['sent_ewm'] * (df['vol_regime'] - 1.0) *
                          (1.0 + ts_z(df['volume'], 10).clip(-3, 3)))

    # ---------- ALPHA 4: sentiment-gated intraday pressure ----------------------
    df['alpha_4'] = clean(df['net_sent'] * df['clv'].fillna(0.0) *
                          np.sqrt(df['vol_ratio'].clip(lower=0)) -
                          0.5 * df['sent_abs'] * ts_z(df['close_pct_2D'], 5))

    # ---------- ALPHA 5: conditional switch (news day vs quiet day) -------------
    df['alpha_5'] = clean(
        df['news_flag'] * np.sign(df['net_sent']) * (ts_rank(df['vol_thrust'], 10).fillna(0.5) - 0.5) * 2.0
        + df['no_news'] * (-1.0) * ts_z(df['close_pct_2D'], 10) *
          (1.0 - ts_rank(df['avg_price_std_5'], 10).fillna(0.5))
    )

    # ---------- final safety net ------------------------------------------------
    for a in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        df[a] = df[a].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for ACB completed.")
    return df


def apply_alphas_BAB(df):
    df = df.copy()
    print("Applying alphas for BAB...")


    # ----------------------------------------------------------------------
    # 0. Housekeeping / NaN handling
    # ----------------------------------------------------------------------
    df = df.sort_index().copy()
    eps = 1e-9

    price_cols = ['open', 'high', 'low', 'close', 'volume']
    df[price_cols] = df[price_cols].ffill().bfill()

    tech_cols = ['avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D', 'volume_ewm_10',
                 'close_std_5', 'close_pct_2D', 'volume_std_30', 'avg_price_std_30',
                 'volume_ewm_20', 'avg_price_std_5']
    df[tech_cols] = df[tech_cols].ffill().fillna(0.0)

    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)


    # ----------------------------------------------------------------------
    # 1. Helper normalizers
    # ----------------------------------------------------------------------
    def ts_z(s, w, clip=3.0):
        """Rolling time-series Z-score, NaN-safe and clipped."""
        s = pd.Series(s, index=df.index).astype(float)
        mp = max(2, w // 2)
        m = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        z = (s - m) / (sd + eps)
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-clip, clip)


    def ts_rank(s, w):
        """Rolling percentile rank in [0,1]; neutral 0.5 during warm-up."""
        s = pd.Series(s, index=df.index).astype(float)
        mp = max(2, w // 2)
        r = s.rolling(w, min_periods=mp).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return r.replace([np.inf, -np.inf], np.nan).fillna(0.5)


    def clean(s, clip=5.0):
        """Final sanitisation of an alpha series."""
        return (pd.Series(s, index=df.index)
                .replace([np.inf, -np.inf], np.nan)
                .fillna(0.0)
                .clip(-clip, clip))


    # ----------------------------------------------------------------------
    # 2. Sentiment composites (never used as a denominator)
    # ----------------------------------------------------------------------
    net_title   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # {-1,0,1}
    net_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # {-1,0,1}
    net_sent    = (net_title + net_content).clip(-1, 1)                        # {-1,0,1}
    sent_active = net_sent.abs()                                               # {0,1} filter
    sent_decay  = net_sent.ewm(halflife=3, min_periods=1).mean().fillna(0.0)   # decayed news


    # ----------------------------------------------------------------------
    # 3. Continuous building blocks (all normalized)
    # ----------------------------------------------------------------------
    vol_surprise = clean((df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps), 4.0)
    z_vol_surp   = ts_z(vol_surprise, 10)

    z_ret_1d     = ts_z(df['close_pct_1D'], 10)
    z_ret_2d     = ts_z(df['close_pct_2D'], 10)
    z_avg_ret    = ts_z(df['avg_price_pct_1D'], 10)

    vol_trend    = clean(df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0, 2.0)
    liq_persist  = ts_z(df['volume_ewm_10'] / (df['volume_mean_30'] + eps), 10)

    vol_ratio    = clean(df['close_std_5'] / (df['avg_price_std_30'] + eps), 5.0)
    z_vol_ratio  = ts_z(vol_ratio, 10)
    vol_compress = 1.0 - ts_rank(df['avg_price_std_5'], 20)
    vol_rank_5   = ts_rank(df['close_std_5'], 10)

    hl_range     = (df['high'] - df['low'])
    clv          = clean((2.0 * df['close'] - df['high'] - df['low']) / (hl_range + eps), 1.0)
    z_clv        = ts_z(clv, 10)
    range_int    = ts_z(hl_range / (df['close'] + eps), 10)


    # ----------------------------------------------------------------------
    # 4. THE FIVE ALPHAS
    # ----------------------------------------------------------------------
    # Alpha 1: sentiment-gated volume-surprise impulse
    df['alpha_1'] = clean(net_sent * (z_vol_surp + 0.5 * z_ret_1d))

    # Alpha 2: news-shock overreaction fade (volatility-aware mean reversion)
    df['alpha_2'] = clean(-1.0 * sent_active * z_ret_2d * (1.0 + z_vol_ratio.abs()))

    # Alpha 3: title-sentiment-amplified, volume-confirmed momentum
    df['alpha_3'] = clean((1.0 + net_title) * z_avg_ret * (1.0 + 5.0 * vol_trend))

    # Alpha 4: close-location pressure, damped by vol, shifted by content sentiment
    df['alpha_4'] = clean(z_clv * (1.0 - vol_rank_5) + net_content * range_int)

    # Alpha 5: decayed news drift, scaled by liquidity persistence & vol compression
    df['alpha_5'] = clean(sent_decay * (1.0 + liq_persist) * vol_compress)


    # ----------------------------------------------------------------------
    # 5. Optional: put alphas on a comparable scale for blending / backtesting
    # ----------------------------------------------------------------------
    for c in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        df[c + '_z'] = ts_z(df[c], 20)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for BAB completed.")
    return df


def apply_alphas_BID(df):
    df = df.copy()
    print("Applying alphas for BID...")


    eps = 1e-9
    df = df.sort_index().copy()

    # ---------- 0. cleaning ----------
    price_cols = ['open','high','low','close','volume']
    df[price_cols] = df[price_cols].ffill()
    sent_cols = ['title_sent_pos_disc','title_sent_neg_disc',
                 'content_sent_pos_disc','content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)

    # ---------- 1. helpers ----------
    def ts_z(s, w):
        mp = max(2, w // 2)
        m = s.rolling(w, min_periods=mp).mean()
        v = s.rolling(w, min_periods=mp).std()
        return (s - m) / (v + eps)

    def ts_rank(s, w):
        mp = max(2, w // 2)
        return s.rolling(w, min_periods=mp).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)

    def clean(s, clip=3.0):
        return (s.replace([np.inf, -np.inf], np.nan)
                 .fillna(0.0)
                 .clip(-clip, clip))

    # ---------- 2. sentiment aggregates ----------
    df['title_net']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # {-1,0,1}
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # {-1,0,1}
    df['sent_net']    = (df['title_net'] + df['content_net']).clip(-1, 1)            # {-1,0,1}
    df['sent_agree']  = df['title_net'] * df['content_net']                          # {-1,0,1}
    df['sent_decay']  = df['sent_net'].ewm(halflife=3, adjust=False).mean()          # fading news

    # ---------- 3. building blocks ----------
    df['vol_ratio']   = df['volume'] / (df['volume_mean_30'] + eps)                  # turnover surprise
    df['vol_surp']    = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps)
    df['vol_trend']   = df['volume_ewm_10'] / (df['volume_ewm_20'] + eps)            # short/long volume trend
    df['clv']         = ((df['close'] - df['low']) - (df['high'] - df['close'])) \
                        / (df['high'] - df['low'] + eps)                             # close-location value
    df['vol_regime']  = df['close_std_5'] / (df['avg_price_std_30'] + eps)           # short vs long volatility
    df['mom_z_2d']    = ts_z(df['close_pct_2D'], 10)
    df['mom_z_1d']    = ts_z(df['avg_price_pct_1D'], 10)
    df['calm']        = 1.0 - ts_rank(df['vol_regime'], 20)                          # 1 = calm, 0 = turbulent

    # ---------- 4. ALPHAS ----------
    # Alpha 1 : sentiment-gated, volume-confirmed short-term reversal
    df['alpha_1'] = clean(-1.0 * ts_z(df['close_pct_2D'], 10)
                          * df['vol_ratio'].clip(0, 3)
                          * df['sent_net'])

    # Alpha 2 : momentum tilted by decayed news polarity and volume trend
    df['alpha_2'] = clean(ts_z(df['avg_price_pct_1D'], 10)
                          * (1.0 + 0.75 * df['sent_decay'])
                          * ts_z(df['vol_trend'], 20))

    # Alpha 3 : intraday buying pressure validated by news (title weighted double)
    df['alpha_3'] = clean(df['clv']
                          * (2.0 * df['title_net'] + df['content_net']) / 3.0
                          * (1.0 + clean(df['vol_surp'], 3).abs()))

    # Alpha 4 : news signal amplified in calm regimes, damped in volatile ones
    df['alpha_4'] = clean(df['sent_decay']
                          * df['calm'].fillna(0.5)
                          * (1.0 + ts_z(df['close'], 20).clip(-2, 2) * -0.5))

    # Alpha 5 : title/content agreement (confirmation vs conflict) on abnormal volume
    df['alpha_5'] = clean(0.5 * (df['title_net'] + df['content_net'])
                          * (1.0 + df['sent_agree'])
                          * clean(ts_z(np.log(df['volume'] + 1.0), 20), 3)
                          - 0.5 * (df['sent_agree'] < 0).astype(float)
                            * ts_z(df['close_pct_1D'], 10))

    # ---------- 5. final standardisation ----------
    for c in ['alpha_1','alpha_2','alpha_3','alpha_4','alpha_5']:
        df[c] = clean(ts_z(df[c], 20), 3.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for BID completed.")
    return df


def apply_alphas_BVB(df):
    df = df.copy()
    print("Applying alphas for BVB...")


    eps = 1e-9
    df = df.sort_index().copy()

    # ---------- helpers ----------
    def ts_z(s, w):
        m  = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std()
        out = (s - m) / (sd + eps)
        return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def ts_rank(s, w):                      # centred percentile rank in [-0.5, 0.5]
        r = s.rolling(w, min_periods=max(2, w // 2)).rank(pct=True)
        return (r - 0.5).fillna(0.0)

    def winsor_z(s, lim=3.0):               # cross-sample standardise + clip
        z = (s - s.mean()) / (s.std() + eps)
        return z.clip(-lim, lim).fillna(0.0)

    # ---------- sentiment blocks (never used as denominators) ----------
    for c in ['title_sent_pos_disc', 'title_sent_neg_disc',
              'content_sent_pos_disc', 'content_sent_neg_disc']:
        df[c] = df[c].fillna(0.0)

    net_title   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # {-1,0,1}
    net_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # {-1,0,1}
    net_all     = (net_title + net_content).clip(-1, 1)                        # consensus
    sent_decay  = net_all.ewm(span=5, adjust=False).mean()                     # news memory
    sent_3d     = net_all.rolling(3, min_periods=1).sum()                      # news flow
    sent_div    = net_title - net_content                                      # disagreement

    # ---------- normalised market features ----------
    ret1_z      = ts_z(df['close_pct_1D'], 10)
    ret2_z      = ts_z(df['close_pct_2D'], 10)
    avgret_z    = ts_z(df['avg_price_pct_1D'], 10)

    vol_surprise = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps)
    vol_surprise = vol_surprise.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vol_rank     = ts_rank(df['volume'] / (df['volume_mean_30'] + eps), 20)
    vol_trend    = ts_z(df['volume_ewm_10'] / (df['volume_ewm_20'] + eps), 10)

    vol_regime   = (df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)).fillna(1.0)
    risk_scale   = 1.0 / (ts_z(df['close_std_5'], 20).abs() + 1.0)             # calm-market boost

    intraday_pos = ((df['close'] - df['low']) / (df['high'] - df['low'] + eps)) - 0.5
    intraday_pos = intraday_pos.fillna(0.0)
    gap          = ((df['open'] - df['close'].shift(1)) / (df['close'].shift(1) + eps)).fillna(0.0)
    mom5_z       = ts_z(df['close'] / (df['close'].shift(5) + eps) - 1.0, 10)

    # ================= ALPHAS =================
    # 1) Sentiment-confirmed, volume-validated momentum
    df['alpha_1'] = winsor_z(net_all * ret1_z * (0.5 + vol_rank))

    # 2) Post-news overreaction reversal, scaled by volatility regime
    df['alpha_2'] = winsor_z(-sent_decay * ret2_z * vol_regime)

    # 3) Headline-vs-body divergence traded through intraday closing strength
    df['alpha_3'] = winsor_z(sent_div * intraday_pos * np.tanh(vol_surprise))

    # 4) News-flow persistence combined with accelerating volume (participation trend)
    df['alpha_4'] = winsor_z(sent_3d * vol_trend * risk_scale)

    # 5) Additive-shift composite: 5-day trend + gap, tilted by consensus news polarity
    df['alpha_5'] = winsor_z((0.6 * mom5_z + 0.4 * ts_z(gap, 10) + 0.8 * net_all)
                             * (0.5 + ts_rank(df['volume_ewm_10'], 20)))

    df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']] = \
        df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']].fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for BVB completed.")
    return df


def apply_alphas_CTG(df):
    df = df.copy()
    print("Applying alphas for CTG...")


    # ----------------------------------------------------------------------
    # 0. Preprocessing
    # ----------------------------------------------------------------------
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    EPS = 1e-8

    price_cols = ['open', 'high', 'low', 'close', 'volume',
                  'avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D', 'volume_ewm_10',
                  'close_std_5', 'close_pct_2D', 'volume_std_30', 'avg_price_std_30',
                  'volume_ewm_20', 'avg_price_std_5']
    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']

    df[price_cols] = df[price_cols].ffill().bfill()
    df[sent_cols] = df[sent_cols].fillna(0.0)

    # ----------------------------------------------------------------------
    # 1. Helper transforms
    # ----------------------------------------------------------------------
    def ts_z(s, w, clip=3.0):
        """Rolling time-series z-score, outlier-clipped."""
        mp = max(2, w // 2)
        m = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        return ((s - m) / (sd + EPS)).clip(-clip, clip)

    def ts_rank(s, w):
        """Rolling percentile rank of the last value, centered to [-0.5, 0.5]."""
        mp = max(3, w // 2)
        r = s.rolling(w, min_periods=mp).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return r - 0.5

    def decay_linear(s, w):
        """Linearly-weighted (most recent = heaviest) rolling sum, normalized."""
        wts = np.arange(1, w + 1, dtype=float)
        wts /= wts.sum()
        return s.rolling(w, min_periods=1).apply(
            lambda x: np.dot(x, wts[-len(x):]) / wts[-len(x):].sum(), raw=True)

    def clean(s, clip=5.0):
        return s.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-clip, clip)

    # ----------------------------------------------------------------------
    # 2. Sentiment aggregates (never used in a denominator)
    # ----------------------------------------------------------------------
    df['title_net']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']    # {-1,0,1}
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']  # {-1,0,1}
    df['news_net']    = df['title_net'] + df['content_net']                        # {-2..2}
    df['news_active'] = (df['news_net'].abs() > 0).astype(float)                   # 0/1 gate
    df['news_decay_5'] = decay_linear(df['news_net'], 5)                           # persistence
    df['news_disagree'] = df['title_net'] - df['content_net']                      # headline vs. body

    # ----------------------------------------------------------------------
    # 3. Building blocks
    # ----------------------------------------------------------------------
    vol_surge   = df['volume_ewm_10'] / (df['volume_mean_30'] + EPS) - 1.0            # short vs long volume
    vol_accel   = df['volume_ewm_10'] / (df['volume_ewm_20'] + EPS) - 1.0             # volume acceleration
    vol_z       = ts_z(df['volume'] / (df['volume_mean_30'] + EPS), 20)
    vol_disp    = df['volume_std_30'] / (df['volume_mean_30'] + EPS)                  # volume dispersion
    vol_ratio   = df['close_std_5'] / (df['avg_price_std_30'] + EPS)                  # short/long volatility regime
    intraday    = (2.0 * df['close'] - df['high'] - df['low']) / (df['high'] - df['low'] + EPS)
    mom_1d_z    = ts_z(df['close_pct_1D'], 10)
    mom_2d_z    = ts_z(df['close_pct_2D'], 10)
    avgpx_z     = ts_z(df['avg_price_pct_1D'], 10)
    trend       = ts_z(df['close'] / (df['close'].rolling(20, min_periods=5).mean() + EPS) - 1.0, 20)
    calm_gate   = (ts_rank(df['avg_price_std_5'], 20) < 0).astype(float)              # 0/1 low-vol regime

    # ----------------------------------------------------------------------
    # 4. Alphas
    # ----------------------------------------------------------------------
    # Alpha 1 — Sentiment-confirmed, volume-validated momentum
    df['alpha_1'] = clean(mom_2d_z * np.tanh(3.0 * vol_surge) * df['news_net'])

    # Alpha 2 — Volatility-scaled mean reversion with an additive sentiment tilt
    df['alpha_2'] = clean(-mom_1d_z * (0.5 + ts_rank(vol_ratio, 20))
                          + 0.5 * df['news_decay_5'] * (0.5 + ts_rank(vol_disp, 20)))

    # Alpha 3 — Decayed news polarity times intraday closing strength and volume pressure
    df['alpha_3'] = clean(df['news_decay_5'] * intraday * (1.0 + vol_z.clip(-2, 2)))

    # Alpha 4 — Headline-vs-body divergence fade, scaled by volume acceleration
    df['alpha_4'] = clean(-df['news_disagree'] * np.tanh(5.0 * vol_accel)
                          * (1.0 + avgpx_z.abs()))

    # Alpha 5 — Quiet-regime news carry aligned with the prevailing 20-day trend
    df['alpha_5'] = clean(calm_gate * df['news_decay_5'] * np.tanh(trend)
                          + 0.25 * df['news_active'] * df['news_net'] * (-mom_1d_z))

    # ----------------------------------------------------------------------
    # 5. Optional final standardization (comparable scale across alphas)
    # ----------------------------------------------------------------------
    for c in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        df[c + '_z'] = clean(ts_z(df[c], 20))

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for CTG completed.")
    return df


def apply_alphas_EIB(df):
    df = df.copy()
    print("Applying alphas for EIB...")


    # ----------------------------------------------------------------------
    # 0. Housekeeping
    # ----------------------------------------------------------------------
    df = df.sort_index()
    df = df.replace([np.inf, -np.inf], np.nan)

    SENT_COLS = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[SENT_COLS] = df[SENT_COLS].fillna(0.0)

    # price/volume columns: forward-fill (holiday/halt) then back-fill head
    PX_COLS = ['open', 'high', 'low', 'close', 'volume',
               'avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D',
               'volume_ewm_10', 'close_std_5', 'close_pct_2D', 'volume_std_30',
               'avg_price_std_30', 'volume_ewm_20', 'avg_price_std_5']
    df[PX_COLS] = df[PX_COLS].ffill().bfill()

    # ----------------------------------------------------------------------
    # 1. Helpers
    # ----------------------------------------------------------------------
    def ts_z(s, w):
        """Rolling time-series Z-score (safe std)."""
        mu = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std().replace(0.0, np.nan)
        return ((s - mu) / sd).replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def ts_rank(s, w):
        """Rolling percentile rank rescaled to [-1, 1]."""
        r = s.rolling(w, min_periods=max(2, w // 2)).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return (2.0 * r - 1.0).fillna(0.0)

    def clean(s, lo=0.01, hi=0.99):
        """Winsorize + final standardization."""
        s = s.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        s = s.clip(s.quantile(lo), s.quantile(hi))
        sd = s.std()
        return (s - s.mean()) / sd if sd and sd > 0 else s * 0.0

    # ----------------------------------------------------------------------
    # 2. Derived / intermediate features
    # ----------------------------------------------------------------------
    # Net news polarity in {-1, 0, 1}
    df['net_title']   = np.sign(df['title_sent_pos_disc']   + df['title_sent_neg_disc'])
    df['net_content'] = np.sign(df['content_sent_pos_disc'] + df['content_sent_neg_disc'])
    # Blended polarity (title weighted higher: headlines move prices faster)
    df['net_sent']    = np.clip(0.6 * df['net_title'] + 0.4 * df['net_content'], -1, 1)
    # 0/1 gate: was there ANY strong news today?
    df['news_gate']   = (df[['net_title', 'net_content']].abs().sum(axis=1) > 0).astype(float)
    # 5-day news-flow persistence (mean polarity, still in [-1, 1])
    df['sent_flow_5'] = df['net_sent'].rolling(5, min_periods=1).mean().fillna(0.0)
    # Agreement between title and content (+1 agree, -1 conflict, 0 partial silence)
    df['sent_agree']  = df['net_title'] * df['net_content']

    # Volume / volatility / location features
    df['vol_shock']   = (df['volume'] / df['volume_mean_30'].replace(0, np.nan))          # relative turnover
    df['vol_trend']   = (df['volume_ewm_10'] / df['volume_ewm_20'].replace(0, np.nan))    # short vs long volume EWMA
    df['vol_disp']    = (df['volume_std_30'] / df['volume_mean_30'].replace(0, np.nan))   # volume dispersion
    df['vol_ratio']   = (df['close_std_5'] / df['avg_price_std_30'].replace(0, np.nan))   # short vs long price vol
    df['clv']         = ((df['close'] - df['low']) - (df['high'] - df['close'])) / \
                        (df['high'] - df['low']).replace(0, np.nan)                       # close location value [-1,1]
    df['gap']         = (df['open'] - df['close'].shift(1)) / df['close'].shift(1)         # overnight gap
    df[['vol_shock', 'vol_trend', 'vol_disp', 'vol_ratio', 'clv', 'gap']] = \
        df[['vol_shock', 'vol_trend', 'vol_disp', 'vol_ratio', 'clv', 'gap']] \
          .replace([np.inf, -np.inf], np.nan).fillna(0.0)

    z_ret1   = ts_z(df['close_pct_1D'], 10)
    z_ret2   = ts_z(df['close_pct_2D'], 10)
    z_avgret = ts_z(df['avg_price_pct_1D'], 10)
    z_vshock = ts_z(df['vol_shock'], 10)
    z_vtrend = ts_z(df['vol_trend'], 10)
    z_std5   = ts_z(df['close_std_5'], 10)
    r_vol    = ts_rank(df['volume'], 10)          # in [-1, 1]
    r_vdisp  = ts_rank(df['vol_disp'], 10)

    # ----------------------------------------------------------------------
    # 3. The five alphas
    # ----------------------------------------------------------------------
    # Alpha 1 — Sentiment-confirmed, volume-accelerated momentum
    df['alpha_1'] = clean(df['net_sent'] * z_ret2 * (1.0 + z_vtrend.clip(-3, 3)))

    # Alpha 2 — Volume-shock news overreaction reversal (contrarian on content news)
    df['alpha_2'] = clean(-1.0 * df['net_content'] * (1.0 + r_vol) * z_std5)

    # Alpha 3 — Baseline momentum with an additive sentiment tilt (works on no-news days too)
    df['alpha_3'] = clean(z_avgret + 0.5 * df['sent_flow_5'] * (1.0 + z_vshock.clip(-3, 3))
                          - 0.25 * ts_z(df['avg_price_std_5'] / df['avg_price_std_30'].replace(0, np.nan), 10))

    # Alpha 4 — News-day gate on intraday buying pressure and the overnight gap
    df['alpha_4'] = clean(df['news_gate'] * df['net_sent'] *
                          (ts_z(df['clv'], 10) + ts_z(df['gap'], 10)) * (1.0 + r_vdisp))

    # Alpha 5 — Title/content agreement × volatility-regime-scaled momentum
    df['alpha_5'] = clean((df['sent_agree'] + 0.5 * df['net_title']) * z_ret1 *
                          ts_z(df['vol_ratio'], 10).clip(-3, 3))

    # ----------------------------------------------------------------------
    # 4. Output (shift by 1 day when back-testing to avoid look-ahead)
    # ----------------------------------------------------------------------
    ALPHAS = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    df[ALPHAS] = df[ALPHAS].fillna(0.0)
    alpha_signals = df[ALPHAS].shift(1).fillna(0.0)   # tradable version

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for EIB completed.")
    return df


def apply_alphas_HDB(df):
    df = df.copy()
    print("Applying alphas for HDB...")


    # ------------------------------------------------------------------
    # 0. Setup
    # ------------------------------------------------------------------
    eps = 1e-8
    df = df.sort_index()

    def ts_z(s, w, minp=None, clip=3.0):
        """Rolling time-series z-score, clipped."""
        minp = minp if minp is not None else max(2, w // 2)
        m  = s.rolling(w, min_periods=minp).mean()
        sd = s.rolling(w, min_periods=minp).std().replace(0, np.nan)
        return ((s - m) / sd).clip(-clip, clip)

    def ts_rank(s, w, minp=None):
        """Rolling percentile rank, centered on 0 (range -0.5 .. +0.5)."""
        minp = minp if minp is not None else max(2, w // 2)
        return s.rolling(w, min_periods=minp).rank(pct=True) - 0.5

    # ------------------------------------------------------------------
    # 1. Sentiment blocks (discrete, safe: only multipliers / additive shifts)
    # ------------------------------------------------------------------
    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)

    df['net_title']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # {-1,0,1}
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # {-1,0,1}
    df['net_sent']    = 0.5 * (df['net_title'] + df['net_content'])                  # {-1,-.5,0,.5,1}
    df['sent_agree']  = df['net_title'] * df['net_content']                          # {-1,0,1}
    df['news_on']     = (df[sent_cols].abs().sum(axis=1) > 0).astype(float)          # {0,1}
    df['sent_flow']   = df['net_sent'].ewm(span=5, adjust=False).mean()              # decaying news pressure
    df['sent_flow_5'] = df['net_sent'].rolling(5, min_periods=1).sum()               # 5D cumulative polarity

    # ------------------------------------------------------------------
    # 2. Price / volume / volatility building blocks
    # ------------------------------------------------------------------
    df['avg_price']    = (df['high'] + df['low'] + df['close']) / 3.0

    # volume surprise vs its own 30D distribution (standardized, scale-free)
    df['vol_surprise'] = ((df['volume'] - df['volume_mean_30']) /
                          (df['volume_std_30'] + eps)).clip(-3, 3)
    df['log_vol_z']    = ts_z(np.log(df['volume'] + 1.0), 20)
    df['vol_accel']    = df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0     # short vs long flow

    # volatility regime: 5D realised vol vs 30D realised vol
    df['vol_regime']   = df['close_std_5'] / (df['avg_price_std_30'] + eps)
    df['vol_regime_z'] = ts_z(df['vol_regime'], 20)

    # intraday close location within the bar (0 = at low, 1 = at high), 0.5 if no range
    rng = (df['high'] - df['low'])
    df['clv'] = np.where(rng > eps, (df['close'] - df['low']) / (rng + eps), 0.5)
    df['clv_c'] = df['clv'] - 0.5                                                   # centered

    # gap / overnight drift and short-horizon mean-reversion distance
    df['gap']        = (df['open'] - df['close'].shift(1)) / (df['close'].shift(1) + eps)
    df['ma10']       = df['close'].rolling(10, min_periods=5).mean()
    df['dist_ma10']  = (df['close'] - df['ma10']) / (df['avg_price_std_30'] + eps)
    df['dist_ma10']  = df['dist_ma10'].clip(-3, 3)

    # normalized momentum
    df['mom1_z'] = ts_z(df['close_pct_1D'], 20)
    df['mom2_z'] = ts_z(df['close_pct_2D'], 20)
    df['apc_z']  = ts_z(df['avg_price_pct_1D'], 20)

    # ------------------------------------------------------------------
    # 3. THE FIVE ALPHAS
    # ------------------------------------------------------------------

    # Alpha 1: News-confirmed, volume-validated momentum continuation
    df['alpha_1'] = (df['net_sent']
                     * df['mom1_z']
                     * (1.0 + df['vol_surprise'].clip(0, 3))
                     * (1.0 + 0.5 * df['sent_agree']))

    # Alpha 2: Sentiment-shifted volatility-spike mean reversion
    df['alpha_2'] = (-np.sign(df['mom2_z'])
                     * ts_rank(df['vol_regime'], 20).abs() * 2.0
                     * (1.0 + df['vol_regime_z'].clip(0, 3))
                     + 0.25 * df['sent_flow'])

    # Alpha 3: Intraday accumulation/distribution gated by news polarity & order-flow accel
    df['alpha_3'] = (df['clv_c'] * 2.0
                     * (df['net_sent'] + 0.5 * np.sign(df['vol_accel']))
                     * df['news_on']
                     * (1.0 + df['log_vol_z'].clip(-1, 3)))

    # Alpha 4: Sentiment-tilted stretch-from-trend reversal (vol-normalized)
    df['alpha_4'] = ((-df['dist_ma10'] + 0.75 * df['sent_flow_5'])
                     * (1.0 / (1.0 + df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)))
                     * (1.0 + 0.5 * df['net_sent'] * np.sign(-df['dist_ma10'])))

    # Alpha 5: Title-vs-Content divergence / gap-fade with volume conviction
    df['alpha_5'] = ((df['net_title'] - df['net_content'])
                     * ts_z(df['gap'], 20).fillna(0.0) * (-1.0)
                     * (1.0 + df['vol_surprise'].abs())
                     + 0.5 * df['sent_agree'] * df['apc_z'])

    # ------------------------------------------------------------------
    # 4. Post-processing: clean, de-mean, unit-scale each alpha
    # ------------------------------------------------------------------
    alpha_names = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    for a in alpha_names:
        df[a] = (df[a].replace([np.inf, -np.inf], np.nan)
                      .fillna(0.0)
                      .clip(-10, 10))
        s = df[a].rolling(30, min_periods=10).std().replace(0, np.nan)
        m = df[a].rolling(30, min_periods=10).mean()
        df[a + '_n'] = ((df[a] - m) / s).clip(-3, 3).fillna(0.0)   #

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for HDB completed.")
    return df


def apply_alphas_KLB(df):
    df = df.copy()
    print("Applying alphas for KLB...")


    # ------------------------------------------------------------------
    # 0. HYGIENE
    # ------------------------------------------------------------------
    df = df.sort_index().copy()

    price_cols = ['open', 'high', 'low', 'close', 'volume',
                  'avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D',
                  'volume_ewm_10', 'close_std_5', 'close_pct_2D',
                  'volume_std_30', 'avg_price_std_30', 'volume_ewm_20',
                  'avg_price_std_5']
    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']

    df[price_cols] = df[price_cols].ffill()
    df[sent_cols] = df[sent_cols].fillna(0.0)

    # ------------------------------------------------------------------
    # 1. HELPERS
    # ------------------------------------------------------------------
    def ts_z(x, n):
        m = x.rolling(n, min_periods=max(2, n // 2)).mean()
        s = x.rolling(n, min_periods=max(2, n // 2)).std()
        return ((x - m) / s.replace(0, np.nan))

    def ts_rank(x, n):
        r = x.rolling(n, min_periods=max(2, n // 2)).apply(
            lambda w: pd.Series(w).rank(pct=True).iloc[-1], raw=False)
        return r - 0.5                      # centered in [-0.5, +0.5]

    def clean(x, clip=3.0):
        x = x.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return x.clip(-clip, clip)

    # ------------------------------------------------------------------
    # 2. SENTIMENT CONSTRUCTS  (never used as denominators)
    # ------------------------------------------------------------------
    df['title_net']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']     # {-1,0,1}
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']   # {-1,0,1}
    df['sent_total']  = (df['title_net'] + df['content_net']).clip(-1, 1)           # {-1,0,1}
    df['sent_active'] = ((df['title_net'].abs() + df['content_net'].abs()) > 0).astype(float)
    df['sent_agree']  = (df['title_net'] * df['content_net'])                       # +1 confirm, -1 conflict
    df['sent_ewm']    = df['sent_total'].ewm(halflife=3, min_periods=1).mean()      # decaying memory

    # ------------------------------------------------------------------
    # 3. NORMALIZED BUILDING BLOCKS
    # ------------------------------------------------------------------
    df['z_vol_30']      = clean(ts_z(df['volume'], 30))
    df['z_volstd_30']   = clean(ts_z(df['volume_std_30'], 30))
    df['z_closestd_5']  = clean(ts_z(df['close_std_5'], 20))
    df['z_apstd_30']    = clean(ts_z(df['avg_price_std_30'], 20))
    df['rk_vol_20']     = clean(ts_rank(df['volume'], 20))

    # volume surprise vs. its own EWMA baseline (scale-free, no sentiment in denom.)
    df['vol_surprise']  = clean((df['volume'] - df['volume_ewm_20']) /
                                df['volume_std_30'].replace(0, np.nan))

    # volatility-adjusted (risk-normalized) 1D and 2D returns, lagged vol => no look-ahead
    lag_vol = (df['close_std_5'].shift(1) / df['close'].shift(1)).replace(0, np.nan)
    df['ret1_adj'] = clean(df['close_pct_1D'] / lag_vol)
    df['ret2_adj'] = clean(df['close_pct_2D'] / lag_vol)

    # intraday location of the close within the day's range (0 = at low, 1 = at high)
    rng = (df['high'] - df['low']).replace(0, np.nan)
    df['close_loc'] = clean(((df['close'] - df['low']) / rng).fillna(0.5) - 0.5) * 2.0

    # short- vs long-horizon volume regime
    df['vol_regime'] = clean(np.log(df['volume_ewm_10'].replace(0, np.nan) /
                                    df['volume_ewm_20'].replace(0, np.nan)))

    # ------------------------------------------------------------------
    # 4. THE FIVE ALPHAS
    # ------------------------------------------------------------------

    # Alpha 1 : Volatility-scaled sentiment-directed momentum (news-gated reversal/continuation)
    df['alpha_1'] = clean(
        df['z_volstd_30'] * df['ret1_adj'] * (df['content_net'] + df['title_net'])
    )

    # Alpha 2 : Volume-confirmed sentiment shock
    df['alpha_2'] = clean(
        df['sent_total'] * (df['vol_surprise'] + df['rk_vol_20']) * (1.0 + df['z_vol_30'].abs())
    )

    # Alpha 3 : Sentiment-shifted 2-day reversal, filtered to news days only
    df['alpha_3'] = clean(
        df['sent_active'] * (-df['ret2_adj']) * (1.0 + df['sent_ewm']) +
        0.5 * df['sent_ewm'] * (1.0 - df['z_closestd_5'])
    )

    # Alpha 4 : Title-vs-Content agreement, weighted by intraday close strength & volume regime
    df['alpha_4'] = clean(
        (df['sent_agree'] + df['sent_total']) * df['close_loc'] *
        (1.0 + df['vol_regime']) - 0.25 * df['z_apstd_30'] * df['sent_total']
    )

    # Alpha 5 : Decayed-sentiment carry vs. volatility compression (mean-reversion of news drift)
    df['alpha_5'] = clean(
        df['sent_ewm'] * (df['z_apstd_30'] - df['z_closestd_5']) -
        df['avg_price_pct_1D'] / lag_vol.fillna(np.nan) * df['sent_active'] * 0.5
    )

    # ------------------------------------------------------------------
    # 5. FINAL SCRUB
    # ------------------------------------------------------------------
    alpha_cols = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    df[alpha_cols] = (df[alpha_cols]
                      .replace([np.inf, -np.inf], np.nan)
                      .fillna(0.0)
                      .clip(-3, 3))

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for KLB completed.")
    return df


def apply_alphas_LPB(df):
    df = df.copy()
    print("Applying alphas for LPB...")


    eps = 1e-8
    SHIFT_SENT = 0        # set to 1 to lag news by one bar (avoid same-bar look-ahead)

    df = df.sort_index().copy()

    # ---------- helpers -----------------------------------------------------
    def ts_z(s, w):
        mp = max(2, w // 2)
        mu = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        return ((s - mu) / (sd + eps)).replace([np.inf, -np.inf], np.nan)

    def ts_rank(s, w):
        mp = max(2, w // 2)
        return s.rolling(w, min_periods=mp).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)

    def clean(s, clip=3.0):
        return s.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-clip, clip)

    # ---------- sentiment blocks -------------------------------------------
    t_pos = df['title_sent_pos_disc'].shift(SHIFT_SENT).fillna(0.0)
    t_neg = df['title_sent_neg_disc'].shift(SHIFT_SENT).fillna(0.0)
    c_pos = df['content_sent_pos_disc'].shift(SHIFT_SENT).fillna(0.0)
    c_neg = df['content_sent_neg_disc'].shift(SHIFT_SENT).fillna(0.0)

    net_title   = (t_pos + t_neg).clip(-1, 1)                 # {-1,0,1}
    net_content = (c_pos + c_neg).clip(-1, 1)                 # {-1,0,1}
    net_all     = 0.5 * (net_title + net_content)             # {-1,-0.5,0,0.5,1}
    sent_persist = net_all.ewm(span=5, adjust=False).mean()   # decayed news flow
    sent_shock   = (net_all - net_all.shift(1)).fillna(0.0)   # news surprise
    news_flag    = (net_title.abs() + net_content.abs()).clip(0, 1)   # 0/1 filter
    disagree     = (net_title - net_content).clip(-1, 1)      # headline vs body gap

    # ---------- normalized market primitives --------------------------------
    vol_surprise = clean((df['volume'] - df['volume_mean_30']) /
                         (df['volume_std_30'] + eps))                    # z of volume
    vol_accel    = clean(df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0)
    z_ret1       = ts_z(df['close_pct_1D'], 10)
    z_ret2       = ts_z(df['close_pct_2D'], 10)
    z_close      = ts_z(df['close'], 10)
    z_avgret     = ts_z(df['avg_price_pct_1D'], 10)
    vol_regime   = clean(df['close_std_5'] / (df['avg_price_std_30'] + eps) - 1.0)
    rng          = (df['high'] - df['low']).replace(0.0, np.nan)
    clv          = clean((2.0 * (df['close'] - df['low']) / (rng + eps)) - 1.0)  # -1..1
    gap          = clean((df['open'] - df['close'].shift(1)) /
                         (df['close'].shift(1) + eps) / (df['avg_price_std_5'] /
                         (df['close'] + eps) + eps))
    r_volrank    = ts_rank(df['volume'], 20).fillna(0.5) - 0.5            # -0.5..0.5

    # =======================================================================
    # ALPHA 1 — Volume-confirmed, sentiment-directed momentum
    # =======================================================================
    df['alpha_1'] = clean(
        clean(vol_surprise) * clean(z_ret1) * net_content
    )

    # =======================================================================
    # ALPHA 2 — Sentiment-persistence-gated mean reversion
    # =======================================================================
    df['alpha_2'] = clean(
        -clean(z_close) * sent_persist * (1.0 + clean(vol_regime).clip(-0.9, 3.0))
    )

    # =======================================================================
    # ALPHA 3 — Volatility-scaled 2-day momentum with headline gain shift
    # =======================================================================
    df['alpha_3'] = clean(
        (df['close_pct_2D'] / (df['avg_price_std_30'] / (df['close'] + eps) + eps))
        * (1.0 + 0.75 * net_title) * (1.0 + 2.0 * r_volrank)
    ) 

    # =======================================================================
    # ALPHA 4 — News-event intraday close-location + gap continuation filter
    # =======================================================================
    df['alpha_4'] = clean(
        news_flag * (clv + 0.5 * clean(gap)) * (1.0 + net_all)
        - 0.5 * disagree * clean(z_avgret)
    )

    # =======================================================================
    # ALPHA 5 — Sentiment shock x volume acceleration (news-flow impulse)
    # =======================================================================
    df['alpha_5'] = clean(
        sent_shock * (1.0 + clean(vol_accel).clip(-0.9, 3.0)) *
        (1.0 + clean(ts_z(df['volume_ewm_10'], 20))) -
        0.3 * clean(z_ret1) * (1.0 - news_flag)
    )

    # ---------- optional final standardization ------------------------------
    for c in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        df[c] = clean(ts_z(df[c], 20)).fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for LPB completed.")
    return df


def apply_alphas_MBB(df):
    df = df.copy()
    print("Applying alphas for MBB...")


    EPS = 1e-8

    # ---------- helpers ----------
    def ts_z(s, w):
        m  = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std()
        return ((s - m) / (sd + EPS)).replace([np.inf, -np.inf], np.nan)

    def ts_rank(s, w):
        return s.rolling(w, min_periods=max(2, w // 2)).rank(pct=True)

    def clean(s, lo=-3.0, hi=3.0):
        return (pd.Series(s, index=df.index)
                  .replace([np.inf, -np.inf], np.nan)
                  .fillna(0.0)
                  .clip(lo, hi))

    # ---------- sentiment aggregation (directional multipliers / filters) ----------
    df['title_net']    = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # -1 / 0 / +1
    df['content_net']  = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # -1 / 0 / +1
    df['sent_net']     = (df['title_net'] + df['content_net']).clip(-1, 1)            # net polarity
    df['sent_str']     = df['title_net'].abs() + df['content_net'].abs()              # 0 / 1 / 2 = news intensity
    df['sent_agree']   = df['title_net'] * df['content_net']                          # +1 agree, -1 conflict, 0 silent
    df['sent_pers_5']  = df['sent_net'].rolling(5, min_periods=1).mean()              # news-tone persistence

    # ---------- normalized building blocks ----------
    vol_surprise = (df['volume'] / (df['volume_mean_30'] + EPS) - 1.0).clip(-1, 3)     # volume shock
    vol_z        = ts_z(df['volume'], 10)
    rel_vol_5    = df['close_std_5'] / (df['close'] + EPS)                             # unit-free 5d vol
    ret_norm     = df['close_pct_1D'] / (rel_vol_5 + EPS)                              # vol-normalized 1d return
    mom_z        = ts_z(df['close_pct_2D'], 10)                                        # 2d momentum z-score
    intraday_pos = 2.0 * ((df['close'] - df['low']) / (df['high'] - df['low'] + EPS)) - 1.0
    vol_div      = (df['volume_ewm_10'] - df['volume_ewm_20']) / (df['volume_std_30'] + EPS)
    vol_regime   = df['avg_price_std_5'] / (df['avg_price_std_30'] + EPS) - 1.0        # short vs long vol
    mom_rank     = ts_rank(df['close'], 10) - 0.5                                      # centered price rank
    ap_z         = ts_z(df['avg_price_pct_1D'], 5)

    # ---------- ALPHAS ----------
    # 1) Sentiment-directed, volume-confirmed momentum
    df['alpha_1'] = clean(mom_z * (1.0 + vol_surprise) * df['sent_net'])

    # 2) News-day mean reversion with an additive directional tilt
    df['alpha_2'] = clean(-ret_norm * df['sent_str'] + 0.5 * df['sent_net'])

    # 3) Intraday close-location breakout gated by sentiment & abnormal volume
    df['alpha_3'] = clean(intraday_pos * vol_z.clip(-3, 3) * df['sent_net'])

    # 4) Volume-flow divergence weighted by persistent news tone
    df['alpha_4'] = clean(vol_div * df['sent_pers_5'] + 0.3 * (ts_rank(df['volume'], 10) - 0.5) * df['sent_net'])

    # 5) Volatility-regime reversal, amplified/damped by title-content agreement
    df['alpha_5'] = clean(-vol_regime * mom_rank * (1.0 + df['sent_agree']) + 0.25 * ap_z * df['sent_net'])

    # ---------- final hygiene (use lagged values for trading to avoid look-ahead) ----------
    alpha_cols = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    for c in alpha_cols:
        df[c + '_lag1'] = df[c].shift(1).fillna(0.0)   # tradable version (t-1 information only)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for MBB completed.")
    return df


def apply_alphas_MSB(df):
    df = df.copy()
    print("Applying alphas for MSB...")


    eps = 1e-9
    df = df.sort_index().copy()

    # ---------- helpers ----------
    def ts_z(s, w):
        m = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std()
        z = (s - m) / (sd + eps)
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def ts_rank(s, w):
        r = s.rolling(w, min_periods=max(2, w // 2)).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return r.fillna(0.5)

    def clean(s, clip=3.0):
        s = s.replace([np.inf, -np.inf], np.nan).fillna(0.0)
        return s.clip(-clip, clip)

    # ---------- base cleaning ----------
    for c in ['open', 'high', 'low', 'close']:
        df[c] = df[c].ffill()
    df['volume'] = df['volume'].fillna(0)
    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)

    # ---------- sentiment composites (never used as denominators) ----------
    df['title_net']   = df['title_sent_pos_disc'] + df['title_sent_neg_disc']      # {-1,0,1}
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']  # {-1,0,1}
    df['sent_net']    = (df['title_net'] + df['content_net']).clip(-1, 1)          # {-1,0,1}
    df['sent_agree']  = df['title_net'] * df['content_net']                        # {-1,0,1}
    df['sent_ewm']    = df['sent_net'].ewm(halflife=3, adjust=False).mean()        # decayed memory

    # ---------- auxiliary normalized features ----------
    df['vol_surprise'] = (df['volume'] / (df['volume_mean_30'] + eps)) - 1.0            # volume shock
    df['vol_z30']      = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps)
    df['vol_trend']    = (df['volume_ewm_10'] / (df['volume_ewm_20'] + eps)) - 1.0      # short vs long volume trend
    df['vol_ratio']    = (df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)) - 1.0 # vol regime
    df['clv']          = ((df['close'] - df['low']) - (df['high'] - df['close'])) / \
                         ((df['high'] - df['low']) + eps)                               # close location value [-1,1]
    df['ret_z10']      = ts_z(df['close_pct_1D'], 10)
    df['ret2_z10']     = ts_z(df['close_pct_2D'], 10)
    df['mom5']         = (df['close'] / (df['close'].rolling(5, min_periods=3).mean() + eps)) - 1.0
    df['risk5']        = df['close_std_5'] / (df['close'] + eps)                        # relative 5d risk

    # =====================================================================
    # ALPHA 1 — Sentiment-directed, volume-confirmed momentum
    # =====================================================================
    df['alpha_1'] = clean(
        ts_z(df['sent_net'] * df['ret_z10'] * (1.0 + ts_rank(df['vol_surprise'], 20)), 20)
    )

    # =====================================================================
    # ALPHA 2 — News-shock over-reaction fade (mean reversion)
    # =====================================================================
    df['alpha_2'] = clean(
        ts_z(-1.0 * df['sent_net'] * df['ret2_z10'] * (1.0 + df['vol_ratio'].clip(-0.9, 3.0)), 20)
    )

    # =====================================================================
    # ALPHA 3 — Sentiment-tilted trend following on volume-flow expansion
    # =====================================================================
    df['alpha_3'] = clean(
        ts_z((1.0 + 0.5 * df['sent_ewm']) * np.sign(df['vol_trend']) *
             ts_z(df['vol_trend'], 20) * (2.0 * ts_rank(df['close_pct_1D'], 10) - 1.0), 20)
    )

    # =====================================================================
    # ALPHA 4 — Title/Content agreement gate on intraday buying pressure
    # =====================================================================
    df['alpha_4'] = clean(
        ts_z(df['sent_agree'] * df['clv'] * np.tanh(df['vol_z30']), 20)
    )

    # =====================================================================
    # ALPHA 5 — Risk-adjusted 5-day drift, amplified by persistent sentiment
    # =====================================================================
    df['alpha_5'] = clean(
        ts_z(df['sent_ewm'] * (df['mom5'] / (df['risk5'] + 1e-4)) *
             (1.0 - ts_rank(df['avg_price_std_5'], 20)), 20)
    )

    df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']] = \
        df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']].fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for MSB completed.")
    return df


def apply_alphas_NAB(df):
    df = df.copy()
    print("Applying alphas for NAB...")


    eps = 1e-8
    df = df.sort_index()

    # ---------- 1. Missing-data handling ----------
    price_cols = ['open', 'high', 'low', 'close']
    df[price_cols] = df[price_cols].ffill().bfill()
    df['volume'] = df['volume'].fillna(df['volume'].rolling(30, min_periods=1).mean())

    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)

    stat_cols = ['avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D', 'volume_ewm_10',
                 'close_std_5', 'close_pct_2D', 'volume_std_30', 'avg_price_std_30',
                 'volume_ewm_20', 'avg_price_std_5']
    df[stat_cols] = df[stat_cols].ffill().fillna(0.0)

    # ---------- 2. Helpers ----------
    def ts_z(s, w, clip=3.0):
        mp = max(2, w // 2)
        m = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        return ((s - m) / (sd + eps)).clip(-clip, clip)

    def ts_rank(s, w):
        mp = max(2, w // 2)
        return s.rolling(w, min_periods=mp).rank(pct=True) - 0.5

    def finalize(s, w=20):
        return ts_z(s.replace([np.inf, -np.inf], np.nan).fillna(0.0), w).fillna(0.0)

    # ---------- 3. Engineered building blocks ----------
    df['net_title']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # -1/0/1
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # -1/0/1
    df['net_all']     = (df['net_title'] + df['net_content']).clip(-1, 1)            # -1/0/1
    df['sent_decay']  = df['net_all'].ewm(halflife=3, adjust=False).mean()           # news memory
    df['sent_agree']  = df['net_title'] * df['net_content']                          # 1 = agree, -1 = conflict

    df['vol_surprise'] = ((df['volume'] - df['volume_mean_30']) /
                          (df['volume_std_30'] + eps)).clip(-3, 3)
    df['vol_trend']    = df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0
    df['pos_in_range'] = (df['close'] - df['low']) / (df['high'] - df['low'] + eps) - 0.5
    df['vol_regime']   = df['close_std_5'] / (df['avg_price_std_30'] + eps)

    df['ret1_z'] = ts_z(df['close_pct_1D'], 20)
    df['ret2_z'] = ts_z(df['close_pct_2D'], 20)
    df['avg1_z'] = ts_z(df['avg_price_pct_1D'], 20)

    # ---------- 4. Alphas ----------
    # Alpha 1: sentiment-gated, volume-confirmed short-term reversal
    df['alpha_1'] = finalize(
        df['net_all'] * (-df['ret2_z']) * (1.0 + df['vol_surprise'].abs())
    )

    # Alpha 2: persistent-news momentum, confirmed by expanding volume
    df['alpha_2'] = finalize(
        df['sent_decay'] * ts_z(df['vol_trend'], 20) * (1.0 + df['ret1_z'].abs())
    )

    # Alpha 3: intraday closing strength, volatility-damped, sentiment-tilted
    df['alpha_3'] = finalize(
        (df['pos_in_range'] / (1.0 + df['vol_regime'])) * (1.0 + 0.5 * df['net_all'])
        + 0.25 * df['net_content']
    )

    # Alpha 4: headline-driven volume shock vs. stale price (news-vs-price gap)
    df['alpha_4'] = finalize(
        df['net_title'] * df['vol_surprise'] * (1.0 - ts_rank(df['avg1_z'], 10).abs() * 2.0)
    )

    # Alpha 5: rank-composite with sentiment-agreement overlay
    df['alpha_5'] = finalize(
        0.40 * ts_rank(-df['close_pct_2D'], 15)
      + 0.25 * ts_rank(df['vol_surprise'], 15)
      - 0.20 * ts_rank(df['avg_price_std_5'] / (df['avg_price_std_30'] + eps), 15)
      + 0.15 * df['sent_decay']
      + 0.10 * df['sent_agree'] * ts_rank(df['close_pct_1D'], 10)
    )

    df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']] = \
        df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']].fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for NAB completed.")
    return df


def apply_alphas_OCB(df):
    df = df.copy()
    print("Applying alphas for OCB...")


    EPS = 1e-8

    # ------------------------------------------------------------------ #
    # 0. Cleaning
    # ------------------------------------------------------------------ #
    df = df.sort_index()
    df = df.ffill()
    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)
    df = df.fillna(0.0)

    # ------------------------------------------------------------------ #
    # 1. Helpers
    # ------------------------------------------------------------------ #
    def ts_z(s, w):
        """Rolling time-series z-score, NaN/inf -> 0 (neutral)."""
        mp = max(2, w // 2)
        m  = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        z  = (s - m) / (sd + EPS)
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def ts_rank(s, w):
        """Centered rolling percentile rank in [-0.5, 0.5]."""
        mp = max(2, w // 2)
        r = s.rolling(w, min_periods=mp).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return (r.fillna(0.5) - 0.5)

    def clip3(s):
        return s.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-3, 3)

    # ------------------------------------------------------------------ #
    # 2. Sentiment composites (never used as denominators)
    # ------------------------------------------------------------------ #
    df['title_net']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']    # -1/0/1
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']  # -1/0/1
    df['sent_net']    = 0.5 * (df['title_net'] + df['content_net'])                # -1..1
    df['sent_agree']  = df['title_net'] * df['content_net']                        # -1/0/1
    df['sent_flow_5'] = df['content_net'].rolling(5, min_periods=1).mean()
    df['sent_shock']  = df['content_net'].diff().fillna(0.0)                       # -2..2

    # ------------------------------------------------------------------ #
    # 3. Continuous building blocks (normalized)
    # ------------------------------------------------------------------ #
    z_ret1     = ts_z(df['close_pct_1D'], 10)                       # 1D momentum z
    z_ret2     = ts_z(df['close_pct_2D'], 10)                       # 2D momentum z
    z_avgret   = ts_z(df['avg_price_pct_1D'], 10)                   # VWAP-proxy return z
    z_volstd   = ts_z(df['volume_std_30'], 20)                      # volume-dispersion z
    z_volshock = ts_z(df['volume'] - df['volume_mean_30'], 20)      # volume surprise z
    r_close5   = ts_rank(df['close_std_5'], 20)                     # short-vol rank
    vol_ratio  = np.log((df['volume_ewm_10'] + EPS) /
                        (df['volume_ewm_20'] + EPS))                # fast/slow vol trend
    z_volratio = ts_z(vol_ratio, 15)
    vol_regime = (df['avg_price_std_5'] /
                  (df['avg_price_std_30'] + EPS)).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    z_regime   = ts_z(vol_regime, 20)
    loc_range  = ((df['close'] - df['low']) /
                  (df['high'] - df['low'] + EPS)).clip(0, 1) - 0.5  # intraday close location
    gap        = ((df['open'] - df['close'].shift(1)) /
                  (df['close'].shift(1) + EPS)).fillna(0.0)
    z_gap      = ts_z(gap, 10)

    # ------------------------------------------------------------------ #
    # 4. ALPHAS
    # ------------------------------------------------------------------ #

    # Alpha 1 — Volatility-scaled sentiment momentum (directional multiplier)
    df['alpha_1'] = clip3(z_volstd * z_ret1 * (df['content_net'] + df['title_net']))

    # Alpha 2 — Sentiment-conditioned volume-shock reversal
    df['alpha_2'] = clip3(-np.sign(df['close_pct_2D']) * np.abs(z_volshock) *
                          (r_close5 + 0.5) * df['sent_net'])

    # Alpha 3 — Confirmation alpha: intraday close location x accumulation trend,
    #           gated by title/content agreement
    df['alpha_3'] = clip3(loc_range * z_volratio * df['sent_agree'] * 2.0)

    # Alpha 4 — Additive sentiment tilt on a normalized trend/vol-regime score
    df['alpha_4'] = clip3((z_avgret - 0.5 * z_regime) * (1.0 + df['sent_flow_5']))

    # Alpha 5 — News-shock gap fade (mean reversion after a sentiment flip)
    df['alpha_5'] = clip3(-z_gap * (1.0 + np.abs(z_ret2)) * 0.5 * df['sent_shock'])

    # Final safety net
    for c in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for OCB completed.")
    return df


def apply_alphas_PGB(df):
    df = df.copy()
    print("Applying alphas for PGB...")


    eps = 1e-8

    # ----------------------------------------------------------------------
    # 0) housekeeping
    # ----------------------------------------------------------------------
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    num_cols = ['open', 'high', 'low', 'close', 'volume',
                'avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D', 'volume_ewm_10',
                'close_std_5', 'close_pct_2D', 'volume_std_30', 'avg_price_std_30',
                'volume_ewm_20', 'avg_price_std_5']
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan).ffill()

    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    for c in sent_cols:
        df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0)

    # ----------------------------------------------------------------------
    # 1) helpers: causal z-score, rolling percentile rank, clean-up
    # ----------------------------------------------------------------------
    def ts_z(s, w=10, mp=3, cap=4.0):
        m = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        return ((s - m) / (sd + eps)).clip(-cap, cap)

    def ts_rank(s, w=10, mp=3):
        return s.rolling(w, min_periods=mp).rank(pct=True) - 0.5   # centred in [-0.5, 0.5]

    def clean(s):
        return (s.replace([np.inf, -np.inf], np.nan)
                 .ffill()
                 .fillna(0.0))

    # ----------------------------------------------------------------------
    # 2) sentiment composites (additive / multiplicative only - never denominators)
    # ----------------------------------------------------------------------
    df['title_net']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # -1/0/1
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # -1/0/1
    df['sent_net']    = (df['title_net'] + df['content_net']).clip(-1, 1)            # -1/0/1
    df['sent_pers']   = df['sent_net'].ewm(halflife=3, adjust=False).mean()          # decaying memory
    df['sent_conf']   = df['title_net'] * df['content_net']                          # agreement flag
    df['sent_div']    = df['title_net'] - df['content_net']                          # divergence

    # ----------------------------------------------------------------------
    # 3) normalised building blocks
    # ----------------------------------------------------------------------
    z_ret1   = clean(ts_z(df['close_pct_1D'], 10))
    z_ret2   = clean(ts_z(df['close_pct_2D'], 10))
    z_close  = clean(ts_z(df['close'], 10))
    vol_surp = clean((df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps)).clip(-4, 4)
    vol_rank = clean(ts_rank(df['volume'], 10))
    vol_accel = clean(df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0).clip(-2, 2)
    vol_ratio_st = clean(df['close_std_5'] / (df['avg_price_std_30'] + eps)).clip(0, 5)
    compress = clean(ts_rank(df['avg_price_std_30'] / (df['avg_price_std_5'] + eps), 10))
    rng = (df['high'] - df['low']).replace(0.0, np.nan)
    clv = clean(2.0 * (df['close'] - df['low']) / (rng + eps) - 1.0).clip(-1, 1)   # intraday close location

    # ----------------------------------------------------------------------
    # 4) THE ALPHAS
    # ----------------------------------------------------------------------
    # A1: sentiment-confirmed, volume-validated momentum
    df['alpha_1'] = df['sent_net'] * z_ret1 * (1.0 + vol_surp.clip(0, 3))

    # A2: sentiment-tilted mean reversion
    df['alpha_2'] = (-z_close * vol_ratio_st) + 0.75 * df['sent_pers']

    # A3: volatility-compression breakout, gated by news polarity
    df['alpha_3'] = df['sent_net'] * compress * np.sign(df['close_pct_2D']).fillna(0.0)

    # A4: title-vs-content divergence, reversed against intraday close location
    df['alpha_4'] = -df['sent_div'] * clv * (0.5 + vol_rank)

    # A5: attention-decay flow signal weighted by persistent, coherent sentiment
    df['alpha_5'] = df['sent_pers'] * vol_accel * (1.0 + 0.5 * df['sent_conf']) * (1.0 + z_ret2)

    # ----------------------------------------------------------------------
    # 5) final sanitisation + optional post-normalisation for back-testing
    # ----------------------------------------------------------------------
    alpha_cols = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    for a in alpha_cols:
        df[a] = df[a].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df[a + '_z'] = clean(ts_z(df[a], 10)).fillna(0.0)   # scale-free version for blending

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for PGB completed.")
    return df


def apply_alphas_SGB(df):
    df = df.copy()
    print("Applying alphas for SGB...")


    eps = 1e-9

    # ---------- helpers ----------
    def zs(x, w, mp=None):
        """Rolling time-series z-score with safe denominator."""
        mp = mp if mp is not None else max(2, w // 2)
        m = x.rolling(w, min_periods=mp).mean()
        s = x.rolling(w, min_periods=mp).std()
        z = (x - m) / (s.abs() + eps)
        return z.replace([np.inf, -np.inf], np.nan)

    def ts_rank(x, w, mp=None):
        """Trailing percentile rank in [0,1]."""
        mp = mp if mp is not None else max(2, w // 2)
        return x.rolling(w, min_periods=mp).apply(
            lambda v: pd.Series(v).rank(pct=True).iloc[-1], raw=False)

    def clean(x, lo=-3.0, hi=3.0):
        return (pd.Series(x, index=df.index)
                .replace([np.inf, -np.inf], np.nan)
                .clip(lo, hi)
                .fillna(0.0))

    # ---------- base transforms ----------
    log_vol      = np.log1p(df['volume'].clip(lower=0))
    log_vol_e20  = np.log1p(df['volume_ewm_20'].clip(lower=0))
    log_vol_e10  = np.log1p(df['volume_ewm_10'].clip(lower=0))
    log_vol_m30  = np.log1p(df['volume_mean_30'].clip(lower=0))

    z_vol_std30  = zs(np.log1p(df['volume_std_30'].clip(lower=0)), 20)
    z_close_5    = zs(df['close'], 5, mp=3)
    z_ret1       = zs(df['close_pct_1D'], 10, mp=4)
    vol_shock    = zs(log_vol - log_vol_e20, 20, mp=5)
    vol_shock10  = zs(log_vol - log_vol_e10, 20, mp=5)
    liq_rank     = ts_rank(log_vol - log_vol_m30, 20, mp=5)

    rng          = (df['high'] - df['low']).abs() + eps
    close_pos    = ((df['close'] - df['low']) / rng) * 2.0 - 1.0   # in [-1, 1]

    vol_ratio_p  = df['close_std_5'] / (df['avg_price_std_30'].abs() + eps)
    vol_comp     = df['avg_price_std_5'] / (df['avg_price_std_30'].abs() + eps)

    # ---------- sentiment (never in a denominator) ----------
    net_title    = df['title_sent_pos_disc']   + df['title_sent_neg_disc']    # {-1,0,1}
    net_content  = df['content_sent_pos_disc'] + df['content_sent_neg_disc']  # {-1,0,1}
    net_all      = np.sign(net_title + net_content)                           # {-1,0,1}
    neg_only     = (net_content + net_title).clip(upper=0).apply(np.sign)     # {-1,0}
    no_bad_news  = 1.0 + neg_only                                             # gate: 1 if no bad news, 0 if bad
    sent_decay   = (net_title + net_content).ewm(span=3, adjust=False).mean()  # persisting news impulse

    # ---------- ALPHAS ----------
    # 1) Volatility-scaled, sentiment-directed momentum
    df['alpha_1'] = clean(z_vol_std30 * z_ret1 * net_all)

    # 2) Sentiment-gated mean reversion (fade 2D move unless bad news justifies it)
    df['alpha_2'] = clean(-df['close_pct_2D'] * np.tanh(vol_ratio_p) * no_bad_news * 10.0)

    # 3) News-shifted volume-surprise breakout (active even on neutral days)
    df['alpha_3'] = clean(vol_shock * close_pos * (1.0 + 0.5 * net_content + 0.25 * net_title))

    # 4) Volatility-compression signal with sentiment-supplied direction
    df['alpha_4'] = clean((1.0 - np.tanh(vol_comp)) *
                          (net_content + 0.5 * np.sign(df['avg_price_pct_1D'])))

    # 5) Liquidity-weighted, decayed news drift minus extension penalty
    df['alpha_5'] = clean(liq_rank.fillna(0.5) * sent_decay - 0.3 * z_close_5 * np.abs(sent_decay))

    # ---------- final hygiene ----------
    alpha_cols = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    df[alpha_cols] = (df[alpha_cols]
                      .replace([np.inf, -np.inf], np.nan)
                      .fillna(0.0)
                      .astype(float))

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for SGB completed.")
    return df


def apply_alphas_SHB(df):
    df = df.copy()
    print("Applying alphas for SHB...")


    eps = 1e-9

    # ------------------------------------------------------------------ helpers
    def ts_z(s, w):
        """Rolling time-series z-score, outlier-clipped."""
        m  = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std()
        return ((s - m) / (sd + eps)).clip(-3, 3)

    def ts_rank(s, w):
        """Rolling percentile rank centred at 0 -> [-0.5, +0.5]."""
        return s.rolling(w, min_periods=max(2, w // 2)).rank(pct=True) - 0.5

    def clean(s):
        return s.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # ------------------------------------------------------------------ sentiment blocks
    for c in ['title_sent_pos_disc', 'title_sent_neg_disc',
              'content_sent_pos_disc', 'content_sent_neg_disc']:
        df[c] = df[c].fillna(0.0)

    net_title   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # {-1,0,1}
    net_content = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # {-1,0,1}
    net_all     = (net_title + net_content).clip(-1, 1)                        # {-1,0,1}
    sent_decay  = net_all.ewm(halflife=3, min_periods=1).mean()                # news memory
    sent_3d     = (net_all.rolling(3, min_periods=1).sum()).clip(-2, 2)        # news cluster
    divergence  = (net_title - net_content).clip(-2, 2)                        # headline vs body

    # ------------------------------------------------------------------ technical blocks
    px_z        = ts_z(df['close'], 10)                                        # price extension
    mom_z       = ts_z(df['close_pct_2D'], 10)                                 # 2-day momentum
    vol_surge   = clean(df['volume'] / (df['volume_mean_30'] + eps)).clip(0, 4)
    vol_shock   = clean((df['volume'] - df['volume_ewm_20']) /
                        (df['volume_std_30'] + eps)).clip(-3, 3)
    vol_trend   = clean(df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0)
    rel_vol     = clean(df['close_std_5'] / (df['close'] + eps))               # relative vol
    vol_regime  = ts_z(df['avg_price_std_5'] / (df['avg_price_std_30'] + eps), 20)
    range_pos   = clean((df['close'] - df['low']) /
                        (df['high'] - df['low'] + eps)) - 0.5                  # close location
    trend_dev   = clean((df['close'] - df['close'].rolling(10, min_periods=3).mean()) /
                        (df['avg_price_std_30'] + eps)).clip(-3, 3)
    elasticity  = clean(df['close_pct_1D'] / (vol_surge + 0.25))               # price move per unit volume

    # ------------------------------------------------------------------ ALPHAS
    # 1) Sentiment-gated mean reversion / "news-confirmed dip buy"
    df['alpha_1'] = clean(-1.0 * net_all * px_z * vol_surge)

    # 2) News-direction volume shock, damped by volatility
    df['alpha_2'] = clean(sent_3d * vol_shock * (1.0 / (1.0 + 20.0 * rel_vol)))

    # 3) Fade headline/body sentiment divergence against intraday drift
    df['alpha_3'] = clean(-1.0 * divergence * ts_z(df['avg_price_pct_1D'], 10)
                          * (0.5 + ts_rank(df['volume'], 10)))

    # 4) Sentiment-persistence trend rider, scaled by volatility & volume regime
    df['alpha_4'] = clean(sent_decay * trend_dev * (1.0 + vol_trend)
                          * (1.0 - 0.5 * vol_regime))

    # 5) Additive-shift alpha: liquidity-adjusted reversal tilted by news polarity
    df['alpha_5'] = clean(-1.0 * ts_z(elasticity, 20)
                          + 0.75 * sent_decay
                          + 0.50 * net_all * range_pos)

    # ------------------------------------------------------------------ final hygiene
    alpha_cols = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    # optional: put all alphas on a comparable scale for blending / backtesting
    for c in alpha_cols:
        df[c + '_z'] = clean(ts_z(df[c], 20))

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for SHB completed.")
    return df


def apply_alphas_SSB(df):
    df = df.copy()
    print("Applying alphas for SSB...")


    EPS = 1e-8
    df = df.sort_index().copy()

    # ---------- helpers ----------------------------------------------------------
    def ts_z(s, w=20, min_p=5, clip=3.0):
        s = pd.Series(s, index=df.index).astype(float)
        m  = s.rolling(w, min_periods=min_p).mean()
        sd = s.rolling(w, min_periods=min_p).std()
        return ((s - m) / (sd + EPS)).clip(-clip, clip)

    def ts_rank(s, w=20, min_p=5):
        s = pd.Series(s, index=df.index).astype(float)
        r = s.rolling(w, min_periods=min_p).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return r - 0.5                      # centred in [-0.5, +0.5]

    def finalize(s, clip=5.0):
        s = pd.Series(s, index=df.index).astype(float)
        return (s.replace([np.inf, -np.inf], np.nan)
                 .ffill(limit=1)
                 .fillna(0.0)
                 .clip(-clip, clip))

    # ---------- sentiment blocks -------------------------------------------------
    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)

    sent_title = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # {-1,0,1}
    sent_cont  = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # {-1,0,1}
    sent_net   = 0.5 * (sent_title + sent_cont)                              # [-1,1]
    sent_pers  = sent_net.rolling(3, min_periods=1).mean()                    # decayed news
    sent_conf  = sent_title - sent_cont                                       # {-2..2}
    sent_gate  = (sent_net.abs() > 0).astype(float)                           # news / no news

    # ---------- engineered price / volume blocks ---------------------------------
    vol_surprise = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + EPS)
    vol_surprise = vol_surprise.clip(-3, 3)
    vol_trend_z  = ts_z((df['volume_ewm_10'] - df['volume_ewm_20']) /
                        (df['volume_ewm_20'] + EPS))
    vol_regime_z = ts_z(df['close_std_5'] / (df['avg_price_std_30'] + EPS))
    intraday_pos = ((df['close'] - df['low']) /
                    (df['high'] - df['low'] + EPS)) - 0.5                     # [-0.5,0.5]
    mom1_z       = ts_z(df['close_pct_1D'])
    mom2_z       = ts_z(df['close_pct_2D'])
    apct_z       = ts_z(df['avg_price_pct_1D'])
    mr_z         = ((df['close'] - df['close'].rolling(5, min_periods=2).mean()) /
                    (df['close_std_5'] + EPS)).clip(-3, 3)

    # ---------- ALPHAS -----------------------------------------------------------
    # 1) Sentiment-confirmed 2-day reversal, amplified by abnormal volume
    df['alpha_1'] = finalize(-mom2_z * sent_net * (1.0 + vol_surprise.abs()))

    # 2) Persistent-news drift timed by volume acceleration (EWM10 vs EWM20)
    df['alpha_2'] = finalize(sent_pers * vol_trend_z * (1.0 + ts_rank(df['volume'])))

    # 3) Intraday close-location confirmation of news, scaled by volatility regime
    df['alpha_3'] = finalize(2.0 * intraday_pos * sent_net * (1.0 + vol_regime_z.clip(-1, 3)))

    # 4) Title-vs-content disagreement fade of today's move
    df['alpha_4'] = finalize(-0.5 * sent_conf * (ts_rank(df['close_pct_1D']) + apct_z / 3.0))

    # 5) News-gated mean reversion with an additive sentiment tilt
    df['alpha_5'] = finalize((-mr_z * sent_gate + 0.75 * sent_net) *
                             (1.0 + 0.5 * vol_surprise) /
                             (1.0 + ts_z(df['avg_price_std_5']).abs()))

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for SSB completed.")
    return df


def apply_alphas_STB(df):
    df = df.copy()
    print("Applying alphas for STB...")


    EPS = 1e-9

    # ------------------------------------------------------------------ #
    # 0. Housekeeping / missing-data handling
    # ------------------------------------------------------------------ #
    df = df.copy()
    df.index = pd.to_datetime(df.index)
    df = df.sort_index()

    price_cols = ['open', 'high', 'low', 'close', 'volume']
    df[price_cols] = df[price_cols].ffill().bfill()

    sent_cols = ['title_sent_pos_disc', 'title_sent_neg_disc',
                 'content_sent_pos_disc', 'content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)          # no news == neutral

    stat_cols = ['avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D', 'volume_ewm_10',
                 'close_std_5', 'close_pct_2D', 'volume_std_30', 'avg_price_std_30',
                 'volume_ewm_20', 'avg_price_std_5']
    df[stat_cols] = df[stat_cols].ffill().fillna(0.0)

    # ------------------------------------------------------------------ #
    # 1. Normalisation helpers (time-series, single-name safe)
    # ------------------------------------------------------------------ #
    def ts_z(s, w=10, min_p=3, clip=3.0):
        """Rolling time-series Z-score, NaN-safe and outlier-clipped."""
        m  = s.rolling(w, min_periods=min_p).mean()
        sd = s.rolling(w, min_periods=min_p).std()
        z  = (s - m) / (sd + EPS)
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-clip, clip)

    def ts_rank(s, w=10, min_p=3):
        """Rolling percentile rank in [0,1] -> centred to [-0.5, 0.5]."""
        r = s.rolling(w, min_periods=min_p).apply(
                lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return (r.fillna(0.5) - 0.5)

    def scale01(s, w=20, min_p=3):
        """Rolling min-max scaling to [0,1]."""
        lo = s.rolling(w, min_periods=min_p).min()
        hi = s.rolling(w, min_periods=min_p).max()
        return ((s - lo) / (hi - lo + EPS)).fillna(0.5)

    # ------------------------------------------------------------------ #
    # 2. Sentiment composites (additive / multiplicative, never denominators)
    # ------------------------------------------------------------------ #
    df['net_title']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']     # {-1,0,1}
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']   # {-1,0,1}
    df['net_sent']    = 0.5 * (df['net_title'] + df['net_content'])                 # [-1,1]
    df['news_intensity'] = df['net_title'].abs() + df['net_content'].abs()          # {0,1,2}
    df['agree']       = np.sign(df['net_title'] * df['net_content'])                # {-1,0,1}
    df['sent_persist'] = df['net_sent'].ewm(span=5, adjust=False).mean()            # decaying news memory

    # ------------------------------------------------------------------ #
    # 3. Intermediate normalised drivers
    # ------------------------------------------------------------------ #
    vol_surge   = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + EPS)   # volume shock
    vol_surge   = vol_surge.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-3, 3)
    ewm_diverg  = ts_z(df['volume_ewm_10'] / (df['volume_ewm_20'] + EPS) - 1.0, w=10)   # short vs long flow
    clv         = ((2 * df['close'] - df['high'] - df['low']) /
                   (df['high'] - df['low'] + EPS)).clip(-1, 1)                          # close location value
    z_r1        = ts_z(df['close_pct_1D'], w=10)                                        # 1D momentum Z
    z_r2        = ts_z(df['close_pct_2D'], w=10)                                        # 2D momentum Z
    z_avg1      = ts_z(df['avg_price_pct_1D'], w=10)                                    # VWAP-ish momentum Z
    inv_vol     = 1.0 / (df['avg_price_std_5'] / df['close'] + 1e-4)                    # inverse realised vol
    inv_vol     = ts_rank(inv_vol, w=10) + 0.5                                          # -> [0,1], robust
    vol_regime  = ts_z(df['close_std_5'] / (df['avg_price_std_30'] + EPS), w=10)         # vol expansion

    # ------------------------------------------------------------------ #
    # 4. THE FIVE ALPHAS
    # ------------------------------------------------------------------ #

    # Alpha 1 — Sentiment-directed volume-shock (news + crowd attention)
    df['alpha_1'] = df['net_sent'] * vol_surge * (1.0 + 0.5 * df['news_intensity'])

    # Alpha 2 — Consensus-filtered, volatility-adjusted momentum continuation
    df['alpha_2'] = df['agree'] * np.sign(df['net_content']) * (0.6 * z_r1 + 0.4 * z_r2) * inv_vol

    # Alpha 3 — Price / sentiment gap (convergence of price toward news polarity)
    df['alpha_3'] = (df['sent_persist'] - np.tanh(0.7 * z_r2)) * scale01(df['volume'] / (df['volume_mean_30'] + EPS))

    # Alpha 4 — Order-flow divergence gated by content tone and intraday strength
    df['alpha_4'] = clv * ewm_diverg * (1.0 + df['net_content']) - 0.3 * df['net_title'] * z_avg1

    # Alpha 5 — Volatility-expansion risk regime scaled by persistent news tone
    df['alpha_5'] = df['sent_persist'] * (vol_regime + ts_z(df['avg_price_std_5'], w=10)) \
                    * (1.0 - scale01(df['close_std_5'], w=20))

    # ------------------------------------------------------------------ #
    # 5. Post-processing: clean, standardise, neutral default
    # ------------------------------------------------------------------ #
    alpha_cols = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    for c in alpha_cols:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        df[c] = ts_z(df[c], w=20, min_p=5).clip(-3, 3)      # comparable, outlier-robust scores
        df[c] = df[c].fillna(0.0)                            # neutral = flat position

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for STB completed.")
    return df


def apply_alphas_TCB(df):
    df = df.copy()
    print("Applying alphas for TCB...")


    eps = 1e-9
    df = df.sort_index()

    # ---------- 1. Cleaning ----------
    price_cols = ['open', 'high', 'low', 'close']
    stat_cols  = ['avg_price_pct_1D', 'volume_mean_30', 'close_pct_1D', 'volume_ewm_10',
                  'close_std_5', 'close_pct_2D', 'volume_std_30', 'avg_price_std_30',
                  'volume_ewm_20', 'avg_price_std_5']
    sent_cols  = ['title_sent_pos_disc', 'title_sent_neg_disc',
                  'content_sent_pos_disc', 'content_sent_neg_disc']

    df[price_cols] = df[price_cols].astype(float).ffill()
    df['volume']   = df['volume'].astype(float).fillna(0.0)
    df[stat_cols]  = df[stat_cols].astype(float).ffill().fillna(0.0)
    df[sent_cols]  = df[sent_cols].astype(float).fillna(0.0)

    # ---------- 2. Helpers ----------
    def ts_z(s, w=10):
        mp = max(2, w // 2)
        m  = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        out = (s - m) / (sd + eps)
        return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def ts_rank(s, w=10):
        mp = max(2, w // 2)
        out = s.rolling(w, min_periods=mp).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return out.fillna(0.5)

    def clean(s, n_sig=3.0):
        s = pd.Series(s, index=df.index).replace([np.inf, -np.inf], np.nan).fillna(0.0)
        lim = n_sig * (s.std() + eps)
        return s.clip(-lim, lim)

    # ---------- 3. Sentiment blocks (never in a denominator) ----------
    title_net   = (df['title_sent_pos_disc']   + df['title_sent_neg_disc']).clip(-1, 1)
    content_net = (df['content_sent_pos_disc'] + df['content_sent_neg_disc']).clip(-1, 1)
    news_net    = (title_net + content_net).clip(-1, 1)          # {-1, 0, 1}
    news_hit    = title_net.abs() + content_net.abs()            # {0, 1, 2}  intensity / filter
    news_decay  = news_net.ewm(halflife=3, min_periods=1).mean() # persistence of news tone

    # ---------- 4. Base (sentiment-free) building blocks ----------
    rel_vol      = df['volume'] / (df['volume_mean_30'] + eps)                     # volume surge (>=0)
    vol_trend    = (df['volume_ewm_10'] / (df['volume_ewm_20'] + eps)) - 1.0       # short vs long volume trend
    vol_disp     = df['volume_std_30'] / (df['volume_mean_30'] + eps)              # volume dispersion (>=0)
    intraday_pos = (df['close'] - df['low']) / (df['high'] - df['low'] + eps)      # close location in range
    intraday_ctr = 2.0 * intraday_pos - 1.0                                        # in [-1, 1]
    mom_5        = df['close'] / df['close'].shift(5) - 1.0
    inv_risk     = 1.0 / ((df['close_std_5'] / (df['close'] + eps)) + 1e-4)        # risk-adjustment
    vol_regime   = df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)          # short/long vol regime

    z_ret1  = ts_z(df['close_pct_1D'], 10)
    z_ret2  = ts_z(df['close_pct_2D'], 10)
    z_relv  = ts_z(rel_vol, 20)
    z_vtr   = ts_z(vol_trend, 10)
    z_avgp  = ts_z(df['avg_price_pct_1D'], 10)
    z_std5  = ts_z(df['close_std_5'], 20)
    r_close = ts_rank(df['close'], 20) - 0.5

    # ---------- 5. Alphas ----------
    # A1: sentiment-directed, volume-confirmed 2-day momentum
    df['alpha_1'] = clean(news_net * z_ret2 * rel_vol * (1.0 + 0.5 * z_relv.clip(-2, 2)))

    # A2: news-day overreaction reversal (sentiment used only as an on/off filter)
    df['alpha_2'] = clean(-np.sign(df['close_pct_1D']) * z_ret1.abs() *
                          rel_vol * news_hit * (1.0 + z_std5.clip(-2, 2)))

    # A3: title-vs-content sentiment divergence, timed by volume-trend acceleration
    df['alpha_3'] = clean((title_net - content_net) * z_vtr * vol_disp)

    # A4: sentiment as an additive tilt on intraday close-strength trend (works on no-news days too)
    df['alpha_4'] = clean((intraday_ctr + r_close + 0.75 * news_net) * rel_vol *
                          (1.0 + z_avgp.clip(-2, 2)))

    # A5: decayed-sentiment, risk-adjusted 5-day momentum with vol-regime damping
    df['alpha_5'] = clean(news_decay * mom_5 * inv_risk / (1.0 + vol_regime))

    df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']] = \
        df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']].fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for TCB completed.")
    return df


def apply_alphas_TPB(df):
    df = df.copy()
    print("Applying alphas for TPB...")


    eps = 1e-8
    df = df.sort_index()

    # ---------- 0. Data hygiene ----------
    price_cols = ['open','high','low','close','volume']
    df[price_cols] = df[price_cols].ffill().bfill()
    sent_cols = ['title_sent_pos_disc','title_sent_neg_disc',
                 'content_sent_pos_disc','content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)

    # ---------- 1. Helpers ----------
    def ts_z(s, w, k=3.0):
        m  = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std()
        z  = (s - m) / (sd + eps)
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-k, k)

    def ts_rank(s, w):                      # centered percentile rank in [-0.5, 0.5]
        r = s.rolling(w, min_periods=max(2, w // 2)) \
             .apply(lambda x: (x < x[-1]).mean(), raw=True)
        return r.fillna(0.5) - 0.5

    def safe(s):
        return s.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # ---------- 2. Sentiment constructs ----------
    df['net_title']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # -1/0/1
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # -1/0/1
    df['net_sent']    = df['net_title'] + df['net_content']                          # -2..2
    df['sent_int']    = df['net_title'].abs() + df['net_content'].abs()              # 0..2 attention
    df['sent_mem']    = df['net_sent'].ewm(span=3, adjust=False).mean()              # decaying news
    df['news_flag']   = (df['sent_int'] > 0).astype(float)

    # ---------- 3. Intermediate market features ----------
    df['vol_surprise'] = safe((df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps)).clip(-3, 3)
    df['vol_trend']    = safe(np.log((df['volume_ewm_10'] + eps) / (df['volume_ewm_20'] + eps)))
    df['rel_vol']      = safe(np.log((df['volume'] + eps) / (df['volume_mean_30'] + eps))).clip(-3, 3)
    df['clv']          = safe((2 * df['close'] - df['high'] - df['low']) / (df['high'] - df['low'] + eps))
    df['stretch']      = safe((df['close'] - df['close'].rolling(5, min_periods=3).mean()) /
                              (df['close_std_5'] + eps)).clip(-3, 3)
    df['vol_regime']   = safe((df['avg_price_std_5'] + eps) / (df['avg_price_std_30'] + eps))
    df['breakout']     = safe((df['close'] - df['high'].rolling(5, min_periods=3).max().shift(1)) /
                              (df['avg_price_std_30'] + eps)).clip(-3, 3)

    # ---------- 4. ALPHAS ----------
    # Alpha 1: news-confirmed, volume-validated momentum
    df['alpha_1'] = ts_z(df['close_pct_1D'], 10) * df['rel_vol'] * df['net_sent']

    # Alpha 2: short-term reversion with an additive sentiment tilt (works with or without news)
    df['alpha_2'] = -ts_z(df['close_pct_2D'], 15) + 0.5 * df['sent_mem'] \
                    - 0.5 * df['stretch'] * df['news_flag']

    # Alpha 3: informed-flow signal — abnormal volume + accelerating turnover, signed by content news
    df['alpha_3'] = df['vol_surprise'] * (1.0 + 5.0 * df['vol_trend']) * df['net_content'] \
                    + 0.3 * df['vol_surprise'] * df['net_title']

    # Alpha 4: intraday closing strength amplified by news attention, tilted by polarity
    df['alpha_4'] = ts_z(df['clv'], 10) * (1.0 + df['sent_int']) + 0.3 * df['net_sent'] \
                    - 0.5 * ts_rank(df['vol_regime'], 20) * df['sent_mem'].apply(np.sign)

    # Alpha 5: breakout follow-through vs. fade, gated by sentiment sign
    df['alpha_5'] = df['breakout'] * np.where(df['net_sent'] >= 0, 1.0, -1.0) \
                    * (0.5 + ts_rank(df['volume'], 20) + 0.5 * df['sent_int'])

    # ---------- 5. Post-processing: neutralize NaNs, winsorize, standardize scale ----------
    for a in ['alpha_1','alpha_2','alpha_3','alpha_4','alpha_5']:
        df[a] = safe(df[a])
        df[a] = ts_z(df[a], 20)          # comparable scale across alphas / regimes

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for TPB completed.")
    return df


def apply_alphas_VBB(df):
    df = df.copy()
    print("Applying alphas for VBB...")


    df = df.sort_index().copy()
    eps = 1e-8

    # ---------- helpers ----------
    def ts_z(s, w):
        m  = s.rolling(w, min_periods=max(2, w // 2)).mean()
        sd = s.rolling(w, min_periods=max(2, w // 2)).std()
        z  = (s - m) / (sd + eps)
        return z.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def ts_rank(s, w):                      # centred rolling percentile rank in [-0.5, 0.5]
        r = s.rolling(w, min_periods=max(2, w // 2)).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return (r.fillna(0.5) - 0.5)

    def clean(s, lo=-3.0, hi=3.0):
        return s.replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(lo, hi)

    # ---------- sentiment blocks ----------
    title_net    = df['title_sent_pos_disc'].fillna(0)   + df['title_sent_neg_disc'].fillna(0)
    content_net  = df['content_sent_pos_disc'].fillna(0) + df['content_sent_neg_disc'].fillna(0)
    net_all      = title_net + content_net                       # -2 ... +2
    sent_decay   = net_all.ewm(halflife=3, adjust=False).mean()   # fading news impulse
    title_persist= title_net.rolling(3, min_periods=1).sum()      # news persistence
    news_flag    = (net_all != 0).astype(float)                   # conditional filter

    # ---------- price / volume building blocks ----------
    vol_surprise = clean((df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps))
    vol_trend    = clean(df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0)
    liq_rank     = ts_rank(df['volume'] / (df['volume_mean_30'] + eps), 20)
    rng          = (df['high'] - df['low'])
    intraday_pos = np.where(rng > eps, (df['close'] - df['low']) / (rng + eps) - 0.5, 0.0)
    intraday_pos = pd.Series(intraday_pos, index=df.index)
    vol_regime   = clean(df['avg_price_std_5'] / (df['avg_price_std_30'] + eps), 0.0, 5.0)
    vol_regime_z = ts_z(vol_regime, 20)
    mom1_z       = ts_z(df['close_pct_1D'].fillna(0), 10)
    mom2_z       = ts_z(df['close_pct_2D'].fillna(0), 10)
    px_z         = ts_z(df['close'], 10)
    apx_z        = ts_z(df['avg_price_pct_1D'].fillna(0), 10)

    # ---------- ALPHAS ----------
    # 1) Sentiment-gated, volume-confirmed 1-day momentum
    df['alpha_1'] = clean(net_all * mom1_z * vol_surprise.clip(-3, 3))

    # 2) Decayed news impulse riding the short-vs-long volume trend, damped in high-vol regimes
    df['alpha_2'] = clean(sent_decay * ts_z(vol_trend, 20) / (1.0 + vol_regime))

    # 3) Mean-reversion core with an additive sentiment tilt amplified by abnormal attention
    df['alpha_3'] = clean(-px_z + 0.75 * net_all * (1.0 + ts_z(df['volume'], 20).clip(0, 3)))

    # 4) Intraday closing strength validated by persistent title news and liquidity
    df['alpha_4'] = clean(title_persist * intraday_pos * (0.5 + liq_rank) * 2.0)

    # 5) News-conditional breakout: fires only on news days, direction = news sign,
    #    size = 2-day momentum agreement x volatility expansion
    df['alpha_5'] = clean(news_flag * np.sign(net_all) *
                          (0.5 * mom2_z + 0.5 * apx_z) * (1.0 + vol_regime_z.clip(-1, 3)))

    df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']] = \
        df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']].fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for VBB completed.")
    return df


def apply_alphas_VCB(df):
    df = df.copy()
    print("Applying alphas for VCB...")


    EPS = 1e-9
    df = df.sort_index().copy()

    # ---------- helpers ----------
    def ts_z(s, w=20, minp=None):
        minp = minp or max(3, w // 4)
        m  = s.rolling(w, min_periods=minp).mean()
        sd = s.rolling(w, min_periods=minp).std()
        out = (s - m) / (sd + EPS)
        return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    def ts_rank(s, w=20, minp=None):
        minp = minp or max(3, w // 4)
        out = s.rolling(w, min_periods=minp).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)
        return out.replace([np.inf, -np.inf], np.nan).fillna(0.5)

    def winsor(s, w=60, cap=3.0):
        z = ts_z(s.fillna(0.0), w)
        return z.clip(-cap, cap)

    # ---------- sentiment engineering (never in a denominator) ----------
    for c in ['title_sent_pos_disc', 'title_sent_neg_disc',
              'content_sent_pos_disc', 'content_sent_neg_disc']:
        df[c] = df[c].fillna(0.0)

    df['net_title']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # -1/0/1
    df['net_content'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # -1/0/1
    df['net_sent']    = np.sign(df['net_title'] + df['net_content'])                 # -1/0/1
    df['sent_ewm']    = df['net_sent'].ewm(span=3, adjust=False).mean()              # decayed memory
    df['sent_abs']    = df['net_sent'].abs()                                         # news-event gate

    # ---------- normalised market inputs ----------
    df['vol_surprise']  = ((df['volume'] - df['volume_mean_30']) /
                           (df['volume_std_30'] + EPS)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    df['vol_regime']    = (df['volume_ewm_10'] / (df['volume_ewm_20'] + EPS)) - 1.0
    df['vol_ratio']     = (df['close_std_5'] / (df['avg_price_std_30'] + EPS)) - 1.0     # short vs long vol
    df['range_pos']     = (((df['close'] - df['low']) /
                            (df['high'] - df['low'] + EPS)) - 0.5).clip(-0.5, 0.5).fillna(0.0)
    df['z_ret1']        = ts_z(df['close_pct_1D'], 20)
    df['z_ret2']        = ts_z(df['close_pct_2D'], 20)
    df['z_avgret']      = ts_z(df['avg_price_pct_1D'], 10)
    df['r_vol']         = ts_rank(df['volume'], 20) - 0.5
    df['gap']           = ((df['open'] - df['close'].shift(1)) /
                           (df['close'].shift(1) + EPS)).fillna(0.0)
    df['z_gap']         = ts_z(df['gap'], 20)

    # ---------- ALPHAS ----------
    # 1) Volume-confirmed news direction, scaled by volatility expansion
    df['alpha_1'] = winsor(df['net_sent'] * (1.0 + df['vol_surprise'].clip(-3, 3))
                           * (1.0 + df['vol_ratio'].clip(-1, 3)))

    # 2) Sentiment-modulated 2-day momentum (amplified by good news, cancelled by bad news)
    df['alpha_2'] = winsor(df['z_ret2'] * (1.0 + df['net_sent']) * (0.5 + df['r_vol']))

    # 3) Bad-news overreaction fade (contrarian, gated on news days only)
    df['alpha_3'] = winsor(-df['sent_abs'] * df['z_ret1']
                           * (1.0 + df['vol_surprise'].abs().clip(0, 3))
                           * (1.0 + df['vol_ratio'].clip(-1, 3)))

    # 4) Title-vs-Content divergence traded through the intraday close location
    df['alpha_4'] = winsor((df['net_title'] - df['net_content'])
                           * (df['range_pos'] + df['z_gap'].clip(-3, 3) / 6.0)
                           * (1.0 + df['vol_regime'].clip(-0.5, 1.5)))

    # 5) Decayed news memory riding the liquidity/volatility trend of average price
    df['alpha_5'] = winsor(df['sent_ewm'] * df['z_avgret']
                           * (1.0 + df['vol_regime'].clip(-0.5, 1.5))
                           * (df['avg_price_std_5'] / (df['avg_price_std_30'] + EPS)))

    df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']] = \
        df[['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']].fillna(0.0)

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for VCB completed.")
    return df


def apply_alphas_VIB(df):
    df = df.copy()
    print("Applying alphas for VIB...")


    eps = 1e-9
    df = df.sort_index().copy()

    # ---------- 0. Hygiene ----------
    for c in ['open','high','low','close','volume']:
        df[c] = pd.to_numeric(df[c], errors='coerce').ffill()
    sent_cols = ['title_sent_pos_disc','title_sent_neg_disc',
                 'content_sent_pos_disc','content_sent_neg_disc']
    df[sent_cols] = df[sent_cols].fillna(0.0)

    # ---------- 1. Helpers ----------
    def ts_z(s, w, clip=3.0):
        mp = max(2, w // 2)
        m  = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        return ((s - m) / (sd + eps)).replace([np.inf, -np.inf], np.nan).clip(-clip, clip)

    def ts_rank(s, w):                      # rolling percentile rank in [0,1]
        mp = max(2, w // 2)
        return s.rolling(w, min_periods=mp).apply(
            lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False)

    def fin(s):                             # final cleaning
        return s.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    # ---------- 2. Sentiment blocks ----------
    df['title_net']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # -1/0/1
    df['content_net'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # -1/0/1
    df['sent_net']    = df['title_net'] + df['content_net']                          # -2..2
    df['sent_active'] = ((df['title_net'].abs() + df['content_net'].abs()) > 0).astype(float)
    df['sent_agree']  = df['title_net'] * df['content_net']                          # +1 agree, -1 conflict
    df['sent_ewm']    = df['sent_net'].ewm(halflife=3, min_periods=1).mean()         # decaying memory

    # ---------- 3. Price / volume blocks ----------
    df['vol_shock'] = ((df['volume'] - df['volume_mean_30']) /
                       (df['volume_std_30'] + eps)).clip(-3, 3)                      # volume surprise
    df['vol_trend'] = np.log((df['volume_ewm_10'] + 1.0) / (df['volume_ewm_20'] + 1.0))
    _tr             = (df['high'] - df['low']).replace(0, np.nan)
    df['range_pos'] = (((df['close'] - df['low']) / (_tr + eps)) - 0.5) * 2.0        # -1..1 close location
    df['range_pos'] = df['range_pos'].fillna(0.0)
    df['vol_ratio'] = df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)         # short/long vol regime
    df['ma5']       = df['close'].rolling(5, min_periods=2).mean()
    df['trend5']    = df['close'] / (df['ma5'] + eps) - 1.0
    df['ret_z']     = ts_z(df['close_pct_1D'], 10)
    df['ret2_z']    = ts_z(df['close_pct_2D'], 10)
    df['risk']      = (df['close_std_5'] / (df['close'] + eps))                      # normalized risk

    # =====================================================================
    # ALPHA 1 — Sentiment-confirmed, volume-validated momentum
    # =====================================================================
    df['alpha_1'] = fin(df['sent_net'] * df['ret_z'] * df['vol_shock'])

    # =====================================================================
    # ALPHA 2 — News-day intraday-overshoot fade (sentiment as ON/OFF filter)
    # =====================================================================
    df['alpha_2'] = fin(-1.0 * df['sent_active'] * df['range_pos'] *
                        df['vol_ratio'] * ts_rank(df['volume'], 10))

    # =====================================================================
    # ALPHA 3 — Headline-weighted volatility-breakout tilt
    # =====================================================================
    df['alpha_3'] = fin(((2.0 * df['title_net'] + df['content_net']) / 3.0) *
                        ts_z(df['close_std_5'], 20) * (1.0 + 10.0 * df['vol_trend']))

    # =====================================================================
    # ALPHA 4 — Decayed-sentiment trend carry (risk-scaled)
    # =====================================================================
    df['alpha_4'] = fin(df['sent_ewm'] * (df['trend5'] / (df['risk'] + eps)).clip(-5, 5) *
                        (1.0 + 0.5 * df['sent_agree']))

    # =====================================================================
    # ALPHA 5 — Capitulation reversal: fade sentiment-consistent panic moves
    # =====================================================================
    _gate = ((np.sign(df['ret2_z']) == np.sign(df['sent_net'])) &
             (df['sent_net'] != 0)).astype(float)
    df['alpha_5'] = fin(-1.0 * _gate * df['ret2_z'] * df['vol_shock'].clip(0, 3) *
                        df['sent_net'].abs())

    # ---------- 4. Post-processing: z-score + winsorize every alpha ----------
    for a in ['alpha_1','alpha_2','alpha_3','alpha_4','alpha_5']:
        df[a] = fin(ts_z(df[a], 20, clip=3.0))

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for VIB completed.")
    return df


def apply_alphas_VPB(df):
    df = df.copy()
    print("Applying alphas for VPB...")


    # ------------------------------------------------------------------
    # 0. Preparation
    # ------------------------------------------------------------------
    df = df.sort_index()
    eps = 1e-9

    def ts_z(s, w=20):
        """Causal time-series z-score."""
        mp = max(2, w // 2)
        m  = s.rolling(w, min_periods=mp).mean()
        sd = s.rolling(w, min_periods=mp).std()
        return ((s - m) / (sd + eps)).replace([np.inf, -np.inf], np.nan)

    def ts_rank(s, w=20):
        """Rolling percentile rank mapped to [-1, 1]."""
        mp = max(2, w // 2)
        return s.rolling(w, min_periods=mp).rank(pct=True) * 2.0 - 1.0

    def clean(s, clip=4.0):
        """inf -> NaN -> 0, then winsorize."""
        return (s.replace([np.inf, -np.inf], np.nan)
                 .fillna(0.0)
                 .clip(-clip, clip))

    # ------------------------------------------------------------------
    # 1. Sentiment building blocks (never used as denominators)
    # ------------------------------------------------------------------
    title_net   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']      # {-1,0,1}
    content_net = df['content_sent_pos_disc'] + df['content_sent_neg_disc']    # {-1,0,1}

    df['sent_net']    = title_net + content_net                               # {-2..2}
    df['sent_active'] = df['sent_net'].abs().clip(0, 1)                       # {0,1} news gate
    df['sent_agree']  = np.where(title_net * content_net > 0, df['sent_net'],  # both agree
                        np.where(df['sent_net'] == 0, 0.0, 0.5 * df['sent_net']))
    df['sent_decay']  = df['sent_net'].ewm(halflife=3, min_periods=1).mean()   # persistent shock

    # ------------------------------------------------------------------
    # 2. Normalized price / volume building blocks
    # ------------------------------------------------------------------
    ret1_z    = clean(ts_z(df['close_pct_1D'], 20))
    ret2_z    = clean(ts_z(df['close_pct_2D'], 10))
    avgret_z  = clean(ts_z(df['avg_price_pct_1D'], 20))

    vol_surp  = clean((df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + eps))
    vol_trend = clean(ts_z(df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1.0, 20))
    vol_cv    = clean(ts_z(df['volume_std_30'] / (df['volume_mean_30'] + eps), 20))

    clv       = clean((2.0 * df['close'] - df['high'] - df['low']) /
                      (df['high'] - df['low'] + eps))                # close location value
    clv_r     = clean(ts_rank(clv, 10))

    vol_ratio = (df['avg_price_std_5'] + eps) / (df['avg_price_std_30'] + eps)
    compress  = clean(-ts_rank(vol_ratio, 20))                        # +1 = squeezed vol
    trend5    = np.sign(df['close'] - df['close'].shift(5)).fillna(0.0)
    std_ratio = clean(ts_z(df['close_std_5'] / (df['avg_price_std_30'] + eps), 20))

    # ------------------------------------------------------------------
    # 3. The five alphas
    # ------------------------------------------------------------------
    # Alpha 1: sentiment-directed, dispersion-scaled 1-day momentum
    df['alpha_1'] = clean(ret1_z * (1.0 + vol_cv.abs()) * df['sent_net'])

    # Alpha 2: news-confirmed volume shock (participation-driven continuation)
    df['alpha_2'] = clean(np.sign(ret1_z) * (vol_surp + vol_trend) * df['sent_decay'])

    # Alpha 3: sentiment-gated regime switch (trend on news days, reversal on quiet days)
    df['alpha_3'] = clean(df['sent_active'] * np.sign(df['sent_net']) * ret2_z.abs()
                          - (1.0 - df['sent_active']) * ret2_z * (1.0 + std_ratio.abs()))

    # Alpha 4: intraday close-location confirmed by title/content agreement
    df['alpha_4'] = clean(clv_r * (1.0 + vol_trend) * df['sent_agree'])

    # Alpha 5: volatility-compression breakout, direction chosen by news then trend
    df['alpha_5'] = clean(compress * (df['sent_decay'] + 0.5 * trend5 * (1.0 - df['sent_active']))
                          * (1.0 + avgret_z.abs()))

    # ------------------------------------------------------------------
    # 4. Final standardization + tradable (lagged) versions
    # ------------------------------------------------------------------
    for c in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
        df[c]          = clean(ts_z(df[c], 20).fillna(df[c]))   # comparable scale across alphas
        df[c + '_lag'] = df[c].shift(1).fillna(0.0)             # use vs. next-day return

    alpha_cols = [col for col in df.columns if col.startswith("alpha_")]
    df[alpha_cols] = (
        df[alpha_cols].replace([np.inf, -np.inf], np.nan).ffill().fillna(0.0)
    )
    print("Alpha application for VPB completed.")
    return df


ALPHA_FUNCTIONS = {
    "ABB": apply_alphas_ABB,
    "ACB": apply_alphas_ACB,
    "BAB": apply_alphas_BAB,
    "BID": apply_alphas_BID,
    "BVB": apply_alphas_BVB,
    "CTG": apply_alphas_CTG,
    "EIB": apply_alphas_EIB,
    "HDB": apply_alphas_HDB,
    "KLB": apply_alphas_KLB,
    "LPB": apply_alphas_LPB,
    "MBB": apply_alphas_MBB,
    "MSB": apply_alphas_MSB,
    "NAB": apply_alphas_NAB,
    "OCB": apply_alphas_OCB,
    "PGB": apply_alphas_PGB,
    "SGB": apply_alphas_SGB,
    "SHB": apply_alphas_SHB,
    "SSB": apply_alphas_SSB,
    "STB": apply_alphas_STB,
    "TCB": apply_alphas_TCB,
    "TPB": apply_alphas_TPB,
    "VBB": apply_alphas_VBB,
    "VCB": apply_alphas_VCB,
    "VIB": apply_alphas_VIB,
    "VPB": apply_alphas_VPB,
}


def apply_alphas_company(df, ticker):
    apply_function = ALPHA_FUNCTIONS.get(ticker)
    if apply_function is None:
        print(f"No alpha function defined for {ticker}. Returning original DataFrame.")
        return df
    return apply_function(df)
