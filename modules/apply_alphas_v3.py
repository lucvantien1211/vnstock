import pandas as pd
import numpy as np

#deepseek-v4-flash diff prompt
def apply_alphas_ABB(df):
    df = df.copy()
    print("Applying alphas for ABB...")

    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['title_polarity']   = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # Rolling means (used in several alphas)
    df['close_ma_5'] = df['close'].rolling(5).mean()
    df['close_ma_10'] = df['close'].rolling(10).mean()

    # ---- Alpha 1: Momentum confirmed by volume ---- #
    # 2-day close return weighted by current volume relative to historical mean volume
    df['alpha_1'] = (
        df['close_pct_2D'] *
        (df['volume'] / (df['volume_mean_30'] + 1e-8))
    )

    # ---- Alpha 2: Volatility-adjusted mean reversion ---- #
    # Negative deviation from 5-day mean, normalized by volatility. 
    # When price is above mean and volatility is low, signal is more negative.
    df['alpha_2'] = - (df['close'] - df['close_ma_5']) / (df['close_std_5'] + 1e-8)

    # ---- Alpha 3: Volume breakout with intraday range persistence ---- #
    # Use high‑low range relative to close to capture explosive moves.
    # Multiply by normalized volume to amplify only when volume is exceptional.
    df['hl_range'] = df['high'] - df['low']
    df['hl_range_norm'] = df['hl_range'] / (df['close'] + 1e-8)
    df['volume_ratio'] = df['volume'] / (df['volume_ewm_10'] + 1e-8)
    df['alpha_3'] = df['hl_range_norm'] * np.log1p(df['volume_ratio'])

    # ---- Alpha 4: Volatility contraction / expansion ---- #
    # Ratio of short‑term to long‑term volatility (avg price std).
    # A small ratio indicates contraction (often precedes a breakout).
    # We take (1 - ratio) so that contraction yields a positive signal.
    epsilon = 1e-8
    df['vol_ratio'] = (df['avg_price_std_5'] + epsilon) / (df['avg_price_std_30'] + epsilon)
    df['alpha_4'] = 1.0 - df['vol_ratio']

    # ---- Alpha 5: Sentiment-weighted short-term reversal ---- #
    # Base reversal signal is -1 * daily close change.
    # Sentiment (content_polarity) acts as an additive bias.
    # When sentiment is positive, it adds to the reversal (i.e., more bearish);
    # when negative, it subtracts (less bearish / more bullish).
    df['reversal'] = -df['close_pct_1D']
    df['alpha_5'] = df['reversal'] + 0.2 * df['content_polarity']

    # Optional: drop helper columns to keep DataFrame clean (not necessary)
    # df.drop(['close_ma_5','close_ma_10','hl_range','hl_range_norm','volume_ratio','vol_ratio','reversal'], axis=1, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for ABB completed.")
    return df


def apply_alphas_ACB(df):
    df = df.copy()
    print("Applying alphas for ACB...")

    # Compute sentiment polarities
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # -------------------------------------------------------------------
    # Alpha 1: News-Confirmed Price Momentum
    # Description: Amplifies the 1-day price return when news sentiment is positive and volume is above its 30-day average.
    #              Uses content sentiment as a directional multiplier on momentum.
    # -------------------------------------------------------------------
    df['alpha_1'] = (
        df['close_pct_1D']
        * (1 + 0.5 * df['content_polarity'])
        * np.log1p(df['volume'] / (df['volume_mean_30'] + 1e-8))
    )

    # -------------------------------------------------------------------
    # Alpha 2: Volatility-Controlled Mean Reversion with Sentiment Filter
    # Description: Captures mean-reversion tendencies after sharp moves.
    #              Deviation from 5-day moving average is scaled by short-term volatility and adjusted by content sentiment.
    #              Negative sentiment strengthens the reversion signal.
    # -------------------------------------------------------------------
    df['close_ma5'] = df['close'].rolling(5, min_periods=1).mean()
    deviation = (df['close'] - df['close_ma5']) / (df['close_ma5'] + 1e-8)
    vol_scalar = df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-8)
    df['alpha_2'] = -deviation * vol_scalar * (1 + 0.5 * df['content_polarity'])

    # -------------------------------------------------------------------
    # Alpha 3: Volume Breakout with Title Sentiment Confirmation
    # Description: Identifies days where volume surges relative to its 20-day exponential average.
    #              A positive title sentiment confirms the breakout direction, while negative sentiment reverses the signal.
    # -------------------------------------------------------------------
    volume_ratio = df['volume'] / (df['volume_ewm_20'] + 1e-8)
    df['alpha_3'] = volume_ratio * df['close_pct_1D'] * (1 + 0.3 * df['title_polarity'])

    # -------------------------------------------------------------------
    # Alpha 4: Sentiment Disagreement and Liquidity Imbalance
    # Description: Exploits differences between title and content sentiment.
    #              When they disagree (e.g. positive title, negative content), high volume indicates market confusion and potential reversal.
    #              The absolute difference in polarities is multiplied by the volume-to-mean ratio and the sign of recent return.
    # -------------------------------------------------------------------
    sentiment_divergence = df['title_polarity'] - df['content_polarity']
    volume_strength = df['volume'] / (df['volume_mean_30'] + 1e-8)
    df['alpha_4'] = sentiment_divergence * volume_strength * np.sign(df['close_pct_1D'] + 1e-8)

    # -------------------------------------------------------------------
    # Alpha 5: Volatility Contraction with Sentiment Regime
    # Description: Measures the recent contraction in volatility (short-term vs long-term standard deviation).
    #              A contraction combined with positive news suggests an imminent expansion (breakout).
    #              Volatility contraction is indicated by (long_vol - short_vol) / long_vol.
    # -------------------------------------------------------------------
    vol_contraction = (df['avg_price_std_30'] - df['avg_price_std_5']) / (df['avg_price_std_30'] + 1e-8)
    # Use content_polarity as a regime switch: positive news amplifies contraction signal, negative dampens.
    df['alpha_5'] = vol_contraction * np.sign(df['close_pct_1D'] + 1e-8) * (1 + 0.5 * df['content_polarity'])

    # -------------------------------------------------------------------
    # Clean temporary columns (optional)
    df.drop(columns=['close_ma5'], inplace=True, errors='ignore')
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for ACB completed.")
    return df


def apply_alphas_BAB(df):
    df = df.copy()
    print("Applying alphas for BAB...")

    # Pre-compute polarities
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # ------------------------------
    # Alpha 1: News-Confirmed Momentum
    # ------------------------------
    # Intuition: Recent price movement is more reliable when accompanied by
    # elevated volume and positive (or negative) news sentiment. This factor
    # scales the 1-day return by a volume surge ratio and adds a sentiment boost.
    # High positive values suggest a strong, confirmed upward move.
    volume_surge = df['volume'] / (df['volume_mean_30'] + 1e-8)
    sentiment_boost = 1 + 0.5 * df['content_polarity']  # ranges 0.5 to 1.5
    df['alpha_1'] = df['close_pct_1D'] * volume_surge * sentiment_boost

    # ------------------------------
    # Alpha 2: Mean Reversion with Volatility & Sentiment Adjustment
    # ------------------------------
    # Intuition: Extreme price moves tend to revert, especially when volatility
    # is high. This factor is the negative of the return scaled by trailing
    # volatility. The sentiment multiplier amplifies the signal when news aligns
    # with the expected reversion (e.g., positive sentiment after a drop).
    vol_scaled_return = -df['close_pct_1D'] / (df['close_std_5'] + 1e-8)
    sentiment_mult = 1 + 0.5 * df['title_polarity']
    df['alpha_2'] = vol_scaled_return * sentiment_mult

    # ------------------------------
    # Alpha 3: Low-Volatility Breakout
    # ------------------------------
    # Intuition: A volume spike that occurs while volatility is contracting
    # signals a breakout from a quiet period. The factor combines the volume
    # ratio (current vs. EWMA) with a volatility contraction ratio, and is
    # adjusted by content sentiment to favour breakouts with supportive news.
    volume_ratio = df['volume'] / (df['volume_ewm_20'] + 1e-8)
    vol_contract_ratio = df['avg_price_std_5'] / (df['avg_price_std_30'] + 1e-8)
    # Want low recent vol relative to long-term vol -> subtraction from 1 gives high signal for contraction
    breakout_score = volume_ratio * (1 - vol_contract_ratio)
    sentiment_adj = 1 + 0.5 * df['content_polarity']
    df['alpha_3'] = breakout_score * sentiment_adj

    # ------------------------------
    # Alpha 4: Volume-Weighted Price Surprise
    # ------------------------------
    # Intuition: A price change that occurs on unusually high (or low) volume
    # is more informative. This factor measures the interaction between
    # return and standardized volume deviation from the mean, then adds a
    # sentiment tilt. Positive values indicate a price move supported by
    # surprising volume flow.
    vol_dev = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-8)
    sentiment_tilt = 1 + 0.5 * df['title_polarity']
    df['alpha_4'] = df['close_pct_1D'] * vol_dev * sentiment_tilt

    # ------------------------------
    # Alpha 5: Sentiment Disagreement Reversal
    # ------------------------------
    # Intuition: When title and content sentiment disagree (one positive,
    # one negative), the market may be confused, often leading to a reversal
    # of the recent price move. This factor flips the sign of the return
    # multiplied by the product of the two polarities. The product is:
    #   +1 when both agree,
    #   -1 when they disagree,
    #    0 when either is neutral.
    # Thus the final signal is -return * product, which yields:
    #   – trend continuation when sentiment agrees,
    #   + reversal when sentiment disagrees.
    sentiment_product = df['title_polarity'] * df['content_polarity']
    df['alpha_5'] = -df['close_pct_1D'] * sentiment_product
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BAB completed.")
    return df


def apply_alphas_BID(df):
    df = df.copy()
    print("Applying alphas for BID...")

    # Compute sentiment polarities
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # Alpha 1: Momentum Confirmation with Volume and Sentiment
    # Signal strengthens when volume is high and content sentiment aligns with price direction.
    df['alpha_1'] = (df['close_pct_1D'] * 
                     (df['volume'] / (df['volume_mean_30'] + 1e-8)) * 
                     (1 + 0.5 * df['content_polarity']))

    # Alpha 2: Mean Reversion with Volatility and Title Sentiment Filter
    # Reversion is amplified when title sentiment opposes the recent move.
    reversion_multiplier = 1 - 0.5 * np.sign(df['close_pct_1D'] + 1e-12) * df['title_polarity']
    df['alpha_2'] = (-df['close_pct_1D'] / (df['close_std_5'] + 1e-8)) * reversion_multiplier

    # Alpha 3: Volume Breakout with Sentiment Confirmation
    # Capture volume surge relative to EWMA, combined with price change and content sentiment.
    df['alpha_3'] = ((df['volume'] / (df['volume_ewm_20'] + 1e-8) - 1) * 
                     df['close_pct_1D'] * 
                     (1 + 0.5 * df['content_polarity']))

    # Alpha 4: Volatility-Adjusted Trend (2-day return / long-term vol) with Content Sentiment
    # Trend signal scaled by long-term volatility to account for risk regime.
    df['alpha_4'] = (df['close_pct_2D'] / (df['avg_price_std_30'] + 1e-8) * 
                     (1 + 0.5 * df['content_polarity']))

    # Alpha 5: Sentiment Disagreement Contrarian Signal (Title vs Content)
    # Bet on reversal when title and content sentiment disagree.
    disagreement_flag = (1 - df['title_polarity'] * df['content_polarity']) / 2
    df['alpha_5'] = -df['close_pct_1D'] * disagreement_flag

    # (Optional) Drop temporary columns if needed
    # df.drop(['title_polarity', 'content_polarity'], axis=1, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BID completed.")
    return df


def apply_alphas_BVB(df):
    df = df.copy()
    print("Applying alphas for BVB...")
    # Section 1 — Python Code


    # Derive polarity features
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # ------------------------------------------------------------------------
    # Alpha 1: News-Confirmed Momentum
    # Intuition: Recent price change (momentum) is amplified when both title and
    # content sentiment are positive (agreement), dampened when negative, and
    # left unchanged when neutral or mixed. This captures directional confirmation
    # from news.
    sentiment_agreement = title_polarity + content_polarity  # values: -2, -1, 0, 1, 2
    df['alpha_1'] = df['close_pct_1D'] * (1 + 0.5 * np.sign(sentiment_agreement))

    # ------------------------------------------------------------------------
    # Alpha 2: Volume Breakout with Sentiment Filter
    # Intuition: Identify days where volume surges relative to its 30‑day mean.
    # The signal is given direction by the sign of the daily return. Positive
    # content sentiment strengthens the breakout signal (expect trend continuation),
    # while negative sentiment weakens it.
    df['alpha_2'] = (df['volume'] / df['volume_mean_30'] - 1) * np.sign(df['close_pct_1D']) * (1 + 0.5 * content_polarity)

    # ------------------------------------------------------------------------
    # Alpha 3: Mean Reversion with Sentiment Disagreement
    # Intuition: Bet against the most recent daily return (mean reversion).
    # The strength of the bet is increased when title and content sentiment
    # disagree (one positive, one negative), indicating confusion that often
    # precedes a reversal. Agreement reduces the signal.
    disagreement = np.abs(title_polarity - content_polarity)  # 0, 1, or 2
    df['alpha_3'] = -df['close_pct_1D'] * (1 + 0.5 * disagreement)

    # ------------------------------------------------------------------------
    # Alpha 4: Volatility-Adjusted Trend
    # Intuition: Two‑day return divided by recent 5‑day price volatility gives a
    # risk‑adjusted trend strength. Positive content sentiment boosts the signal
    # (trend likely to persist), negative sentiment dampens it.
    eps = 1e-8
    df['alpha_4'] = (df['close_pct_2D'] / (df['close_std_5'] + eps)) * (1 + 0.5 * content_polarity)

    # ------------------------------------------------------------------------
    # Alpha 5: Liquidity Imbalance with Sentiment
    # Intuition: The dollar‑weighted daily return (percentage return multiplied by
    # volume) captures net buying/selling pressure. Multiplying by a sentiment
    # boost amplifies the interpretation: under positive news, heavy buying is
    # more convincing; under negative news, selling pressure is more alarming.
    df['alpha_5'] = ((df['close'] - df['open']) / (df['open'] + eps)) * df['volume'] * (1 + 0.5 * content_polarity)

    # ------------------------------------------------------------------------
    # Recommended Preprocessing Steps (not executed in this block)
    # 1. Replace any NaN values (e.g., from insufficient history) with 0 or forward fill.
    # 2. Winsorize each alpha at e.g., 0.5% and 99.5% percentiles to limit outliers.
    # 3. Time‑series z‑score normalization: subtract rolling mean (e.g., 10‑day) and
    #    divide by rolling standard deviation (e.g., 10‑day) to make signals stationary.
    # 4. If multiple stocks were present, cross‑sectional ranking would be applied.
    # 5. Clip extreme normalized values (e.g., ±3) to further stabilize.
    # 6. Handle missing sentiment values by assuming neutral (0) if unavailable.
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for BVB completed.")
    return df


def apply_alphas_CTG(df):
    df = df.copy()
    print("Applying alphas for CTG...")

    # =====================================================
    # Precompute sentiment polarity features
    # =====================================================
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # =====================================================
    # Alpha 1: Momentum Confirmation with Sentiment
    # -----------------------------------------------------
    # Captures short-term price momentum amplified by positive content sentiment
    # or dampened by negative sentiment. Intuition: a strong price move confirmed
    # by supportive news is more likely to continue.
    # =====================================================
    df['alpha_1'] = df['close_pct_1D'] * (1 + 0.5 * df['content_polarity'])

    # =====================================================
    # Alpha 2: Mean Reversion with Volatility & Sentiment
    # -----------------------------------------------------
    # Signals a reversal when a large one-day return (relative to recent volatility)
    # occurs, and adjusts the strength based on sentiment. Negative returns with
    # negative sentiment reinforce the reversal signal.
    # =====================================================
    df['alpha_2'] = -df['close_pct_1D'] / (df['close_std_5'] + 1e-8) * (1 + 0.3 * df['content_polarity'])

    # =====================================================
    # Alpha 3: Volume Breakout Confirmed by Price & Title Sentiment
    # -----------------------------------------------------
    # Detects abnormal volume surges relative to the 30-day average. When such
    # surges align with positive (negative) title sentiment, the price move is
    # more likely to be sustained (reversed).
    # =====================================================
    vol_ratio = df['volume'] / (df['volume_mean_30'] + 1e-8) - 1.0
    df['alpha_3'] = vol_ratio * df['close_pct_1D'] * (1 + 0.5 * df['title_polarity'])

    # =====================================================
    # Alpha 4: Volatility-Adjusted Trend with Content Sentiment
    # -----------------------------------------------------
    # Measures the risk-adjusted strength of the 2-day price trend. Dividing by
    # longer-term volatility gives a "t-statistic" like signal, which is then
    # modulated by content sentiment for directional conviction.
    # =====================================================
    df['alpha_4'] = df['close_pct_2D'] / (df['avg_price_std_30'] + 1e-8) * (1 + 0.4 * df['content_polarity'])

    # =====================================================
    # Alpha 5: Sentiment Disagreement & Price Reversal
    # -----------------------------------------------------
    # Exploits divergences between title and content sentiment. A positive difference
    # (title positive, content negative) combined with a recent positive return may
    # indicate over-optimism, suggesting a reversal. The opposite holds for negative
    # differences.
    # =====================================================
    sentiment_diff = df['title_polarity'] - df['content_polarity']
    df['alpha_5'] = sentiment_diff * df['close_pct_1D']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for CTG completed.")
    return df


def apply_alphas_EIB(df):
    df = df.copy()
    print("Applying alphas for EIB...")

    # Ensure the DataFrame is available as 'df'

    # Derive polarity variables
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # Small constant for numerical stability
    EPS = 1e-8

    # Alpha 1: Momentum confirmation with volume and content sentiment
    # Trend signal: 2-day close return
    # Volume confirmation: ratio of short-term EWM volume to 30-day mean volume
    # Sentiment multiplier: amplify with positive content polarity, dampen with negative
    trend = df['close_pct_2D']
    vol_conf = df['volume_ewm_10'] / (df['volume_mean_30'] + EPS)
    df['alpha_1'] = trend * vol_conf * (1 + 0.5 * df['content_polarity'])

    # Alpha 2: Mean reversion with volatility normalization and sentiment filter
    # Reversion signal: negative of 1-day close return normalized by 5-day std
    # If content sentiment is positive, halve the signal (reduce mean-reversion bet)
    raw_rev = -df['close_pct_1D'] / (df['close_std_5'] + EPS)
    sentiment_filter = np.where(df['content_polarity'] > 0, 0.5, 1.0)
    df['alpha_2'] = raw_rev * sentiment_filter

    # Alpha 3: Volume breakout with price direction and content sentiment
    # Volume surge: ratio of current volume to 20-day EWM volume minus 1
    # Direction: 1-day close return
    # Sentiment multiplier
    vol_surge = (df['volume'] / (df['volume_ewm_20'] + EPS)) - 1
    df['alpha_3'] = vol_surge * df['close_pct_1D'] * (1 + 0.5 * df['content_polarity'])

    # Alpha 4: Volatility regime trend with title sentiment
    # Volatility ratio: recent 5-day close std to 30-day average price std
    # When recent vol is low relative to long-term, the signal (1 - ratio) amplifies the trend
    # Trend: 2-day close return
    # Sentiment multiplier using title polarity
    vol_ratio = df['close_std_5'] / (df['avg_price_std_30'] + EPS)
    df['alpha_4'] = (1 - vol_ratio) * df['close_pct_2D'] * (1 + 0.5 * df['title_polarity'])

    # Alpha 5: Sentiment agreement/disagreement with price action
    # Agreement indicator: product of content and title polarity (1=agree, -1=disagree, 0=neutral)
    # Signal: 2-day close return times agreement indicator
    agreement = df['content_polarity'] * df['title_polarity']
    df['alpha_5'] = df['close_pct_2D'] * agreement
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for EIB completed.")
    return df


def apply_alphas_HDB(df):
    df = df.copy()
    print("Applying alphas for HDB...")

    # -------------------------------------------------------
    # Compute polarity variables
    # -------------------------------------------------------
    df['title_polarity']   = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # -------------------------------------------------------
    # Alpha 1: Momentum Confirmation with Sentiment & Volume
    # -------------------------------------------------------
    # Rationale: Momentum is more reliable when accompanied by 
    # elevated volume and positive news (content sentiment).
    df['alpha_1'] = (
        df['close_pct_1D']
        * (1.0 + 0.5 * df['content_polarity'])
        * np.log1p(df['volume'] / (df['volume_mean_30'] + 1e-8))
    )

    # -------------------------------------------------------
    # Alpha 2: Mean Reversion on High Volume + Negative Sentiment
    # -------------------------------------------------------
    # Rationale: A sharp price move on abnormally high volume 
    # combined with negative content sentiment signals 
    # overreaction, anticipating a reversal.
    df['alpha_2'] = np.where(
        (df['volume'] > 1.5 * df['volume_mean_30']) & (df['content_polarity'] < 0),
        -df['close_pct_1D'],
        0.0
    )

    # -------------------------------------------------------
    # Alpha 3: Volatility-Adjusted Trend with Title Sentiment
    # -------------------------------------------------------
    # Rationale: Trend strength per unit risk (Sharpe-like) 
    # is amplified when headline sentiment is positive.
    df['alpha_3'] = (
        df['close_pct_1D'] / (df['close_std_5'] + 1e-8)
        * (1.0 + 0.5 * df['title_polarity'])
    )

    # -------------------------------------------------------
    # Alpha 4: Intraday Pressure with Volume & Sentiment
    # -------------------------------------------------------
    # Rationale: The relative position of close vs. open within 
    # the day, weighted by volume, reveals aggressive buying/selling.
    # Content sentiment confirms the directional bias.
    df['alpha_4'] = (
        (df['close'] - df['open']) / (df['high'] - df['low'] + 1e-8)
        * np.log1p(df['volume'])
        * (1.0 + df['content_polarity'])
    )

    # -------------------------------------------------------
    # Alpha 5: Sentiment Disagreement & Momentum Amplification
    # -------------------------------------------------------
    # Rationale: When title and content sentiments disagree,
    # the market may be more uncertain; momentum signals are 
    # given extra weight in such regimes.
    df['disagreement'] = np.abs(df['title_polarity'] - df['content_polarity'])
    df['alpha_5'] = (
        df['close_pct_1D']
        * (1.0 + 0.5 * df['disagreement'])
        * np.log1p(df['volume'] / (df['volume_mean_30'] + 1e-8))
    )
    # Clean up intermediate column
    df.drop(columns=['disagreement'], inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for HDB completed.")
    return df


def apply_alphas_KLB(df):
    df = df.copy()
    print("Applying alphas for KLB...")

    # -----------------------------------------------------------------------------
    # Compute derived sentiment features (polarities)
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']

    # Compute volume ratio (simple measure of breakout intensity)
    volume_ratio = df['volume'] / (df['volume_mean_30'] + 1e-8)

    # Compute 5‑day simple moving average of close for mean‑reversion signal
    close_5_ma = df['close'].rolling(5, min_periods=1).mean()

    # -----------------------------------------------------------------------------
    # Alpha 1 – News‑Confirmed Momentum
    #   Base: one‑day close return. Amplify if content sentiment is positive,
    #   attenuate if negative. Add a minor additive adjustment from title sentiment.
    df['alpha_1'] = df['close_pct_1D'] * (1 + 0.5 * content_polarity) + 0.1 * title_polarity

    # Alpha 2 – Volume Breakout with Sentiment Filter
    #   Multiply one‑day close return by the volume surge ratio.
    #   Title sentiment acts as a directional multiplier (e.g., positive title → stronger signal).
    df['alpha_2'] = volume_ratio * df['close_pct_1D'] * (1 + 0.5 * title_polarity)

    # Alpha 3 – Volatility‑Adjusted Mean Reversion with Sentiment
    #   Measure how far current close is from its 5‑day moving average, scaled by 5‑day close std.
    #   Negative sign ⇒ expect reversal (over‑extended positions revert).
    #   Content sentiment adjusts the magnitude of the trade.
    df['alpha_3'] = - (df['close'] - close_5_ma) / (df['close_std_5'] + 1e-8) * (1 + 0.3 * content_polarity)

    # Alpha 4 – Sentiment Disagreement
    #   When title and content sentiments diverge, uncertainty rises.
    #   Use the signed difference (title – content) multiplied by return and volume.
    #   Positive difference with positive return → continuation signal weighted by volume.
    disagreement = title_polarity - content_polarity
    df['alpha_4'] = disagreement * df['close_pct_1D'] * volume_ratio

    # Alpha 5 – Volatility‑Adjusted Trend with Sentiment Boost
    #   Two‑day return normalized by 5‑day close volatility (like a Sharpe ratio).
    #   Higher values indicate strong trend relative to recent noise.
    #   Content sentiment amplifies or damps the trend signal.
    df['alpha_5'] = df['close_pct_2D'] / (df['close_std_5'] + 1e-8) * (1 + 0.5 * content_polarity)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for KLB completed.")
    return df


def apply_alphas_LPB(df):
    df = df.copy()
    print("Applying alphas for LPB...")

    # Compute polarities
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # Small constant for numerical stability
    eps = 1e-8

    # 1. Momentum Confirmation (alpha_1)
    # Combine daily return with volume expansion and positive content sentiment.
    # Formula: close_pct_1D * (volume / volume_mean_30) * (1 + 0.5 * content_polarity)
    df['alpha_1'] = (
        df['close_pct_1D'] *
        (df['volume'] / df['volume_mean_30']) *
        (1 + 0.5 * df['content_polarity'])
    )

    # 2. Mean Reversion (alpha_2)
    # Contrarian signal: go against the 2-day return, with volume confirmation and title sentiment.
    # Formula: -close_pct_2D * (volume / volume_ewm_10) * (1 + 0.5 * title_polarity)
    df['alpha_2'] = (
        -df['close_pct_2D'] *
        (df['volume'] / df['volume_ewm_10']) *
        (1 + 0.5 * df['title_polarity'])
    )

    # 3. Volume Breakout (alpha_3)
    # Capture excessive volume combined with price direction and title sentiment.
    # Formula: (volume / volume_mean_30 - 1) * sign(close_pct_1D) * (1 + 0.5 * title_polarity)
    df['alpha_3'] = (
        (df['volume'] / df['volume_mean_30'] - 1) *
        np.sign(df['close_pct_1D']) *
        (1 + 0.5 * df['title_polarity'])
    )

    # 4. Volatility-Adjusted Trend (alpha_4)
    # Scale daily return by recent volatility, add volume and content sentiment.
    # Formula: (close_pct_1D / (close_std_5 + eps)) * (volume / volume_ewm_10) * (1 + 0.5 * content_polarity)
    df['alpha_4'] = (
        (df['close_pct_1D'] / (df['close_std_5'] + eps)) *
        (df['volume'] / df['volume_ewm_10']) *
        (1 + 0.5 * df['content_polarity'])
    )

    # 5. Sentiment Disagreement (alpha_5)
    # Use the divergence between content and title polarity as a directional modifier on daily returns.
    # Formula: close_pct_1D * (content_polarity - title_polarity)
    df['alpha_5'] = df['close_pct_1D'] * (df['content_polarity'] - df['title_polarity'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for LPB completed.")
    return df


def apply_alphas_MBB(df):
    df = df.copy()
    print("Applying alphas for MBB...")

    # Compute sentiment polarity variables
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # -------------------------------------------------------------------
    # Alpha 1: Momentum Confirmation with Sentiment Amplification
    # Intuition: Base momentum (1-day close return) is adjusted by news sentiment.
    # Positive news (content_polarity=+1) amplifies the trend by 50%,
    # negative news dampens it by 50%. Neutral sentiment leaves it unchanged.
    # This captures the idea that news confirms the price move.
    # -------------------------------------------------------------------
    df['alpha_1'] = df['close_pct_1D'] * (1 + 0.5 * content_polarity)

    # -------------------------------------------------------------------
    # Alpha 2: Mean Reversion on Volume Surge with Sentiment Filter
    # Intuition: When price drops (-close_pct_2D) and volume is elevated relative to its
    # 30-day average, a reversion is more likely. The signal is multiplied by
    # a sentiment factor (1 + 0.5*title_polarity) to increase confidence when title
    # sentiment is positive. This combines mean reversion with volume confirmation.
    # -------------------------------------------------------------------
    volume_ratio = df['volume_ewm_10'] / df['volume_mean_30']
    df['alpha_2'] = (-df['close_pct_2D']) * volume_ratio * (1 + 0.5 * title_polarity)

    # -------------------------------------------------------------------
    # Alpha 3: Volatility‑Adjusted Trend with Sentiment Boost
    # Intuition: The 1-day return scaled by its recent 5-day volatility gives a
    # risk‑adjusted momentum signal. High volatility reduces the signal, low
    # volatility enhances it. Adding title sentiment as a multiplicative term
    # amplifies or dampens the trend based on news tone.
    # -------------------------------------------------------------------
    eps = 1e-8
    df['alpha_3'] = (df['close_pct_1D'] / (df['close_std_5'] + eps)) * (1 + 0.5 * title_polarity)

    # -------------------------------------------------------------------
    # Alpha 4: Volume Breakout with Price Direction and Sentiment
    # Intuition: When recent volume (10-day EWM) is significantly above its
    # 20-day EWM (volume expansion), and the price moves in the same direction,
    # the trend is more reliable. The product of volume breakout (ratio-1) and
    # 1-day return is further adjusted by content sentiment polarity.
    # -------------------------------------------------------------------
    volume_breakout = df['volume_ewm_10'] / df['volume_ewm_20'] - 1
    df['alpha_4'] = volume_breakout * df['close_pct_1D'] * (1 + 0.5 * content_polarity)

    # -------------------------------------------------------------------
    # Alpha 5: Sentiment Disagreement with Volatility Contraction
    # Intuition: Disagreement between title and content sentiment (title_polarity minus
    # content_polarity) can signal uncertainty, often preceding reversals.
    # This is combined with a volatility contraction indicator (short-term vol /
    # long-term vol). When both disagreement is high and vol is contracting,
    # the price trend may be exhausted. The sign is given by the 1-day return.
    # -------------------------------------------------------------------
    vol_contraction = df['avg_price_std_5'] / (df['avg_price_std_30'] + eps)
    disagreement = title_polarity - content_polarity
    df['alpha_5'] = disagreement * vol_contraction * df['close_pct_1D']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for MBB completed.")
    return df


def apply_alphas_MSB(df):
    df = df.copy()
    print("Applying alphas for MSB...")

    # 1. Derive sentiment polarities
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['title_polarity']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']
    df['combined_polarity'] = df['content_polarity'] + df['title_polarity']       # range: -2..2

    # 2. Compute additional rolling features (needed for some alphas)
    df['close_ma5'] = df['close'].rolling(5).mean()        # 5-day moving average of close
    df['volume_ratio_ewm10'] = df['volume'] / (df['volume_ewm_10'] + 1e-8)
    df['volume_ratio_mean30'] = df['volume'] / (df['volume_mean_30'] + 1e-8)

    # ----------------------------------------------------------------------
    # Alpha 1: Momentum Confirmation
    # ----------------------------------------------------------------------
    # Interpretability: Boosts the recent price momentum when sentiment aligns with the
    # direction. Combining 1‑day and 2‑day returns gives a smoother trend estimate,
    # and the sentiment multiplier amplifies the signal when the news supports the move.
    df['alpha_1'] = (df['close_pct_1D'] + 0.5 * df['close_pct_2D']) * \
                    (1.0 + 0.5 * df['combined_polarity'])

    # ----------------------------------------------------------------------
    # Alpha 2: Mean Reversion with Volume Contraction
    # ----------------------------------------------------------------------
    # Interpretability: Captures mean‑reversion opportunities after a price drop when
    # trading volume is unusually low, indicating a lack of conviction in the move.
    # The sentiment term gently adjusts the strength (positive sentiment→stronger bounce).
    vol_contraction = np.maximum(0.0, 1.0 - df['volume_ratio_mean30'])  # high when volume is low
    reversion_base = -df['close_pct_1D'] * vol_contraction
    sentiment_boost = np.clip(1.0 + 0.2 * df['combined_polarity'], 0.0, 2.0)
    df['alpha_2'] = reversion_base * sentiment_boost

    # ----------------------------------------------------------------------
    # Alpha 3: Volume Breakout with Trend
    # ----------------------------------------------------------------------
    # Interpretability: Identifies price trends confirmed by a volume surge (breakout).
    # When price is above its 5‑day moving average and volume is elevated relative to
    # its exponential moving average, the signal is positive. Sentiment acts as a
    # confidence multiplier (positive news → stronger continuation).
    breakout_condition = (df['close'] > df['close_ma5']).astype(float)
    volume_breakout = df['volume_ratio_ewm10'] * breakout_condition
    sentiment_mult = np.maximum(0.0, 1.0 + 0.5 * df['combined_polarity'])
    df['alpha_3'] = volume_breakout * sentiment_mult

    # ----------------------------------------------------------------------
    # Alpha 4: Volatility‑Adjusted Reversal
    # ----------------------------------------------------------------------
    # Interpretability: Scales the recent price change by short‑term volatility to
    # detect extreme moves that are likely to reverse. A large negative return relative
    # to volatility gives a strong positive reversal signal. Sentiment again modulates
    # the magnitude (negative sentiment weakens the reversal expectation).
    vol_scaled_return = -df['close_pct_1D'] / (df['close_std_5'] + 1e-8)
    sentiment_boost2 = np.clip(1.0 + 0.3 * df['combined_polarity'], 0.0, 2.0)
    df['alpha_4'] = vol_scaled_return * sentiment_boost2

    # ----------------------------------------------------------------------
    # Alpha 5: Sentiment Disagreement and Liquidity
    # ----------------------------------------------------------------------
    # Interpretability: Measures divergence between title and content sentiment,
    # multiplied by relative volume. Disagreement (one positive, one negative)
    # combined with high volume signals uncertainty or conflicting information,
    # often preceding a price reversal or consolidation. The sign of the difference
    # indicates which sentiment dominates.
    disagreement = df['title_polarity'] - df['content_polarity']        # positive → title more bullish
    liquidity_factor = df['volume_ratio_mean30']
    df['alpha_5'] = disagreement * liquidity_factor

    # ----------------------------------------------------------------------
    # Cleanup: Drop temporary intermediate columns (optional)
    # ----------------------------------------------------------------------
    df.drop(columns=['close_ma5', 'volume_ratio_ewm10', 'volume_ratio_mean30',
                     'content_polarity', 'title_polarity', 'combined_polarity'],
            inplace=True, errors='ignore')
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for MSB completed.")
    return df


def apply_alphas_NAB(df):
    df = df.copy()
    print("Applying alphas for NAB...")

    # ============================================================
    # 1. Pre-computed derived sentiment variables
    # ============================================================
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # ============================================================
    # 2. Additional features needed for the alphas
    # ============================================================
    # Volume ratio (current volume vs. 20-period exponentially weighted average)
    volume_ema_20 = df['volume_ewm_20']
    volume_ratio = df['volume'] / (volume_ema_20 + 1e-8)

    # Volatility contraction: 1 - (short-term std / long-term std)
    vol_contraction = 1 - df['close_std_5'] / (df['avg_price_std_30'] + 1e-8)
    vol_contraction = np.clip(vol_contraction, 0, 1)  # ensure between 0 and 1

    # Volume Z-score (standardized deviation from 30-day mean)
    volume_zscore = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-8)
    volume_zscore = np.clip(volume_zscore, -3, 3)  # clip extreme values

    # 5-period simple moving average of close price (using expanding window for first 4 days)
    close_ma5 = df['close'].rolling(window=5, min_periods=1).mean()

    # ============================================================
    # 3. Alpha 1 – Sentiment-Confirmed Momentum with Volume Filter
    #    Intuition: Short-term price return is more reliable when accompanied by
    #    matching content sentiment and above-average volume. Positive returns with
    #    positive sentiment and high volume are strong buy signals; the reverse applies
    #    for sell signals. Low volume dampens the signal.
    # ============================================================
    df['alpha_1'] = (
        df['close_pct_1D'] *
        (1 + 0.5 * df['content_polarity']) *
        np.clip(volume_ratio, 0.5, 2.0)          # volume factor capped between 0.5 and 2.0
    )

    # ============================================================
    # 4. Alpha 2 – Mean Reversion on Volatility Contraction with Sentiment Alignment
    #    Intuition: After a large two-day move, if short-term volatility has contracted
    #    relative to long-term volatility, the market is likely to reverse.
    #    The signal is amplified when the content sentiment agrees with the expected
    #    reversal direction (e.g., negative sentiment after a decline suggests oversold).
    # ============================================================
    df['alpha_2'] = (
        -df['close_pct_2D'] *                                    # negative of 2-day return (mean reversion)
        (1 - 0.5 * df['content_polarity']) *                    # boost when sentiment is negative (oversold)
        vol_contraction                                          # volatility contraction factor (0..1)
    )

    # ============================================================
    # 5. Alpha 3 – Volume Breakout with Price Direction and Sentiment Amplification
    #    Intuition: A sudden surge in volume (high Z-score) in the direction of
    #    the most recent one‑day price change is a strong breakout signal.
    #    The signal is scaled by content sentiment to confirm or dampen the conviction.
    # ============================================================
    df['alpha_3'] = (
        np.sign(df['close_pct_1D'] + 1e-8) *                    # direction of last day's return
        volume_zscore *                                          # standardized volume deviation
        (1 + 0.5 * df['content_polarity'])                      # sentiment multiplier
    )

    # ============================================================
    # 6. Alpha 4 – Volatility-Adjusted Trend with Title Sentiment Regime
    #    Intuition: The deviation of current price from its 5‑day moving average,
    #    normalized by the short‑term volatility, yields a signal of trend strength
    #    (like a Z‑score). Title sentiment acts as a regime filter: when title
    #    sentiment is positive, we follow the trend more aggressively; when negative,
    #    we fade the trend.
    # ============================================================
    price_deviation = (df['close'] - close_ma5) / (df['close_std_5'] + 1e-8)  # # of std from MA
    df['alpha_4'] = (
        price_deviation *
        (1 + 0.5 * df['title_polarity'])                         # title sentiment multiplier
    )

    # ============================================================
    # 7. Alpha 5 – Sentiment Disagreement Reversal with Volume Confirmation
    #    Intuition: When title and content sentiments are opposite (disagreement),
    #    the market may be confused and the last price move is likely to reverse.
    #    The reversal trade is amplified if the current volume is above its 20‑period
    #    exponential average, indicating conviction.
    # ============================================================
    disagreement = -df['title_polarity'] * df['content_polarity']   # +1 when opposite, 0 otherwise
    volume_factor = np.clip(volume_ratio, 0.5, 2.0)                # volume multiplier
    df['alpha_5'] = (
        disagreement *                                               # active only on disagreement days
        (-df['close_pct_1D']) *                                     # fade the last move
        volume_factor                                                # volume confirmation
    )

    # ============================================================
    # Feature Engineering Recommendations (to be applied after alpha calculation)
    # ============================================================
    # 1. Time-series z-score normalization: For each alpha separately, compute
    #    rolling mean and standard deviation (e.g., using a 60-day window) and
    #    convert to z-scores. This makes alphas stationary and comparable over time.
    #
    # 2. Cross-sectional ranking: If multiple stocks are present, rank the alpha
    #    values each day (or assign percentiles) to eliminate scale differences
    #    across stocks.
    #
    # 3. Winsorization (clipping): Clip extreme values at, e.g., ±3 standard
    #    deviations (or at 1st and 99th percentiles) to mitigate outlier impact.
    #
    # 4. Handling NaNs: Rolling calculations may produce NaNs at the beginning of
    #    the series. These should be filled with 0 (neutral signal) or forward-filled.
    #
    # 5. Handling missing sentiment: Sentiment variables are already 0 where no
    #    news is present. No further action is needed, but if new missing values
    #    appear, replace them with 0 before computing polarity.
    #
    # 6. Optional scaling: After z‑score normalization, the alphas are naturally
    #    scaled to have mean ~0 and std ~1. For portfolio construction, you may
    #    additionally scale to a specific volatility target or apply a linear
    #    transformation to fit a desired range (e.g., [-1, 1]).
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for NAB completed.")
    return df


def apply_alphas_OCB(df):
    df = df.copy()
    print("Applying alphas for OCB...")
    # Calculate derived sentiment polarity variables
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']  # values: -1, 0, 1
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']        # values: -1, 0, 1

    # ==============================
    # Alpha 1: Momentum Confirmation with Sentiment Boost
    # ==============================
    # Basic 1-day return multiplied by a sentiment amplification factor.
    # When title sentiment is positive (1), the signal is amplified by 50%.
    # When negative (-1), the signal is reduced by 50%.
    # When neutral (0), no adjustment.
    df['alpha_1'] = df['close_pct_1D'] * (1 + 0.5 * title_polarity)

    # ==============================
    # Alpha 2: Mean Reversion on Low Volume Days
    # ==============================
    # Captures potential reversals when volume dries up.
    # On days volume is below its 30-day average, we expect price moves to reverse.
    # Signal = -1-day return when volume is low, else 0.
    df['alpha_2'] = np.where(df['volume'] < df['volume_mean_30'],
                             -df['close_pct_1D'],
                             0.0)

    # ==============================
    # Alpha 3: Volatility-Adjusted Trend with Sentiment
    # ==============================
    # Risk-adjusted 2-day momentum (return / volatility) plus a sentiment bias.
    # High volatility dampens the trend signal; low volatility amplifies it.
    # Content sentiment adds or subtracts a small constant offset.
    eps = 1e-8
    df['alpha_3'] = df['close_pct_2D'] / (df['close_std_5'] + eps) + 0.2 * content_polarity

    # ==============================
    # Alpha 4: Volume Breakout Confirmed by Sentiment
    # ==============================
    # Identifies volume surges (above 1.5x 20-day EWM average) and uses price direction.
    # The sentiment (content) adjusts the magnitude: positive sentiment exaggerates,
    # negative sentiment flips the direction (contrarian if sentiment negative).
    df['alpha_4'] = np.where(df['volume'] > 1.5 * df['volume_ewm_20'],
                             df['close_pct_1D'] * (1 + content_polarity),
                             0.0)

    # ==============================
    # Alpha 5: Sentiment Disagreement / Agreement
    # ==============================
    # When title and content sentiment point in the same direction (including both neutral),
    # we follow the recent price trend. When they disagree, we bet on a reversal.
    # Neutral sentiment (0) is treated as a sign of agreement in this binary framework.
    df['alpha_5'] = np.where(np.sign(title_polarity) == np.sign(content_polarity),
                             df['close_pct_1D'],
                             -df['close_pct_1D'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for OCB completed.")
    return df


def apply_alphas_PGB(df):
    df = df.copy()
    print("Applying alphas for PGB...")

    # Assuming df is the input DataFrame with the given columns

    # Compute derived sentiment variables
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # To avoid division by zero in later formulas
    EPS = 1e-8

    # Rolling mean of close (5-day, expanding at start)
    df['close_ma_5'] = df['close'].rolling(5, min_periods=1).mean()

    # --- Alpha 1: Volume-Confirmed Momentum ---
    # Signal: close return scaled by volume relative to 30-day average, adjusted by sentiment
    df['alpha_1'] = (
        df['close_pct_1D'] *
        (df['volume'] / (df['volume_mean_30'] + EPS)) *
        (1 - 0.5 * content_polarity)
    )

    # --- Alpha 2: Volatility-Adjusted Mean Reversion ---
    # Deviation from 5-day moving average, normalized by 5-day close std, with sign reversed
    deviation = (df['close'] - df['close_ma_5']) / (df['close_std_5'] + EPS)
    df['alpha_2'] = -deviation * (1 - 0.3 * content_polarity)

    # --- Alpha 3: Risk-Adjusted Return ---
    # Return per unit of recent volatility (5-day avg price std), with sentiment adjustment
    df['alpha_3'] = (
        df['close_pct_1D'] / (df['avg_price_std_5'] + EPS) *
        (1 - 0.2 * content_polarity)
    )

    # --- Alpha 4: Volume Divergence ---
    # Low volume on price moves indicates weak conviction
    vol_ratio = df['volume'] / (df['volume_ewm_10'] + EPS)
    df['alpha_4'] = (
        df['close_pct_1D'] * (vol_ratio - 1) *
        (1 - 0.2 * content_polarity)
    )

    # --- Alpha 5: Sentiment-Triggered Reversal ---
    # When negative news appears, expect reversal; otherwise follow volume-confirmed momentum
    base_signal = df['close_pct_1D'] * (df['volume'] / (df['volume_mean_30'] + EPS))
    df['alpha_5'] = np.where(
        content_polarity == -1,
        -base_signal,   # reverse signal on negative news
        base_signal
    )

    # Drop temporary columns if desired
    df = df.drop(columns=['close_ma_5'])

    # ------------------------------------------------------------
    # Recommended Preprocessing Steps (to be applied after alphas are generated)
    # ------------------------------------------------------------
    # 1. Handle NaNs from rolling calculations (e.g., first few rows of alpha_2 may be NaN if min_periods=1 is not used).
    #    - Forward-fill or drop rows with NaNs depending on context.
    # 2. Time-series z-score normalization: (alpha - rolling mean) / rolling std to make signals stationary.
    #    - Use a window of, say, 20 days or expanding window.
    # 3. Winsorization / clipping: cap extreme values at, e.g., 3 standard deviations from the mean to reduce outlier impact.
    # 4. For cross-sectional analysis (multiple stocks), rank the alphas across stocks each day.
    #    - Here, with only one stock, cross-sectional ranking is not applicable; instead rely on time-series normalization.
    # 5. Missing sentiment values: sentiment columns are already discrete with zeros; no special handling needed.
    # 6. Optional scaling: multiply by a constant to set a target volatility or position size.
    # 
    # These steps improve numerical stability, reduce look-ahead bias, and make the signals more robust.
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for PGB completed.")
    return df


def apply_alphas_SGB(df):
    df = df.copy()
    print("Applying alphas for SGB...")

    # Derive polarity features
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # --- Alpha 1: Momentum with Volume Confirmation and Sentiment Boost ---
    # Intuition: A price move that is accompanied by unusually high volume is more likely to persist.
    # Sentiment amplifies or dampens the signal based on news direction.
    vol_ratio_1 = df['volume'] / (df['volume_ewm_10'] + 1e-8)
    vol_ratio_1 = np.clip(vol_ratio_1, 0, 10)  # cap extreme values
    df['alpha_1'] = df['close_pct_1D'] * vol_ratio_1 * (1 + 0.5 * content_polarity)
    df['alpha_1'] = df['alpha_1'].clip(-10, 10)

    # --- Alpha 2: Mean Reversion with Volatility and Sentiment ---
    # Intuition: Large price moves in a high‑volatility environment relative to the longer‑term average
    # often reverse. Negative sentiment strengthens the reversal expectation.
    vol_ratio_2 = df['close_std_5'] / (df['avg_price_std_30'] + 1e-8)
    df['alpha_2'] = -df['close_pct_1D'] * vol_ratio_2 * (1 + 0.5 * content_polarity)
    df['alpha_2'] = df['alpha_2'].clip(-10, 10)

    # --- Alpha 3: Volume Breakout with Price and Sentiment Adjustment ---
    # Intuition: A volume breakout indicates fresh interest. The price change direction is the primary
    # signal, and title sentiment adds a small directional tweak.
    vol_ratio_3 = df['volume'] / (df['volume_ewm_10'] + 1e-8)
    vol_ratio_3 = np.clip(vol_ratio_3, 0, 10)
    df['alpha_3'] = vol_ratio_3 * df['close_pct_1D'] + 0.1 * title_polarity
    df['alpha_3'] = df['alpha_3'].clip(-10, 10)

    # --- Alpha 4: Volatility‑Adjusted Trend with Title Sentiment ---
    # Intuition: Normalize raw returns by recent volatility to get a risk‑adjusted trend measure.
    # Title sentiment acts as a multiplier: positive sentiment reinforces the trend, negative reverses it.
    df['alpha_4'] = (df['close_pct_1D'] / (df['close_std_5'] + 1e-8)) * (1 + 0.5 * title_polarity)
    df['alpha_4'] = df['alpha_4'].clip(-10, 10)

    # --- Alpha 5: Sentiment‑Price Alignment with Volatility Scaling ---
    # Intuition: When price move and news sentiment are aligned (both positive or both negative) the signal
    # is stronger. Misalignment indicates noise. Volatility scaling gives more importance to uncertain periods.
    alignment = df['close_pct_1D'] * ((content_polarity + title_polarity) / 2)
    df['alpha_5'] = alignment * (1 + df['close_std_5'])
    # No explicit clipping needed because alignment is bounded by small values.
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SGB completed.")
    return df


def apply_alphas_SHB(df):
    df = df.copy()
    print("Applying alphas for SHB...")

    # --- Derived sentiment polarity variables ---
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['sentiment_avg'] = (df['title_polarity'] + df['content_polarity']) / 2.0  # average polarity, in [-1,0,1]

    # --- Alpha 1: Volatility‑Adjusted Momentum with Sentiment Confirmation ---
    # Combines short‑term price change, volatility scaling, and sentiment as a confidence multiplier.
    # When sentiment is negative, the confidence is reduced (or reversed if strong enough).
    df['alpha_1'] = (
        df['close_pct_1D'] /
        (df['close_std_5'] + 1e-12) *
        (1.0 + 0.5 * df['sentiment_avg'])
    )

    # --- Alpha 2: Mean Reversion with Volume and Sentiment Filter ---
    # Identifies overextended prices (deviation from 5‑day moving average) and uses volume
    # as a conviction filter. Sentiment amplifies the mean‑reversion trade when negative
    # (news often signals climax).
    df['close_ma5'] = df['close'].rolling(5, min_periods=1).mean()
    df['price_dev'] = (df['close'] - df['close_ma5']) / (df['close_std_5'] + 1e-12)
    df['volume_ratio'] = df['volume_ewm_10'] / (df['volume_mean_30'] + 1e-12)
    # Negative sign: when price is below ma5 (negative dev) we expect upward reversion -> positive alpha
    df['alpha_2'] = - df['price_dev'] * df['volume_ratio'] * (1.0 + 0.5 * df['sentiment_avg'])

    # --- Alpha 3: Volume Breakout with Price Trend ---
    # Captures explosive moves when volume surges relative to its exponential average,
    # confirmed by the direction of the price change. News sentiment adjusts the strength.
    df['volume_surge'] = df['volume'] / (df['volume_ewm_10'] + 1e-12)
    df['alpha_3'] = (
        df['volume_surge'] *
        np.sign(df['close_pct_1D']) *
        np.sqrt(np.abs(df['close_pct_1D']) + 1e-12) *   # square root to dampen extreme returns
        (1.0 + 0.5 * df['sentiment_avg'])
    )

    # --- Alpha 4: Volatility Contraction / Expansion with Price Direction ---
    # Measures whether short‑term volatility is expanding or contracting relative to
    # long‑term volatility. A rising ratio combined with a positive price change
    # reinforces an uptrend; a falling ratio with negative price change signals a downtrend.
    df['vol_ratio'] = df['close_std_5'] / (df['avg_price_std_30'] + 1e-12)
    df['vol_change'] = df['vol_ratio'] - df['vol_ratio'].shift(1)
    df['alpha_4'] = (
        df['vol_change'] *
        np.sign(df['close_pct_1D']) *
        (1.0 + 0.5 * df['sentiment_avg'])
    )

    # --- Alpha 5: Sentiment‑Driven Reversal Signal ---
    # Uses discrete news sentiment to trigger contrarian bets. When negative sentiment
    # appears, the factor goes against the most recent one‑day move (expecting a snap‑back).
    # When sentiment is neutral, it remains flat to avoid noise.
    df['alpha_5'] = np.where(
        df['sentiment_avg'] < 0,
        - np.sign(df['close_pct_1D']) * np.abs(df['close_pct_1D']),  # reverse the move
        0.0
    )

    # --- Clean up intermediate columns (optional) ---
    df.drop(['title_polarity','content_polarity','sentiment_avg','close_ma5','price_dev',
             'volume_ratio','volume_surge','vol_ratio','vol_change'], axis=1, inplace=True)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SHB completed.")
    return df


def apply_alphas_SSB(df):
    df = df.copy()
    print("Applying alphas for SSB...")

    # ============================================================
    # Compute sentiment polarity features (already in df, but ensure)
    # ============================================================
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity   = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # ============================================================
    # Predefined constants for numerical stability
    # ============================================================
    EPS = 1e-8

    # ============================================================
    # Alpha 1: Momentum with Volume Confirmation
    # Intuition: Recent one‑day return is more meaningful when
    # accompanied by above‑average volume. Positive/negative news
    # sentiment further amplifies or dampens the signal.
    # ============================================================
    volume_ratio_1 = df['volume'] / df['volume_mean_30']
    sentiment_mult_1 = 1 + 0.5 * content_polarity
    df['alpha_1'] = df['close_pct_1D'] * volume_ratio_1 * sentiment_mult_1

    # ============================================================
    # Alpha 2: Volatility Contraction Mean Reversion
    # Intuition: When short‑term volatility contracts relative to
    # its longer‑term average, the market may be coiling for a
    # reversal. The sign of the recent price change provides the
    # direction, and title sentiment tilts the conviction.
    # ============================================================
    vol_ratio_2 = df['avg_price_std_5'] / (df['avg_price_std_30'] + EPS)
    sentiment_mult_2 = 1 + 0.3 * title_polarity
    df['alpha_2'] = -df['close_pct_1D'] * vol_ratio_2 * sentiment_mult_2

    # ============================================================
    # Alpha 3: Volume Breakout with Sentiment Filter
    # Intuition: A large positive deviation of volume from its mean,
    # combined with the direction of the price move, signals
    # conviction. Content sentiment acts as a directional bias.
    # ============================================================
    volume_dev_3 = df['volume'] / df['volume_mean_30'] - 1
    price_sign_3 = np.sign(df['close_pct_1D'] + EPS)
    sentiment_mult_3 = 1 + 0.5 * content_polarity
    df['alpha_3'] = volume_dev_3 * price_sign_3 * sentiment_mult_3

    # ============================================================
    # Alpha 4: Sharpe‑like Trend with Sentiment Bias
    # Intuition: A risk‑adjusted measure of the two‑day return –
    # the higher the return per unit of short‑term volatility, the
    # stronger the trend. Title sentiment adds a penalty or bonus.
    # ============================================================
    trend_4 = df['close_pct_2D'] / (df['close_std_5'] + EPS)
    sentiment_mult_4 = 1 + 0.5 * title_polarity
    df['alpha_4'] = trend_4 * sentiment_mult_4

    # ============================================================
    # Alpha 5: Sentiment Disagreement & Price Action
    # Intuition: When title and content sentiment agree (both
    # positive or both negative), the consensus reinforces the
    # price move. Disagreement suggests noise and reduces
    # directional confidence.
    # ============================================================
    sentiment_agreement = content_polarity * title_polarity
    price_sign_5 = np.sign(df['close_pct_1D'] + EPS)
    df['alpha_5'] = sentiment_agreement * price_sign_5

    # ============================================================
    # Preprocessing Recommendations (to be applied after generation)
    # ============================================================
    # 1. Forward‑fill any NaN values (e.g., first few rolling calculations)
    #    df.fillna(method='ffill', inplace=True)
    #
    # 2. Winsorize extreme values (clip to 1st and 99th percentiles)
    #    for col in ['alpha_1','alpha_2','alpha_3','alpha_4','alpha_5']:
    #        q_low = df[col].quantile(0.01)
    #        q_high = df[col].quantile(0.99)
    #        df[col] = df[col].clip(q_low, q_high)
    #
    # 3. Time‑series z‑score normalization (mean=0, std=1)
    #    for col in ['alpha_1','alpha_2','alpha_3','alpha_4','alpha_5']:
    #        mean = df[col].mean()
    #        std = df[col].std()
    #        df[col] = (df[col] - mean) / (std + EPS)
    #
    # 4. For multi‑stock portfolios, cross‑sectional ranking (rank across stocks)
    #    can be used instead of or in addition to time‑series normalization.
    #
    # 5. Missing sentiment values (i.e., days with no news) are encoded as zero
    #    polarity; no special handling is required.
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for SSB completed.")
    return df


def apply_alphas_STB(df):
    df = df.copy()
    print("Applying alphas for STB...")

    # ============================================================
    # Derived sentiment polarity features
    # ============================================================
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['title_polarity']   = df['title_sent_pos_disc']   + df['title_sent_neg_disc']

    EPS = 1e-8  # small constant to avoid division by zero

    # ============================================================
    # Alpha 1: Momentum Confirmation with Sentiment
    #   - Uses recent 1-day return scaled by title sentiment.
    #   - Intuition: positive sentiment amplifies positive returns,
    #     negative sentiment dampens or reverses them.
    # ============================================================
    df['alpha_1'] = df['close_pct_1D'] * (1 + 0.5 * df['title_polarity'])

    # ============================================================
    # Alpha 2: Volatility-Adjusted Mean Reversion
    #   - Uses 2-day return divided by 5-day close volatility.
    #   - Negative sign makes it contrarian: high volatility with
    #     large move suggests reversal.
    #   - Content sentiment adjusts the strength.
    # ============================================================
    df['alpha_2'] = - (df['close_pct_2D'] / (df['close_std_5'] + EPS)) * (1 + 0.5 * df['content_polarity'])

    # ============================================================
    # Alpha 3: Volume Breakout Confirmed by Price & Sentiment
    #   - Volume z-score (EWM 10 vs mean 30) multiplied by 1-day return.
    #   - High volume + price move in same direction → breakout.
    #   - Title sentiment acts as confidence multiplier.
    # ============================================================
    volume_z = (df['volume_ewm_10'] - df['volume_mean_30']) / (df['volume_std_30'] + EPS)
    df['alpha_3'] = volume_z * df['close_pct_1D'] * (1 + 0.5 * df['title_polarity'])

    # ============================================================
    # Alpha 4: Risk-Adjusted Trend with Sentiment Filter
    #   - 2-day return scaled by 5-day price std (Sharpe-like ratio).
    #   - Content sentiment smooths the trend signal.
    #   - Captures smooth, high-quality trends.
    # ============================================================
    df['alpha_4'] = (df['close_pct_2D'] / (df['close_std_5'] + EPS)) * (1 + 0.5 * df['content_polarity'])

    # ============================================================
    # Alpha 5: Sentiment Disagreement Contrarian
    #   - When title and content sentiment are opposite (1 vs -1),
    #     the signal reverses the 1-day return (mean reversion).
    #   - Otherwise, follows momentum.
    #   - Captures confusion/disagreement in news.
    # ============================================================
    # Define disagreement: one positive and the other negative
    disagreement_mask = ((df['title_polarity'] == 1) & (df['content_polarity'] == -1)) | \
                        ((df['title_polarity'] == -1) & (df['content_polarity'] == 1))
    multiplier = np.where(disagreement_mask, -1, 1)
    df['alpha_5'] = df['close_pct_1D'] * multiplier
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for STB completed.")
    return df


def apply_alphas_TCB(df):
    df = df.copy()
    print("Applying alphas for TCB...")

    # ---- Derived sentiment polarity ----
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # ---- Alpha 1: Momentum Confirmation (Trend + Volume + Sentiment) ----
    # Amplify price momentum when volume is high and news content is positive.
    df['alpha_1'] = (
        df['close_pct_1D'] * 
        (df['volume'] / df['volume_mean_30']) * 
        (1 + 0.5 * df['content_polarity'])
    )

    # ---- Alpha 2: Mean Reversion with Sentiment Dampening ----
    # Bet against recent 5‑day return; sentiment reduces the bet when positive (trend likely continues).
    df['alpha_2'] = -1.0 * df['close'].pct_change(5) * (1 - 0.3 * df['title_polarity'])

    # ---- Alpha 3: Volume Breakout (Z‑score) Weighted by Sentiment ----
    # Detect abnormal volume relative to its 30‑day distribution and boost signal with positive sentiment.
    df['alpha_3'] = (
        (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + 1e-8)
    ) * (1 + 0.5 * df['content_polarity'])

    # ---- Alpha 4: Volatility‑Adjusted Trend ----
    # Strength of 1‑day return scaled by inverse of 5‑day price volatility; positive title sentiment adds confidence.
    df['alpha_4'] = (
        df['close_pct_1D'] / (df['close_std_5'] + 1e-8)
    ) * (1 + 0.5 * df['title_polarity'])

    # ---- Alpha 5: Sentiment Agreement Factor ----
    # Price momentum is stronger when title and content sentiment agree (both positive or both negative).
    df['alpha_5'] = df['close_pct_1D'] * (1 + 0.5 * df['title_polarity'] * df['content_polarity'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for TCB completed.")
    return df


def apply_alphas_TPB(df):
    df = df.copy()
    print("Applying alphas for TPB...")

    # Compute sentiment polarity columns
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # Alpha 1: News-Confirmed Momentum
    # Multiply recent price change by (1 + title_polarity) so positive sentiment amplifies, negative neutralizes.
    df['alpha_1'] = df['close_pct_1D'] * (title_polarity + 1.0)

    # Alpha 2: Volume Breakout with Sentiment Filter
    # High volume relative to 30-day average combined with content sentiment as a multiplier.
    df['alpha_2'] = (df['volume'] / df['volume_mean_30']) * df['close_pct_1D'] * (1 + 0.5 * content_polarity)

    # Alpha 3: Volatility-Adjusted Mean Reversion
    # Contrarian signal scaled by inverse of short-term volatility, weakened when title sentiment is positive.
    df['alpha_3'] = - (df['close_pct_1D']) / (df['close_std_5'] + 1e-8) * (1 - 0.3 * title_polarity)

    # Alpha 4: Sentiment Disagreement Reversal
    # When title and content sentiment disagree, expect price reversal; magnitude increases with disagreement.
    df['alpha_4'] = - df['close_pct_1D'] * np.abs(title_polarity - content_polarity)

    # Alpha 5: Volatility Contraction Breakout
    # Ratio (long-term vol - short-term vol) / long-term vol indicates contraction (<1). Positive return during contraction signals breakout, adjusted by title sentiment.
    df['alpha_5'] = ( (df['avg_price_std_30'] - df['close_std_5']) / (df['avg_price_std_30'] + 1e-8) ) * df['close_pct_1D'] * (1 + 0.2 * title_polarity)

    # Optionally handle any NaN/Inf values (from division by zero protection already added, but safe to clip later)
    df_alpha_columns = ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']
    for col in df_alpha_columns:
        df[col] = df[col].fillna(0).replace([np.inf, -np.inf], 0)
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for TPB completed.")
    return df


def apply_alphas_VBB(df):
    df = df.copy()
    print("Applying alphas for VBB...")

    # Precompute sentiment polarity
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # Constants for numeric stability
    EPS = 1e-8

    # ------------------------------------------------------------
    # Alpha 1: Momentum Confirmation with Volume & Title Sentiment
    # Idea: Short-term price increase (close_pct_1D) that is accompanied by a
    # surge in volume (volume_ewm_10 > volume_mean_30 * 1.2) and positive title sentiment.
    # The signal is the product of price change, volume ratio, and a sentiment multiplier.
    # ------------------------------------------------------------
    df['alpha_1'] = (
        df['close_pct_1D'] *
        np.sign(df['volume_ewm_10'] - df['volume_mean_30'] * 1.2) *
        (1 + 0.5 * df['title_polarity'])
    )

    # ------------------------------------------------------------
    # Alpha 2: Mean Reversion after Volatility Expansion (Content Filter)
    # Idea: After a period of high 5-day average price std dev (avg_price_std_5 > 0.05),
    # a negative close return is bought (signal = -close_pct_1D) only when content sentiment
    # is not negative (content_polarity >= 0). This captures reversal after volatility spikes
    # while avoiding days with negative news.
    # ------------------------------------------------------------
    high_vol = np.where(df['avg_price_std_5'] > 0.05, 1, 0)
    sentiment_ok = np.where(df['content_polarity'] >= 0, 1, 0)
    df['alpha_2'] = high_vol * sentiment_ok * (-df['close_pct_1D'])

    # ------------------------------------------------------------
    # Alpha 3: Volume Breakout with Sentiment Disagreement
    # Idea: A volume breakout (volume / volume_mean_30 > 1.5) that is accompanied by
    # disagreement between title and content sentiment (title_polarity != content_polarity)
    # generates a stronger signal. Use sign of close_pct_1D to decide direction, but
    # if disagreement exists, boost the absolute signal.
    # ------------------------------------------------------------
    vol_breakout = np.where(df['volume'] / (df['volume_mean_30'] + EPS) > 1.5, 1, 0)
    disagreement = np.where(df['title_polarity'] != df['content_polarity'], 1, 0)
    df['alpha_3'] = vol_breakout * (1 + 0.5 * disagreement) * np.sign(df['close_pct_1D'] + EPS)

    # ------------------------------------------------------------
    # Alpha 4: Volatility-Adjusted Trend with Title Sentiment Amplifier
    # Idea: The 2-day close return (close_pct_2D) divided by the 5-day close standard
    # deviation (close_std_5) gives a volatility-adjusted trend. Multiply by a factor
    # (1 + 0.5 * title_polarity) so that positive title sentiment amplifies positive trends
    # and negative sentiment amplifies negative trends.
    # ------------------------------------------------------------
    trend_signal = df['close_pct_2D'] / (df['close_std_5'] + EPS)
    df['alpha_4'] = trend_signal * (1 + 0.5 * df['title_polarity'])

    # ------------------------------------------------------------
    # Alpha 5: Liquidity Imbalance with Content Polarity Adjustment
    # Idea: Compare short-term volume momentum (volume_ewm_10) to medium-term volume
    # momentum (volume_ewm_20). When volume_ewm_10 > volume_ewm_20, liquidity is increasing.
    # Combine this with the sign of close return and add a content polarity offset.
    # ------------------------------------------------------------
    liquidity_imbalance = np.sign(df['volume_ewm_10'] - df['volume_ewm_20'])
    price_direction = np.sign(df['close_pct_1D'] + EPS)
    content_adjust = df['content_polarity'] * 0.3  # small additive adjustment
    df['alpha_5'] = liquidity_imbalance * price_direction + content_adjust
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VBB completed.")
    return df


def apply_alphas_VCB(df):
    df = df.copy()
    print("Applying alphas for VCB...")

    # Compute derived polarity features
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # Small constant for numerical stability
    eps = 1e-8

    # Alpha 1: Momentum Confirmation with Volume & Sentiment
    # Rationale: Price trend confirmed by abnormal volume and positive news.
    df['alpha_1'] = (
        df['close_pct_1D'] *
        (df['volume'] / (df['volume_mean_30'] + eps)) *
        (1 + 0.5 * content_polarity)
    )

    # Alpha 2: Mean Reversion after Volatility Contraction (No News)
    # Rationale: When no news is present, a low-volatility period followed by a small move
    # (measured here by the short-term volatility ratio) often precedes a reversal.
    df['alpha_2'] = np.where(
        content_polarity == 0,
        -df['close_pct_1D'] * (df['close_std_5'] / (df['avg_price_std_30'] + eps)),
        0.0
    )

    # Alpha 3: Volume Breakout with Price & Title Sentiment
    # Rationale: A surge in volume relative to recent average, combined with a positive
    # intraday return and positive headline sentiment, signals strong upward momentum.
    df['alpha_3'] = (
        (df['volume'] / (df['volume_ewm_10'] + eps)) *
        df['close_pct_1D'] *
        (1 + 0.5 * title_polarity)
    )

    # Alpha 4: Volatility‑Adjusted Trend with Aggregated Sentiment
    # Rationale: A high trend strength (2‑day return) per unit of recent volatility,
    # amplified by combined (title+content) sentiment, captures robust directional moves.
    df['alpha_4'] = (
        df['close_pct_2D'] / (df['close_std_5'] + eps) *
        (1 + 0.5 * (title_polarity + content_polarity) / 2)
    )

    # Alpha 5: Sentiment Disagreement & Price Action
    # Rationale: Divergence between title and content sentiment (e.g., positive title but
    # negative content) indicates uncertainty; when combined with the current price change,
    # it can foreshadow a reversal or continuation of the move.
    df['alpha_5'] = (title_polarity - content_polarity) * df['close_pct_1D']
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VCB completed.")
    return df


def apply_alphas_VIB(df):
    df = df.copy()
    print("Applying alphas for VIB...")
    # =====================================================================
    # Alpha Factor Construction for Vietnam International Bank
    # =====================================================================


    # --- Derived sentiment polarities ---
    df['title_polarity'] = df['title_sent_pos_disc'] + df['title_sent_neg_disc']
    df['content_polarity'] = df['content_sent_pos_disc'] + df['content_sent_neg_disc']

    # --- Small epsilon for numerical stability ---
    eps = 1e-8

    # ---------------------------------------------------------------------
    # Alpha 1: News‑Confirmed Momentum
    # Intuition: Momentum is more reliable when accompanied by congruent news.
    # Multiply the 1‑day return by a factor that amplifies when content sentiment
    # is positive (bullish) and attenuates when negative (bearish).
    # ---------------------------------------------------------------------
    df['alpha_1'] = df['close_pct_1D'] * (1 + 0.5 * df['content_polarity'])

    # ---------------------------------------------------------------------
    # Alpha 2: Contrarian Volume Mean Reversion
    # Intuition: Extreme volume spikes that coincide with a price move and
    # opposite sentiment often signal excessive selling (or buying) that is
    # likely to reverse. The signal is positive when price drops, volume is high,
    # and content sentiment is negative (expecting a bounce).
    # ---------------------------------------------------------------------
    volume_ratio = df['volume'] / (df['volume_mean_30'] + eps)
    df['alpha_2'] = -np.sign(df['close_pct_1D']) * volume_ratio * (1 + 0.5 * df['content_polarity'])

    # ---------------------------------------------------------------------
    # Alpha 3: Volatility‑Adjusted Trend with Sentiment
    # Intuition: Risk‑adjusted price change (Sharpe‑like) gives a cleaner
    # trend signal. The addition of title sentiment adjusts the conviction:
    # positive headline sentiment reinforces a positive trend and vice‑versa.
    # ---------------------------------------------------------------------
    vol_adjusted_return = df['close_pct_1D'] / (df['close_std_5'] + eps)
    df['alpha_3'] = vol_adjusted_return * (1 + 0.5 * df['title_polarity'])

    # ---------------------------------------------------------------------
    # Alpha 4: Volume Breakout with Sentiment
    # Intuition: A sharp increase in volume relative to its short‑term exponential
    # moving average, combined with a price move in the same direction and
    # favourable content sentiment, indicates a genuine breakout.
    # ---------------------------------------------------------------------
    breakout_ratio = df['volume'] / (df['volume_ewm_10'] + eps) - 1
    df['alpha_4'] = breakout_ratio * df['close_pct_1D'] * (1 + 0.5 * df['content_polarity'])

    # ---------------------------------------------------------------------
    # Alpha 5: Sentiment‑Regime Volume Momentum
    # Intuition: The ratio of short‑term to longer‑term volume EWM captures
    # the acceleration of trading activity. Combined with price change and
    # headline sentiment, it identifies periods of rising (or falling) liquidity
    # that confirm the prevailing trend.
    # ---------------------------------------------------------------------
    volume_trend = df['volume_ewm_10'] / (df['volume_ewm_20'] + eps) - 1
    df['alpha_5'] = volume_trend * df['close_pct_1D'] * (1 + 0.5 * df['title_polarity'])
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
    print("Alpha application for VIB completed.")
    return df


def apply_alphas_VPB(df):
    df = df.copy()
    print("Applying alphas for VPB...")
    # ------------------------------------------------------------
    # Alpha Factor Construction
    # ------------------------------------------------------------

    # Derive polarity variables (already present in data but recomputed for clarity)
    content_polarity = df['content_sent_pos_disc'] + df['content_sent_neg_disc']
    title_polarity = df['title_sent_pos_disc'] + df['title_sent_neg_disc']

    # Small constant for numerical stability
    EPS = 1e-8

    # Alpha 1: Momentum Confirmation with Sentiment and Volume
    # Theme: Trend continuation confirmed by positive volume and sentiment.
    # Formula: 1-day return adjusted by sentiment multiplier and relative volume.
    df['alpha_1'] = (
        df['close_pct_1D'] *
        (1 + 0.5 * content_polarity) *
        np.minimum(df['volume'] / (df['volume_mean_30'] + EPS), 2.0)
    )

    # Alpha 2: Mean Reversion with Volatility and Sentiment
    # Theme: Mean reversion signal weakened by positive sentiment (trend continuation).
    # Uses deviation from 5-day moving average normalized by 5-day close volatility.
    close_ma_5 = df['close'].rolling(5, min_periods=5).mean()
    deviation = (close_ma_5 - df['close']) / (df['close_std_5'] + EPS)
    # Sentiment adjustment: multiply by (1 - 0.5*content_polarity) → more reversion when negative sentiment
    df['alpha_2'] = deviation * (1 - 0.5 * content_polarity)

    # Alpha 3: Volume Breakout with Price Direction and Title Sentiment
    # Theme: Volume surge in the direction of price, amplified by positive title sentiment.
    volume_z = (df['volume'] - df['volume_mean_30']) / (df['volume_std_30'] + EPS)
    price_dir = np.sign(df['close_pct_1D'])
    df['alpha_3'] = volume_z * price_dir * (1 + 0.5 * title_polarity)

    # Alpha 4: Volatility‑Adjusted Trend with Content Sentiment Filter
    # Theme: Risk‑adjusted trend (2‑day return / short‑term volatility) boosted by positive content sentiment.
    trend_strength = df['close_pct_2D'] / (df['avg_price_std_5'] + EPS)
    df['alpha_4'] = trend_strength * (1 + 0.5 * content_polarity)

    # Alpha 5: Sentiment Disagreement and Liquidity Imbalance
    # Theme: Divergence between title and content sentiment signals reversal; 
    # multiplied by the sign of the day's return and capped volume ratio for stability.
    disagreement = title_polarity - content_polarity  # positive when title more positive
    volume_ratio = np.minimum(df['volume'] / (df['volume_ewm_10'] + EPS), 2.0)
    df['alpha_5'] = disagreement * np.sign(df['close_pct_1D']) * volume_ratio

    # ------------------------------------------------------------
    # Recommended Preprocessing Steps
    # ------------------------------------------------------------
    # 1. Time‑series z‑score normalization:
    #    Each alpha is recentered and rescaled to zero mean and unit variance over the available history.
    #    This makes the signal comparable across time and removes secular drift.
    #    Implementation:
    #        for col in ['alpha_1', 'alpha_2', 'alpha_3', 'alpha_4', 'alpha_5']:
    #            mean_ = df[col].expanding().mean()
    #            std_  = df[col].expanding().std()
    #            df[col] = (df[col] - mean_) / (std_ + EPS)
    #
    # 2. Winsorization / Clipping:
    #    Cap extreme values at, e.g., ±3 standard deviations to prevent a single outlier from dominating.
    #        df[col] = df[col].clip(-3, 3)
    #
    # 3. Handling NaNs from rolling calculations:
    #    Rolling windows (e.g., 5‑day MA) produce NaNs for the first 4 rows.
    #    Forward‑fill or simply drop the initial incomplete days. For a production pipeline,
    #    forward‑filling with the first valid value is often acceptable.
    #        df.fillna(method='ffill', inplace=True)
    #
    # 4. Missing sentiment values:
    #    Sentiment variables are already discrete (0, ±1). No special imputation is needed;
    #    zeros simply represent neutral sentiment.
    #
    # 5. Optional scaling:
    #    After z‑score normalization, alphas can be multiplied by a constant (e.g., 0.1) 
    #    to keep them on a scale similar to other signals if used in a multi‑factor model.
    alpha_cols = [col for col in df.columns if col.startswith('alpha_')]
    df[alpha_cols] = df[alpha_cols].replace([np.inf, -np.inf], np.nan)
    df[alpha_cols] = df[alpha_cols].ffill().fillna(0)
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
    if ticker in ALPHA_FUNCTIONS:
        return ALPHA_FUNCTIONS[ticker](df)
    else:
        print(f"No alpha function defined for {ticker}. Returning original DataFrame.")
        return df
