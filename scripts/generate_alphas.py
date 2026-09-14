import os
import sys
import dotenv
import time
from pathlib import Path
import pandas as pd
import numpy as np
from openai import OpenAI 
from langchain_openai import ChatOpenAI
from groq import Groq
import json
from collections import defaultdict

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, PROJECT_ROOT)
ENV_PATH = ROOT / "experiment/LLM_generated_alphas/.env"
dotenv.load_dotenv(ENV_PATH)
SENTIMENT_DATA_DIR = ROOT / "stock_data/processed/sentiment_data"
SENTIMENT_DATA_DIR.mkdir(parents=True, exist_ok=True)
DATA_PATH = Path(PROJECT_ROOT) / "stock_data" / "processed" / "labeled_data_multiperiod_T2.parquet"
ALPHAS_DIR = ROOT / "experiment/LLM_generated_alphas/alphas_100_v13"
ALPHAS_DIR.mkdir(parents=True, exist_ok=True)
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
    #"NCB": "National Citizen Bank",
    "KLB": "Kien Long Bank",
    "OCB":"Orient Commercial Bank",
    "MSB": "Vietnam Maritime Bank",
    "VBB": "VietBank"
}

fundamental_cols = {
    "Debt/Equity",
    "Fixed Asset-To-Equity",
    "Owners' Equity/Charter Capital",
    "Net Profit Margin (%)",
    "ROE (%)",
    "ROA (%)",
    "Financial Leverage",
    "Market Capital (Bn. VND)",
    "Outstanding Share (Mil. Shares)",
    "P/E",
    "P/B",
    "P/S",
    "P/Cash Flow",
    "EPS (VND)",
    "BVPS (VND)",
}
def classify_feature(col):
    if col == "label":
        return "label"
    if col.startswith("return_T"):
        return "future_return"
    if col in ["time", "ticker"]:
        return "identifier"
    if col.startswith("vn30_"):
        if "_ewm_" in col:
            return "market_vn30_ewm"
        if "_pct_" in col:
            return "market_vn30_momentum"
        if "rsi_" in col or "ovn_price_pct_change" in col:
            return "market_vn30_technical"
        return "market_vn30_raw"
    if col.startswith("gold_"):
        if "_pct_" in col:
            return "macro_gold_momentum"
        return "macro_gold_raw"
    if col.endswith(("_pct_1Q", "_pct_2Q", "_pct_4Q")):
        return "fundamental_momentum"
    if col in fundamental_cols:
        return "fundamental_level"
    if "calendar" in col:
        return "calendar"
    if "rsi_" in col or "ovn_price_pct_change" in col:
        return "technical_indicator"
    if col.startswith("close_"):
        if "_mean_ratio_" in col or "_std_ratio_" in col:
            return "price_statistical_ratio"
        if "_mean_" in col or "_std_" in col:
            return "price_statistics"
    if col.startswith("volume_"):
        if "_mean_ratio_" in col or "_std_ratio_" in col:
            return "volume_statistical_ratio"
        if "_mean_" in col or "_std_" in col:
            return "volume_statistics"
    if col.startswith("avg_price_"):
        if "_mean_ratio_" in col or "_std_ratio_" in col:
            return "avg_price_statistical_ratio"
        if "_mean_" in col or "_std_" in col:
            return "avg_price_statistics"
    if "_ewm_" in col:
        return "stock_ewm"
    if "_pct_" in col:
        return "stock_momentum"
    if col in [
        "open",
        "high",
        "low",
        "close",
        "volume",
        "avg_price",
    ]:
        return "raw_stock"
    
    return "other"

def group_features(features):
    feature_groups = defaultdict(list)

    for feature in features:
        group = classify_feature(feature)
        feature_groups[group].append(feature)

    return dict(feature_groups)
def prepare_feature_json(features):
    grouped = group_features(features)
    excluded_groups = {
        "target",
        "future_return",
        "identifier",
        "label",
    }
    feature_groups = {
        group: cols
        for group, cols in grouped.items()
        if group not in excluded_groups and len(cols) > 0
    }

    feature_context_json = json.dumps(
        feature_groups,
        ensure_ascii=False,
        indent=2
    )
    return feature_context_json

def generate_alphas_company():
    # print(f"Generating alphas for {ticker}...")
    # print(f"Loading sentiment data for {ticker}...")
    sentiment_data_path = SENTIMENT_DATA_DIR / f"polarity_score_v3.csv"
    # if not sentiment_data_path.exists():
#     print(f"Sentiment data file for {ticker} not found at {sentiment_data_path}. Skipping.")
    #     return
    df = pd.read_csv(sentiment_data_path)
    df = df.set_index("time")
    # df = df.fillna(0)
    # df = df.drop(columns=["ticker"])
    
    # continuos_sent_cols = ['title_sent_pos', 'title_sent_neg', 'content_sent_pos', 'content_sent_neg']
    # df = df.drop(columns=continuos_sent_cols)
    
    # Split training data
    # df_train = df.iloc[:round(len(df)*0.7)]
    
    # Convert json
    # df_train_json = merge_sentiment(TICKER_DICT).tail(20).to_json()
    polarity_score = df.columns.to_list()
    polarity_score_json = json.dumps(
        polarity_score,
        ensure_ascii=False,
        indent=2
    )
    org_df = pd.read_parquet(DATA_PATH)
    feature_cols = org_df.columns.tolist()
    features_json = prepare_feature_json(feature_cols)
    print(f"Features JSON: {features_json}")
    # n={1,2,7}
    # m={10,20}
    # Prompt
    # prompt = f"""
    # Objective: Generate formulaic alpha signals to predict Bank's stock prices using:
    # 1. Basic stock features (e.g., open, high, low, close, volume),
    # 2. Statistical and momentum indicators (e.g., percentage changes, rolling standard deviations, EWMA),
    # 3. Discrete, rule-based news sentiment signals split by article section (Title vs. Content).

    # Input Data:
    # A single pandas.DataFrame {feature_cols.to_json()} with rows representing trading days and columns including:
    # - Stock Features: open, high, low, close, volume
    # - Statistical/Technical Indicators: avg_price_pct_1D, volume_mean_30, close_std_5, volume_std_30, avg_price_std_30, avg_price_std_5, vn30_avg_price, close_mean_5,volume_std_5, volume_mean_5, avg_price_mean_5
    #     vn30_high_pct_{n}D, vn30_low_pct_{n}D, vn30_open_pct_{n}D, vn30_close_pct_{n}D, vn30_volume_pct_{n}D, vn30_avg_price_pct_{n}D, high_pct_{n}D, low_pct_{n}D, open_pct_{n}D, close_pct_{n}D, volume_pct_{n}D,
    #     vn30_high_ewm_{m}, vn30_low_ewm_{m}, vn30_open_ewm_{m}, vn30_close_ewm_{m}, vn30_volume_ewm_{m}, high_ewm_{m}, low_ewm_{m}, open_ewm_{m}, close_ewm_{m}, volume_ewm_{m}, avg_price_ewm_{m}
    # - Discrete Sentiment Features:
    #     - title_sent_pos_disc, content_sent_pos_disc: Binary indicators (1 if highly positive, 0 otherwise).
    #     - title_sent_neg_disc, content_sent_neg_disc: Binary indicators (-1 if highly negative, 0 otherwise).
    
    # Requirements:
    # 1. Alpha Formulation: Propose 100 formulaic alphas combining stock/volume statistics with these discrete sentiment indicators. Since sentiment values can be exactly 0, do not put sentiment features in the denominator to avoid division by zero. Instead, use them as directional multipliers, additive shifts, or conditional filters (e.g., using content_sent_pos_disc + content_sent_neg_disc to get a net polarity of 1, 0, or -1).
    # 2. Feature Engineering: Specify methods to normalize inputs (e.g., time-series Z-scores, rank) and handle missing data or NaNs resulting from rolling windows.
    # 3. Assume the dataframe is named df, write the alpha formulas in python code and use the format df['alpha_1'] = ... All alphas should be written in a SINGLE ````python ... ``` block.
    # 4. Provide a brief explanation for each alpha OUTSIDE the code block, describing the intuition behind how it combines the features to capture potential predictive signals for stock price movements.
    # Example Alpha:
    # df['alpha_1'] = (df['close_pct_2D'] * df['avg_price_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    # (Explanation: This alpha acts as a volatility-scaled momentum signal that only triggers directionally when there is strong positive content (1) or negative title (-1). If sentiment is neutral/absent (0), the alpha safely outputs 0, neutralizing the signal).
    # """
    prompt = f"""
    Data Environment: Pandas DataFrame
    Prediction Universe:
    25 Vietnamese bank stocks.
    At runtime, the dataframe df contains exactly one target ticker, is sorted in ascending order by time, and includes the regular unsuffixed features of that ticker, such as close_pct_1D, together with the cross-bank sentiment columns described below. The same alpha formula will be applied independently to each ticker's dataframe.
    Feature schema: A single pandas.DataFrame {features_json} with features organized by economic and statistical meaning:
        - raw_stock: Current OHLCV and average price information.
        - stock_ewm: Exponentially weighted moving averages representing smoothed short-, medium-, and long-term stock trends.
        - stock_momentum: Percentage changes over different historical horizons.
        - technical_indicator: Technical indicators such as RSI and overnight price movement.
        - price_statistics: Rolling mean and volatility of stock prices.
        - price_statistical_ratio: Relationships between short-term and long-term price regimes.
        - volume_statistics: Rolling statistics describing trading activity and liquidity.
        - volume_statistical_ratio: Relationships between short-term and long-term volume regimes.
        - avg_price_statistics: Rolling statistical behavior of average traded price.
        - avg_price_statistical_ratio: Comparison between short-term and long-term average-price regimes.
        - market_vn30_raw: Current VN30 market information.
        - market_vn30_ewm: Smoothed VN30 market trends.
        - market_vn30_momentum: VN30 percentage-change / market momentum signals.
        - market_vn30_technical: Technical indicators derived from VN30.
        - macro_gold_raw: Current gold market information.
        - macro_gold_momentum:Historical gold-price changes.
        - fundamental_level: Current company fundamentals, profitability, leverage, valuation, size, and per-share metrics.
        - fundamental_momentum: Changes in company fundamentals over 1Q, 2Q, and 4Q.
        - calendar: Calendar-derived historical signals.
    Sentiment features: {polarity_score_json}
    Each polarity_score_<TICKER> column is the daily mean news polarity of that bank, calculated from both article titles and contents. Values are continuous and normally range from -1 to 1: positive values indicate positive sentiment, negative values indicate negative sentiment, values near zero indicate neutral or mixed sentiment, and NaN means that no news was mapped to that trading day. These columns provide both company-specific sentiment and the contemporaneous sentiment regime across the banking sector.
    Instructions: 
    - Across the complete set of alphas, use all sentiment columns listed in {polarity_score_json}, including individual-bank sentiment signals and causal cross-bank sentiment constructions such as sector mean, dispersion, breadth, relative sentiment, peer sentiment, and sentiment momentum. Do not place a polarity feature in a denominator because it can be zero. Do not infer the current ticker from future data.
    - First, generate a set of distinct and testable market hypotheses using only the information represented by the provided features and sentiment columns.
    - For each hypothesis: define the economic or behavioral mechanism, identify the specific available features that represent that mechanism, and translate the hypothesis into one or more causal alpha formulas.
    - Generate exactly 100 alphas in total. Every alpha must be directly traceable to a stated hypothesis and use only columns explicitly provided in {features_json} and {polarity_score_json}.
    - Each alpha must combine at least one regular feature with at least one sentiment-related signal and use only information available on or before day t. Do not invent features or use negative shifts, centered windows, backward filling, full-sample ranks or normalization, target information, or any future data.
    - Prefer economically distinct hypotheses and interactions rather than generating minor variations of the same hypothesis.
    Output Format:
    Please provide a detailed chain-of-thought reasoning process. Assume the dataframe is named df. Write all formulas in a SINGLE Python code block using:
    df['alpha_1'] = ...
    through
    df['alpha_100'] = ...
    After the code block, briefly map each alpha to its corresponding hypothesis and explain the intuition behind the formula.
    Example Alpha: df['alpha_1'] = df['close_pct_2D'] * (1 + df['polarity_score_ABB'].fillna(0)) * (1 + (df['polarity_score_BID'].fillna(0) + df['polarity_score_CTG'].fillna(0)) / 2)
    (Explanation: This alpha combines two-day price momentum with ABB-specific news polarity and a small peer-sentiment confirmation signal. Missing news is treated as neutral, so the corresponding multiplier remains 1.)
    """
    MODEL_NAME = os.getenv("MODEL")

    # client = ChatOpenAI(
    #     api_key=os.getenv("FPT_KEY"),
    #     base_url=os.getenv("BASE_URL"),
    #     model=MODEL_NAME,
    #     temperature=0.6,
    #     reasoning_effort="high",
    #     extra_body={
    #         "thinking": {
    #             "type": "enabled"
    #         }
    #     },
    # )
    # chat_completion = client.invoke(prompt)
    client = OpenAI(api_key=os.getenv("FPT_KEY"),base_url=os.getenv("BASE_URL"))
    chat_completion = client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {
                        "role": "system",
                        "content": "You are a quantitative finance and data science expert. Below, you are provided with a structured feature schema for Vietnamese bank stocks and an alpha-generation objective. Your task is to understand the available features, their economic and statistical meanings, the temporal constraints of the prediction problem, and generate valid causal formulaic alpha signals."
                    },
                    {
                        "role": "user", 
                        "content": prompt
                        }
                    ],
                reasoning_effort="high",
                extra_body={
                    "thinking": {
                        "type": "enabled"
                    }
                }
            )
    response = chat_completion.choices[0].message.content
    cot = chat_completion.choices[0].message.reasoning_content
    # response = chat_completion.content
    cot_path = ALPHAS_DIR / f"thinking.txt"
    if not cot_path.parent.exists():
        cot_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cot_path, "w") as f:
        f.write(cot)
    print(cot)
    
    # Save response to txt file
    output_path = ALPHAS_DIR / f"full_alphas.txt"
    if not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(response)

    print(f"Alphas for all saved to {output_path}")
    

def main():
    # data=pd.read_parquet(DATA_PATH)
    # data_json=prepare_feature_json(data.columns.to_list())
    # print(data_json)
    generate_alphas_company()


if __name__ == "__main__":
    main()