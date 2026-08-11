import os
import sys
import dotenv
import time
from pathlib import Path
import pandas as pd
import numpy as np
from openai import OpenAI 
from groq import Groq

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
ENV_PATH = ROOT / "experiment/LLM_generated_alphas/.env"
dotenv.load_dotenv(ENV_PATH)
SENTIMENT_DATA_DIR = ROOT / "stock_data/processed/sentiment_data"
SENTIMENT_DATA_DIR.mkdir(parents=True, exist_ok=True)
ALPHAS_DIR = ROOT / "experiment/LLM_generated_alphas/alphas_100"
ALPHAS_DIR.mkdir(parents=True, exist_ok=True)
# TICKER_DICT = {
#     "ACB": "Asia Commercial Bank",
#     "BID": "Bank for Investment and Development of Vietnam",
#     "CTG": "VietinBank",
#     "HDB": "Ho Chi Minh City Development Bank",
#     "MBB": "Military Bank",
#     "SSB": "Southeast Asia Commercial Bank",
#     "VCB": "Vietcombank",
#     "TCB": "Techcombank",
#     "EIB": "Eximbank",
#     "SHB": "Saigon - Hanoi Bank",
#     "ABB": "An Binh Bank",
#     "SGB": "Saigonbank",
#     "LPB": "Loc Phat Bank",
#     "BAB": "Bac A Bank",
#     "VPB": "Vietnam Prosperity Bank",
#     "NAB": "Nam A Bank",
#     "TPB": "Tien Phong Bank",
#     "BVB": "Ban Viet Bank",
#     "STB": "Sacombank",
#     "PGB": "Prosperity and Growth Bank",
#     "VIB": "Vietnam International Bank",
#     "NCB": "National Citizen Bank",
#     "KLB": "Kien Long Bank",
#     "OCB":"Orient Commercial Bank",
#     "MSB": "Vietnam Maritime Bank",
#     "VBB": "VietBank"
# }


def generate_alphas_company():
    # print(f"Generating alphas for {ticker}...")
    # print(f"Loading sentiment data for {ticker}...")
    # sentiment_data_path = SENTIMENT_DATA_DIR / f"{ticker}_sentiment_features.csv"
    # if not sentiment_data_path.exists():
    #     print(f"Sentiment data file for {ticker} not found at {sentiment_data_path}. Skipping.")
    #     return
    # df = pd.read_csv(sentiment_data_path)
    # df = df.set_index("time")
    # df = df.fillna(0)
    # df = df.drop(columns=["ticker"])
    
    # continuos_sent_cols = ['title_sent_pos', 'title_sent_neg', 'content_sent_pos', 'content_sent_neg']
    # df = df.drop(columns=continuos_sent_cols)
    
    # # Split training data
    # df_train = df.iloc[:round(len(df)*0.7)]
    
    # # Convert json
    # df_train_json = df_train.tail(20).to_json()
    n={1,2,7}
    m={10,20}
    # Prompt
    prompt = f"""
    Objective: Generate formulaic alpha signals to predict Bank's stock prices using:
    1. Basic stock features (e.g., open, high, low, close, volume),
    2. Statistical and momentum indicators (e.g., percentage changes, rolling standard deviations, EWMA),
    3. Discrete, rule-based news sentiment signals split by article section (Title vs. Content).

    Input Data:
    A single pandas.DataFrame with rows representing trading days and columns including:
    - Stock Features: open, high, low, close, volume
    - Statistical/Technical Indicators: avg_price_pct_1D, volume_mean_30, close_std_5, volume_std_30, avg_price_std_30, avg_price_std_5, vn30_avg_price, close_mean_5,volume_std_5, volume_mean_5, avg_price_mean_5
        vn30_high_pct_{n}D, vn30_low_pct_{n}D, vn30_open_pct_{n}D, vn30_close_pct_{n}D, vn30_volume_pct_{n}D, vn30_avg_price_pct_{n}D, high_pct_{n}D, low_pct_{n}D, open_pct_{n}D, close_pct_{n}D, volume_pct_{n}D,
        vn30_high_ewm_{m}, vn30_low_ewm_{m}, vn30_open_ewm_{m}, vn30_close_ewm_{m}, vn30_volume_ewm_{m}, high_ewm_{m}, low_ewm_{m}, open_ewm_{m}, close_ewm_{m}, volume_ewm_{m}, avg_price_ewm_{m}
    - Discrete Sentiment Features:
        - title_sent_pos_disc, content_sent_pos_disc: Binary indicators (1 if highly positive, 0 otherwise).
        - title_sent_neg_disc, content_sent_neg_disc: Binary indicators (-1 if highly negative, 0 otherwise).
    
    Requirements:
    1. Alpha Formulation: Propose 100 formulaic alphas combining stock/volume statistics with these discrete sentiment indicators. Since sentiment values can be exactly 0, do not put sentiment features in the denominator to avoid division by zero. Instead, use them as directional multipliers, additive shifts, or conditional filters (e.g., using content_sent_pos_disc + content_sent_neg_disc to get a net polarity of 1, 0, or -1).
    2. Feature Engineering: Specify methods to normalize inputs (e.g., time-series Z-scores, rank) and handle missing data or NaNs resulting from rolling windows.
    3. Assume the dataframe is named df, write the alpha formulas in python code and use the format df['alpha_1'] = ... All alphas should be written in a SINGLE ````python ... ``` block.
    4. Provide a brief explanation for each alpha OUTSIDE the code block, describing the intuition behind how it combines the features to capture potential predictive signals for stock price movements.
    Example Alpha:
    df['alpha_1'] = (df['close_pct_2D'] * df['avg_price_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    (Explanation: This alpha acts as a volatility-scaled momentum signal that only triggers directionally when there is strong positive content (1) or negative title (-1). If sentiment is neutral/absent (0), the alpha safely outputs 0, neutralizing the signal).
    """
    
    # Initialize Groq client
    client = OpenAI(api_key=os.getenv("FPT_KEY"), base_url=os.getenv("BASE_URL"))
    MODEL_NAME=os.getenv("MODEL")
    
    print(f"Sending prompt to {MODEL_NAME}...")
    chat_completion = client.chat.completions.create(
        messages=[
            {
                "role": "user",
                "content": prompt,
            }
        ],
        model=MODEL_NAME,
        reasoning_effort="high",
        extra_body={
            "thinking": {
                "type": "enabled"
            }
        }
    )

    response = chat_completion.choices[0].message.content
    
    # Save response to txt file
    output_path = ALPHAS_DIR / f"full_alphas.txt"
    if not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(response)

    print(f"Alphas for all saved to {output_path}")
    

def main():
    generate_alphas_company()


if __name__ == "__main__":
    main()