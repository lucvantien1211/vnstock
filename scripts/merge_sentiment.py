import time
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from collections import defaultdict


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
SENTIMENT_DATA_DIR = ROOT / "stock_data/processed/sentiment_polarity_v1"
SENTIMENT_DATA_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_PATH = ROOT/"stock_data/processed/sentiment_polarity_v1"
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
def prepare_sentiment_data(ticker, data):
    data = data.copy()
    excluded_cols = {"time", "ticker"}
    data.rename(
        columns={
            col: f"{col}_{ticker}"
            for col in data.columns
            if col not in excluded_cols
        },
        inplace=True,
    )
    return data

def merge_sentiment(TICKER_DICT):
    total_sentiment = None
    for ticker in TICKER_DICT:
        sentiment_data_path = SENTIMENT_DATA_DIR / f"{ticker}_sentiment_features.csv"
        data = pd.read_csv(sentiment_data_path)
        data = data[["time", "polarity_score"]]
        data= prepare_sentiment_data(ticker, data)

        if total_sentiment is None:
            total_sentiment = data
        else:
            total_sentiment = pd.merge(total_sentiment, data, on='time',how='left')

    if total_sentiment is None:
        return pd.DataFrame()

    total_sentiment = total_sentiment.set_index('time')
    total_sentiment = total_sentiment.fillna(0)
    return total_sentiment

def main():
    df=merge_sentiment(TICKER_DICT)
    output_path = OUTPUT_PATH / f"polarity_score.csv"
    df.to_csv(output_path, index=True)
    
if __name__ == "__main__":
    main()