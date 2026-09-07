import sys
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
SENTIMENT_DATA_DIR = ROOT / "stock_data/processed/sentiment_gen_merge_v1"
OUTPUT_PATH = ROOT / "stock_data/processed/sentiment_gen_merge_v1"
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


# def calculate_polarity_score(data):
#     required_columns = {
#         "time",
#         "title_sent_pos",
#         "title_sent_neg",
#         "content_sent_pos",
#         "content_sent_neg",
#     }
#     data = data.copy()
#     data["time"] = pd.to_datetime(data["time"])
#     title_polarity = data["title_sent_pos"] - data["title_sent_neg"]
#     content_polarity = data["content_sent_pos"] - data["content_sent_neg"]
#     data["polarity_score"] = 0.1 * title_polarity + 0.9 * content_polarity
#     sentiment_columns = [
#         # "title_sent_pos",
#         # "title_sent_neg",
#         # "content_sent_pos",
#         # "content_sent_neg",
#         "polarity_score",
#     ]
#     return (
#         data.groupby("time", as_index=False)[sentiment_columns]
#         .mean()
#         .sort_values("time")
#     )


# def prepare_sentiment_data(ticker, data):
#     daily_polarity = calculate_polarity_score(data)
#     return daily_polarity.rename(
#         columns={
#             column: f"{column}_{ticker}"
#             for column in daily_polarity.columns
#             if column != "time"
#         }
#     )


def fill_sent(data, decay_days=1.0):
    frame = data.to_frame() if isinstance(data, pd.Series) else data.copy()
    result = frame.copy()
    for column in frame.columns:
        observed = frame[column].notna()
        last_value = frame[column].ffill()
        last_news_date = pd.Series(frame.index.where(observed), index=frame.index).ffill()
        days_since_news = pd.Series(frame.index, index=frame.index).sub(last_news_date).dt.total_seconds().div(86_400)
        decay = np.exp(-np.log(2) * days_since_news / decay_days)
        result[column] = frame[column].where(observed, last_value * decay)
    return result.iloc[:, 0].rename(data.name) if isinstance(data, pd.Series) else result


def merge_sentiment(ticker_dict, decay_days=1.0):
    ticker_frames = []
    for ticker in ticker_dict:
        sentiment_data_path = SENTIMENT_DATA_DIR / f"{ticker}_sentiment_features.csv"
        data = pd.read_csv(sentiment_data_path)
        polarity_columns = [
            column for column in data.columns
            if column.startswith("polarity_score_")
        ]
        ticker_frames.append(data[["time", *polarity_columns]])

    if not ticker_frames:
        return pd.DataFrame(index=pd.DatetimeIndex([], name="time"))

    sentiment = pd.concat(ticker_frames, ignore_index=True)
    sentiment["time"] = pd.to_datetime(sentiment["time"])
    sentiment = (sentiment.groupby("time", as_index=True).mean(numeric_only=True).sort_index())
    return fill_sent(sentiment, decay_days=decay_days)


def main():
    sentiment = merge_sentiment(TICKER_DICT, decay_days=1.0)
    sentiment = sentiment.fillna(0)
    print(sentiment.columns.to_list())
    drop_col = ['polarity_score_', 'polarity_score_<ticker>', 'polarity_score_SH B', 'polarity_score_unknown']
    sentiment = sentiment.drop(columns=[col for col in drop_col if col in sentiment.columns])
    print(sentiment)
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_PATH / "polarity_score.csv"
    sentiment.to_csv(output_path, index=True)
    

if __name__ == "__main__":
    main()
