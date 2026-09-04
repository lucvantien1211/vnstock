import os
import sys
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from pathlib import Path
import torch
from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
# from transformers import RobertaForSequenceClassification, AutoTokenizer

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, project_root)
from modules.utils import estimate_next_day
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

ENV_PATH = ROOT / "experiment/LLM_generated_alphas/.env"
load_dotenv(ENV_PATH)
DATA_DIR = Path("./stock_data")
NEWS_CONTENT_DIR = DATA_DIR / "raw" / "news_content"
OUTPUT_DIR = DATA_DIR / "processed" / "sentiment_gen_merge"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OG_COLUMNS = [
    "time", "ticker", "open", "high", "low", "close", "volume",
    "avg_price_pct_1D", "volume_mean_30", "close_pct_1D", "volume_ewm_10",
    "close_std_5", "close_pct_2D", "volume_std_30", "avg_price_std_30",
    "volume_ewm_20", "avg_price_std_5"
]
# MODEL_NAME = "wonrax/phobert-base-vietnamese-sentiment"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") --- IGNORE ---
TICKER_LIST = [
    #"ACB", 
    #"BID", 
    # "CTG",
    # "HDB", 
    #"MBB", "SSB", "SHB",
    #"STB", 
    #"TCB", "VCB", "VPB", "LPB", "TPB", "VIB",
    #"EIB", "OCB", "MSB", 
    #"ABB",
    #"BAB", 
    #"KLB",
    "BVB", "VBB", "NAB", "PGB", "SGB"
]
short_names = {
    "ACB": "ACB",
    "BID": "BIDV",
    "CTG": "VietinBank",
    "HDB": "HDBank",
    "MBB": "MB Bank",
    "SSB": "SeABank",
    "SHB": "SHB",
    "STB": "Sacombank",
    "TCB": "Techcombank",
    "VCB": "Vietcombank",
    "VPB": "VPBank",
    "LPB": "LPBank",
    "TPB": "TPBank",
    "VIB": "VIB",
    "EIB": "Eximbank",
    "OCB": "OCB",
    "MSB": "MSB",
    "ABB": "ABBANK",
    "NCB": "NCB",
    "BAB": "Bac A Bank",
    "KLB": "KienlongBank",
    "BVB": "BVBank",
    "VBB": "VietBank",
    "NAB": "Nam A Bank",
    "PGB": "PGBank",
    "SGB": "Saigonbank",
}
full_names = {
    "ACB": "Ngân hàng TMCP Á Châu",
    "BID": "Ngân hàng TMCP Đầu tư và Phát triển Việt Nam",
    "CTG": "Ngân hàng TMCP Công Thương Việt Nam",
    "HDB": "Ngân hàng TMCP Phát triển Thành phố Hồ Chí Minh",
    "MBB": "Ngân hàng TMCP Quân đội",
    "SSB": "Ngân hàng TMCP Đông Nam Á",
    "SHB": "Ngân hàng TMCP Sài Gòn - Hà Nội",
    "STB": "Ngân hàng TMCP Sài Gòn Thương Tín",
    "TCB": "Ngân hàng TMCP Kỹ Thương Việt Nam",
    "VCB": "Ngân hàng TMCP Ngoại thương Việt Nam",
    "VPB": "Ngân hàng TMCP Việt Nam Thịnh Vượng",
    "LPB": "Ngân hàng TMCP Lộc Phát Việt Nam",
    "TPB": "Ngân hàng TMCP Tiên Phong",
    "VIB": "Ngân hàng TMCP Quốc tế Việt Nam",
    "EIB": "Ngân hàng TMCP Xuất Nhập khẩu Việt Nam",
    "OCB": "Ngân hàng TMCP Phương Đông",
    "MSB": "Ngân hàng TMCP Hàng Hải Việt Nam",
    "ABB": "Ngân hàng TMCP An Bình",
    "NCB": "Ngân hàng TMCP Quốc Dân",
    "BAB": "Ngân hàng TMCP Bắc Á",
    "KLB": "Ngân hàng TMCP Kiên Long",
    "BVB": "Ngân hàng TMCP Bản Việt",
    "VBB": "Ngân hàng TMCP Việt Nam Thương Tín",
    "NAB": "Ngân hàng TMCP Nam Á",
    "PGB": "Ngân hàng TMCP Thịnh vượng và Phát triển",
    "SGB": "Ngân hàng TMCP Sài Gòn Công Thương",
}

def fix_date(target_date_series, date):
    if date in set(target_date_series):
        return date
    else:
        return pd.to_datetime(estimate_next_day(date, period=1)[0])
    
def calculate_sentiment_score(sentences):
    all_scores = []

    client = ChatOpenAI(
        api_key=os.getenv("FPT_KEY"),
        base_url=os.getenv("BASE_URL"),
        model=os.getenv("MODEL"),
        temperature=0.6,
        reasoning_effort="high",
        extra_body={
            "thinking": {
                "type": "enabled"
            }
        },
    )

    for text in tqdm(sentences, desc="Calculating sentiment scores"):
        prompt = f"""
        Calculate the sentiment polarity for the target bank entities mentioned in the following text.
        The valid bank entities are defined by the following mappings:

        short_names:
        {short_names}

        full_names:
        {full_names}

        Only identify entities that correspond to banks in short_names or full_names. A bank may be mentioned using its ticker, short/brand name, or full Vietnamese name. Different names referring to the same bank must be treated as the same entity.
        For each identified bank, assign a polarity score in the range [-1, 1]. A negative score indicates negative sentiment toward the bank. A score of 0 indicates neutral, mixed, or no clear sentiment toward the bank. A positive score indicates positive sentiment toward the bank.
        Return only in this format:
        polarity_score_<ticker>: <polarity_score>
        For multiple banks:
        polarity_score_<ticker_1>: <polarity_score>
        polarity_score_<ticker_2>: <polarity_score>
        Text:
        "{text}"
        """
        chat_completion = client.invoke(prompt)
        response = chat_completion.content
        all_scores.append(response)
    return all_scores


# def discretizing_sentiment_score(df, sent_feature, pos_threshold=0.5, neg_threshold=0.5):
#     if "pos" in sent_feature:
#         return (df[sent_feature] >= pos_threshold).astype(int)
#     elif "neg" in sent_feature:
#         return np.where(df[sent_feature] >= neg_threshold, -1, 0)
#     else:
#         raise ValueError("sent_feature phải chứa 'pos' hoặc 'neg'")
    

# def generate_discrete_sent_feature(df, sent_features, pos_threshold=0.5, neg_threshold=0.5):
#     df = df.copy()
#     for col in sent_features:
#         if col in df.columns:
#             new_col_name = col + "_disc"
#             df[new_col_name] = discretizing_sentiment_score(df, col, pos_threshold, neg_threshold)
#     return df


def generate_sentiment_features(news_content_df, target_date_series):
    news_content_df = news_content_df.copy()
    # news_content_df["date"] = pd.to_datetime(news_content_df["date"])
    
    print("Fixing dates in news content...")
    news_content_df["date"] = news_content_df["date"].apply(lambda x: fix_date(target_date_series, x))
    
    assert len(set(news_content_df["date"]) - set(target_date_series)) == 0, \
        "There are dates in news_content_df that are not in target_date_series"
    
    news_content_df.rename(columns={"date": "time"}, inplace=True)
    news_content_df = news_content_df[["time", "title", "content"]]
    
    # print("Calculating sentiment scores for titles...")
    # title_sentiment_scores = calculate_sentiment_score(
    #     news_content_df["title"].astype(str).tolist(), model, tokenizer, batch_size=32, device=device
    # )
    # news_content_df["title_sent_pos"] = title_sentiment_scores["positive"]
    # news_content_df["title_sent_neg"] = title_sentiment_scores["negative"]
    
    # print("Calculating sentiment scores for content...")
    # content_sentiment_scores = calculate_sentiment_score(
    #     news_content_df["content"].astype(str).tolist(), model, tokenizer, batch_size=32, device=device
    # )
    # news_content_df["content_sent_pos"] = content_sentiment_scores["positive"]
    # news_content_df["content_sent_neg"] = content_sentiment_scores["negative"]
    
    # news_content_df["title_polarity_score"] = (
    #      news_content_df["title_sent_pos"] - news_content_df["title_sent_neg"]
    # )
    # news_content_df["content_polarity_score"] = (
    #     news_content_df["content_sent_pos"] - news_content_df["content_sent_neg"]
    # )
    news_content_df["total_news"] = "[TITLE]: " + news_content_df["title"].fillna("").astype(str) + "\n[CONTENT]: " + news_content_df["content"].fillna("").astype(str)
    print("Calculating sentiment scores for total news:")
    sent_scores = calculate_sentiment_score(news_content_df["total_news"].astype(str).tolist())
    polarity_scores = pd.DataFrame()
    for score in sent_scores:
        if score is not None:
            score_dict = {}
            for line in score.splitlines():
                if line.startswith("polarity_score_"):
                    parts = line.split(":")
                    if len(parts) == 2:
                        column_name = parts[0].strip()
                        value = parts[1].strip()
                        try:
                            polarity_score = float(value)
                            score_dict[column_name] = polarity_score
                        except (ValueError, TypeError):
                            print(f"Invalid polarity score: {line!r}")
                            score_dict[column_name] = np.nan
            polarity_scores = pd.concat([polarity_scores, pd.DataFrame([score_dict])], ignore_index=True)
        else:
            polarity_scores = pd.concat([polarity_scores, pd.DataFrame([{}])], ignore_index=True)
    print("Aggregating sentiment scores by date...")
    polarity_scores["time"] = news_content_df["time"].values
    polarity_scores = polarity_scores.groupby("time").mean().reset_index()
    # news_sentiment_df = news_content_df.groupby("time").agg({
    #     # "title_sent_pos": "mean",
    #     # "title_sent_neg": "mean",
    #     # "content_sent_pos": "mean",
    #     # "content_sent_neg": "mean"
    #     "polarity_score": "mean"
    # }).reset_index()
    
    return polarity_scores

def main(ticker_list):
    print("Loading labeled data...")
    df_label = pd.read_parquet(DATA_DIR / "processed" / "labeled_data_multiperiod_T2.parquet")
    df_label = df_label[OG_COLUMNS]
    
    print("Loading sentiment analysis model and tokenizer...")
    # model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME)
    # tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    # print("Using device:", DEVICE)
    
    df_label["time"] = pd.to_datetime(df_label["time"])
    target_date_series = df_label["time"].unique()
    max_date = df_label["time"].max()
    min_date = pd.to_datetime(estimate_next_day(df_label["time"].min(), period=-1)[0])
    
    for ticker in ticker_list:
        print(f"Processing ticker: {ticker}")
        ticker_df = df_label[df_label["ticker"] == ticker]
        
        news_content_path = NEWS_CONTENT_DIR / f"{ticker}_content.csv"
        if not news_content_path.exists():
            print(f"News content file for {ticker} not found at {news_content_path}. Skipping.")
            continue
        
        news_content_df = pd.read_csv(news_content_path)
        news_content_df["date"] = pd.to_datetime(news_content_df["date"])
        news_content_df = news_content_df[news_content_df["date"] <= max_date]
        news_content_df = news_content_df[news_content_df["date"] >= min_date]
        
        print(f"Generating sentiment features for {ticker}...")
        news_sentiment_df = generate_sentiment_features(
            news_content_df, target_date_series
        )
        
        # print(f"Discretizing sentiment features for {ticker}...")
        # sent_features = [col for col in news_sentiment_df.columns if "sent" in col]
        # news_sentiment_df = generate_discrete_sent_feature(news_sentiment_df, sent_features)
        
        print(f"Merging sentiment features with original data for {ticker}...")
        final_df = pd.merge(ticker_df, news_sentiment_df, on="time", how="left")
        output_path = OUTPUT_DIR / f"{ticker}_sentiment_features.csv"
        final_df.to_csv(output_path, index=False)
        print(f"Saved sentiment features for {ticker} to {output_path}")
        

if __name__ == "__main__":
    main(TICKER_LIST)