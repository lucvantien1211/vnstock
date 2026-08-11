import os
import sys
import pandas as pd
import numpy as np
from tqdm.auto import tqdm
from pathlib import Path
import torch
from transformers import RobertaForSequenceClassification, AutoTokenizer

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, project_root)
from modules.utils import estimate_next_day

DATA_DIR = Path("./stock_data")
NEWS_CONTENT_DIR = DATA_DIR / "raw" / "news_content"
OUTPUT_DIR = DATA_DIR / "processed" / "sentiment_chunk_org"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
OG_COLUMNS = [
    "time", "ticker", "open", "high", "low", "close", "volume",
    "avg_price_pct_1D", "volume_mean_30", "close_pct_1D", "volume_ewm_10",
    "close_std_5", "close_pct_2D", "volume_std_30", "avg_price_std_30",
    "volume_ewm_20", "avg_price_std_5"
]
MODEL_NAME = "wonrax/phobert-base-vietnamese-sentiment"
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu") --- IGNORE ---
TICKER_LIST = [
    "ACB", "BID", "CTG", "HDB", "MBB", "SSB", "SHB",
    "STB", "TCB", "VCB", "VPB", "LPB", "TPB", "VIB",
    "EIB", "OCB", "MSB", "ABB", "NCB", "BAB", "KLB",
    "BVB", "VBB", "NAB", "PGB", "SGB"
]

def fix_date(target_date_series, date):
    if date in set(target_date_series):
        return date
    else:
        return pd.to_datetime(estimate_next_day(date, period=1)[0])
    
"""    
def _get_sentiment_label_indices(model):
    id2label = getattr(model.config, "id2label", {})
    label_indices = {}
    aliases = {
        "positive": ("positive", "pos"),s
        "neutral": ("neutral", "neu"),
        "negative": ("negative", "neg"),
    }

    for raw_idx, raw_label in id2label.items():
        label = str(raw_label).strip().lower()
        for sentiment, names in aliases.items():
            if label in names or any(name in label for name in names):
                label_indices[sentiment] = int(raw_idx)

    missing = set(aliases) - set(label_indices)
    if missing:
        raise ValueError(
            "Không thể xác định đầy đủ nhãn sentiment"
            f"Thiếu {sorted(missing)}, id2label={id2label}"
        )
    return label_indices

"""

def calculate_sentiment_score(
    sentences, model, tokenizer, batch_size=32, device="cpu",
    aggregation_method="weighted"
):
    """Calculate document sentiment after aggregating non-overlapping chunks."""
    if aggregation_method not in {"weighted", "majority"}:
        raise ValueError("aggregation_method phải là 'weighted' hoặc 'majority'")

    model_max_len = getattr(tokenizer, "model_max_length", None)
    if not model_max_len or model_max_len <= 0 or model_max_len > 1e6:
        model_max_len = 512
    model_max_len = int(model_max_len)
    chunk_size = max(1, model_max_len - 2)

    # Flatten all chunks so inference can still be performed efficiently in batches.
    chunk_texts = []
    chunk_weights = []
    document_chunk_ranges = []
    for sentence in sentences:
        token_ids = tokenizer.encode(str(sentence), add_special_tokens=False)
        token_chunks = [
            token_ids[i:i + chunk_size]
            for i in range(0, len(token_ids), chunk_size)
        ]
        # Keep an empty document as one valid input and give it a non-zero weight.
        if not token_chunks:
            token_chunks = [[]]

        start = len(chunk_texts)
        for token_chunk in token_chunks:
            chunk_texts.append(tokenizer.decode(
                token_chunk, clean_up_tokenization_spaces=True
            ))
            chunk_weights.append(max(1, len(token_chunk)))
        document_chunk_ranges.append((start, len(chunk_texts)))

    model.to(device)
    model.eval()
    chunk_predictions = []
    for i in tqdm(
        range(0, len(chunk_texts), batch_size),
        desc="Calculating chunk sentiment scores"
    ):
        inputs = tokenizer(
            chunk_texts[i:i + batch_size],
            padding=True,
            truncation=True,
            max_length=model_max_len,
            return_tensors="pt"
        ).to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            chunk_predictions.extend(
                torch.softmax(outputs.logits, dim=-1).cpu().numpy()
            )

    chunk_predictions = np.asarray(chunk_predictions)
    all_scores = {
        "positive": [],
        "negative": []
    }

    for start, end in document_chunk_ranges:
        predictions = chunk_predictions[start:end]
        weights = chunk_weights[start:end]

        if aggregation_method == "weighted":
            document_probs = np.average(
                predictions,
                axis=0,
                weights=weights
            )

        else:
            votes = np.argmax(predictions, axis=1)

            document_probs = np.bincount(
                votes,
                minlength=predictions.shape[1]
            ).astype(float)

            document_probs /= len(votes)

        p_neg = document_probs[0]
        p_pos = document_probs[1]

        all_scores["positive"].append(float(p_pos))
        all_scores["negative"].append(float(p_neg))

    return all_scores

def discretizing_sentiment_score(df, sent_feature, pos_threshold=0.5, neg_threshold=0.5):
    if "pos" in sent_feature:
        return (df[sent_feature] >= pos_threshold).astype(int)
    elif "neg" in sent_feature:
        return np.where(df[sent_feature] >= neg_threshold, -1, 0)
    else:
        raise ValueError("sent_feature phải chứa 'pos' hoặc 'neg'")
    

def generate_discrete_sent_feature(df, sent_features, pos_threshold=0.5, neg_threshold=0.5):
    df = df.copy()
    for col in sent_features:
        if col in df.columns:
            new_col_name = col + "_disc"
            df[new_col_name] = discretizing_sentiment_score(df, col, pos_threshold, neg_threshold)
    return df


def generate_sentiment_features(news_content_df, target_date_series, model, tokenizer, device="cpu"):
    news_content_df = news_content_df.copy()
    # news_content_df["date"] = pd.to_datetime(news_content_df["date"])
    
    print("Fixing dates in news content...")
    news_content_df["date"] = news_content_df["date"].apply(lambda x: fix_date(target_date_series, x))
    
    assert len(set(news_content_df["date"]) - set(target_date_series)) == 0, \
        "There are dates in news_content_df that are not in target_date_series"
    
    news_content_df.rename(columns={"date": "time"}, inplace=True)
    news_content_df = news_content_df[["time", "title", "content"]]
    
    print("Calculating sentiment scores for titles...")
    title_sentiment_scores = calculate_sentiment_score(
        news_content_df["title"].astype(str).tolist(), model, tokenizer, batch_size=32, device=device
    )
    news_content_df["title_sent_pos"] = title_sentiment_scores["positive"]
    news_content_df["title_sent_neg"] = title_sentiment_scores["negative"]
    
    print("Calculating sentiment scores for content...")
    content_sentiment_scores = calculate_sentiment_score(
        news_content_df["content"].astype(str).tolist(), model, tokenizer, batch_size=32, device=device
    )
    news_content_df["content_sent_pos"] = content_sentiment_scores["positive"]
    news_content_df["content_sent_neg"] = content_sentiment_scores["negative"]
    
    print("Aggregating sentiment scores by date...")
    news_sentiment_df = news_content_df.groupby("time").agg({
        "title_sent_pos": "mean",
        "title_sent_neg": "mean",
        "content_sent_pos": "mean",
        "content_sent_neg": "mean"
    }).reset_index()
    
    return news_sentiment_df


def main(ticker_list):
    print("Loading labeled data...")
    df_label = pd.read_parquet(DATA_DIR / "processed" / "labeled_data_multiperiod_T2.parquet")
    df_label = df_label[OG_COLUMNS]
    
    print("Loading sentiment analysis model and tokenizer...")
    model = RobertaForSequenceClassification.from_pretrained(MODEL_NAME)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Using device:", DEVICE)
    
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
            news_content_df, target_date_series, model, tokenizer, device=DEVICE
        )
        
        print(f"Discretizing sentiment features for {ticker}...")
        sent_features = [
            col for col in news_sentiment_df.columns
            if col.endswith(("_sent_pos", "_sent_neg"))
        ]
        news_sentiment_df = generate_discrete_sent_feature(news_sentiment_df, sent_features)
        
        print(f"Merging sentiment features with original data for {ticker}...")
        final_df = pd.merge(ticker_df, news_sentiment_df, on="time", how="left")
        output_path = OUTPUT_DIR / f"{ticker}_sentiment_features.csv"
        final_df.to_csv(output_path, index=False)
        print(f"Saved sentiment features for {ticker} to {output_path}")
        
        
if __name__ == "__main__":
    main(TICKER_LIST)
