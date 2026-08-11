import os
import sys
import json
import dotenv
from pathlib import Path
from openai import OpenAI
import pandas as pd
#from groq import Groq

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from scripts.alpha_eval_v3 import (
    build_remapped_alpha_response,
    build_generation_evaluation_data,
    evaluate_generated_response,
    extract_accepted_alpha_expressions,
)

ENV_PATH = ROOT / "experiment/LLM_generated_alphas/.env"
dotenv.load_dotenv(ENV_PATH)
#GROQ_API_KEY = os.getenv("GROQ_API_KEY")
SENTIMENT_DATA_DIR = ROOT / "stock_data/processed/sentiment_data"
SENTIMENT_DATA_DIR.mkdir(parents=True, exist_ok=True)
ALPHAS_DIR = ROOT / "experiment/LLM_generated_alphas/test_reasoning_alphas"
ALPHAS_DIR.mkdir(parents=True, exist_ok=True)
ALPHA_EVAL_DIR = ROOT / "experiment/LLM_generated_alphas/alpha_evaluation_vtest"
ALPHA_EVAL_DIR.mkdir(parents=True, exist_ok=True)
LABELED_DATA_PATH = ROOT / "stock_data/processed/labeled_data_multiperiod_T2.parquet"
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
    "SGB": "Saigonbank", #chưa chạy được 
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


def generate_alphas_company(ticker):
    print(f"Generating alphas for {ticker}...")
    print(f"Loading sentiment data for {ticker}...")
    sentiment_data_path = SENTIMENT_DATA_DIR / f"{ticker}_sentiment_features.csv"
    if not sentiment_data_path.exists():
        print(f"Sentiment data file for {ticker} not found at {sentiment_data_path}. Skipping.")
        return
    df = pd.read_csv(sentiment_data_path)
    df = df.set_index("time")
    df = df.fillna(0)
    df = df.drop(columns=["ticker"])
    
    continuos_sent_cols = ['title_sent_pos', 'title_sent_neg', 'content_sent_pos', 'content_sent_neg']
    df = df.drop(columns=continuos_sent_cols)
    
    # Split training data
    df_train = df.iloc[:round(len(df)*0.7)]
    
    # Convert json
    df_train_json = df_train.tail(20).to_json()
    
    # Prompt
    prompt = f"""
    Objective: Generate formulaic alpha signals to predict {TICKER_DICT.get(ticker, ticker)}'s stock prices using:
    1. Basic stock features (e.g., open, high, low, close, volume),
    2. Statistical and momentum indicators (e.g., percentage changes, rolling standard deviations, EWMA),
    3. Discrete, rule-based news sentiment signals split by article section (Title vs. Content).

    Input Data:
    A single pandas.DataFrame {df_train_json} with rows representing trading days and columns including:
    - Stock Features: open, high, low, close, volume
    - Statistical/Technical Indicators: avg_price_pct_1D, volume_mean_30, close_pct_1D, volume_ewm_10, close_std_5, close_pct_2D, volume_std_30, avg_price_std_30, volume_ewm_20, avg_price_std_5
    - Discrete Sentiment Features:
        - title_sent_pos_disc, content_sent_pos_disc: Binary indicators (1 if highly positive, 0 otherwise).
        - title_sent_neg_disc, content_sent_neg_disc: Binary indicators (-1 if highly negative, 0 otherwise).
    
    Requirements:
    1. Alpha Formulation: Propose 5 formulaic alphas combining stock/volume statistics with these discrete sentiment indicators. Since sentiment values can be exactly 0, do not put sentiment features in the denominator to avoid division by zero. Instead, use them as directional multipliers, additive shifts, or conditional filters (e.g., using content_sent_pos_disc + content_sent_neg_disc to get a net polarity of 1, 0, or -1).
    2. Feature Engineering: Specify methods to normalize inputs (e.g., time-series Z-scores, rank) and handle missing data or NaNs resulting from rolling windows.
    3. Assume the dataframe is named df. Return exactly five self-contained assignment
    statements, df['alpha_1'] through df['alpha_5'], in one ```python ... ``` block.
    Do not import packages, define helper variables/functions, mutate existing columns,
    drop columns, or use inplace operations. pandas is available as pd and numpy as np.
    4. Provide a short brief explanation for each alpha OUTSIDE the code block, describing the intuition behind how it combines the features to capture potential predictive signals for stock price movements.
    Example Alpha:
    df['alpha_1'] = (df['close_pct_2D'] * df['avg_price_std_5'] * (1 + df['content_sent_pos_disc'] + df['content_sent_neg_disc']))
    (Explanation: This alpha acts as a volatility-scaled momentum signal that only triggers directionally when there is strong positive content (1) or negative title (-1). If sentiment is neutral/absent (0), the alpha safely outputs 0, neutralizing the signal).
    """
    
    BASE_URL = "https://mkp-api.fptcloud.com/v1"
    API_KEY = os.getenv("FPT_KEY")
    MODEL_NAME = "DeepSeek-V4-Flash"
    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)
    
    evaluation_data = build_generation_evaluation_data(
        ticker=ticker,
        sentiment_data=df,
        data_path=LABELED_DATA_PATH,
        return_col="return_T1_to_T2",
        label_threshold=0.01,
    )
    expected_alphas = {f"alpha_{index}" for index in range(1, 6)}

    accepted_expressions = []
    seen_expressions = set()
    evaluation_frames = []
    retry_feedback = ""
    attempt = 0
    attempt_limit = 10
    while len(accepted_expressions) < 5:
        if attempt >= attempt_limit:
            attempt_limit += 1
            print(
                f"{ticker}: not enough accepted alphas; increasing "
                f"generation attempt limit to {attempt_limit}."
            )
        attempt += 1
        remaining = 5 - len(accepted_expressions)
        attempt_prompt = prompt
        if retry_feedback:
            attempt_prompt += f"""

        Previous candidates were evaluated and some did not have train IV between
        0.3 and 0.5.
        Generate 5 NEW, materially different, self-contained formulas. Avoid merely
        rescaling or renaming previous ideas. Still return alpha_1 through alpha_5.
        Still need {remaining} accepted formula(s).
        Previous train feedback:
        {retry_feedback}
        """

        print(
            f"Sending alpha generation attempt {attempt}/{attempt_limit} "
            f"for {ticker} to {MODEL_NAME}; accepted so far: "
            f"{len(accepted_expressions)}/5"
        )
        chat_completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {
                    "role": "user", 
                    "content": attempt_prompt
                    }
                ],
            reasoning_effort="high",
            extra_body={
                "thinking": {
                    "type": "enabled"
                }
            }
        )
        message = chat_completion.choices[0].message
        print(message.reasoning_content)
        response = message.content
        raw_output_path = ALPHA_EVAL_DIR / f"{ticker}_attempt_{attempt}_raw.txt"
        raw_output_path.write_text(response, encoding="utf-8")

        try:
            evaluation = evaluate_generated_response(
                response,
                evaluation_data,
                label_col="label",
                time_col="time",
                train_start="2022-05-01",
                train_end="2024-12-31",
                validation_start="2025-02-01",
                validation_end="2025-06-30",
            )
            generated_alphas = set(evaluation["alpha"])
            if generated_alphas != expected_alphas:
                raise ValueError(
                    f"Expected alpha_1 through alpha_5, got {sorted(generated_alphas)}"
                )

            accepted_names = evaluation.loc[evaluation["accepted"], "alpha"].tolist()
            candidates = extract_accepted_alpha_expressions(response, accepted_names)
            newly_accepted = {}
            for source_alpha, expression in candidates:
                if expression in seen_expressions:
                    continue
                if len(accepted_expressions) >= 5:
                    break
                seen_expressions.add(expression)
                accepted_expressions.append(expression)
                newly_accepted[source_alpha] = f"alpha_{len(accepted_expressions)}"

            evaluation.insert(0, "attempt", attempt)
            evaluation["saved_as"] = evaluation["alpha"].map(newly_accepted)
            evaluation["newly_accepted"] = evaluation["saved_as"].notna()
            evaluation_frames.append(evaluation)
            retry_feedback = "; ".join(
                f"{row.alpha}: train_iv={row.train_iv:.4f}, "
                f"accepted={bool(row.accepted)}"
                for row in evaluation.itertuples()
            )
            print(
                f"Attempt {attempt} accepted {len(newly_accepted)} new alpha(s); "
                f"total {len(accepted_expressions)}/5."
            )
        except Exception as exc:
            retry_feedback = f"Attempt rejected because output was invalid: {exc}"
            error_path = ALPHA_EVAL_DIR / f"{ticker}_attempt_{attempt}_error.txt"
            error_path.write_text(str(exc), encoding="utf-8")
            print(f"Attempt {attempt} rejected: {exc}")

    evaluation_path = ALPHA_EVAL_DIR / f"{ticker}_alpha_iv.csv"
    if evaluation_frames:
        pd.concat(evaluation_frames, ignore_index=True).to_csv(
            evaluation_path,
            index=False,
        )

    filtered_response = build_remapped_alpha_response(
        accepted_expressions[:5]
    )

    metadata_path = ALPHA_EVAL_DIR / f"{ticker}_alpha_iv.json"
    metadata_path.write_text(
        json.dumps(
            {
                "ticker": ticker,
                "accepted_alphas": [
                    f"alpha_{index}" for index in range(1, 6)
                ],
                "attempts_used": attempt,
                "initial_attempt_limit": 10,
                "final_attempt_limit": attempt_limit,
                "iv_min": 0.3,
                "iv_max": 0.5,
                "n_bins": 10,
                "smoothing": False,
                "label": "return_T1_to_T2 >= 0.01",
                "selection_rule": "0.3 <= train_iv <= 0.5",
                "train_role": "generate and select alpha",
                "validation_role": "report IV only; not used for selection",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    # Save response to txt file
    output_path = ALPHAS_DIR / f"{ticker}_alphas.txt"
    if not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(filtered_response)

    print(
        f"Alpha IV filter for {ticker}: accepted "
        f"{len(accepted_expressions)}/5 after {attempt} attempt(s)."
    )
    print(f"Filtered alphas for {ticker} saved to {output_path}")
    print(f"Evaluation details saved to {evaluation_path}")


def main(ticker_list):
    tickers = list(dict.fromkeys(ticker_list))
    for ticker in tickers:
        generate_alphas_company(ticker)

if __name__ == "__main__":
    main(TICKER_DICT.keys())