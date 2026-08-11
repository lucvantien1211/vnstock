import os
import sys
import dotenv
import time
from pathlib import Path
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain_core.output_parsers import StrOutputParser

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

ENV_PATH = ROOT / "experiment/LLM_generated_alphas/.env"
dotenv.load_dotenv(ENV_PATH)
SENTIMENT_DATA_DIR = ROOT / "stock_data/processed/sentiment_data"
SENTIMENT_DATA_DIR.mkdir(parents=True, exist_ok=True)
ALPHAS_DIR = ROOT / "experiment/LLM_generated_alphas/glm_alphas"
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
    "NCB": "National Citizen Bank",
    "KLB": "Kien Long Bank",
    "OCB":"Orient Commercial Bank",
    "MSB": "Vietnam Maritime Bank",
    "VBB": "VietBank"
}

API_KEY = os.getenv("FPT_KEY")
BASE_URL = os.getenv("BASE_URL", "https://mkp-api.fptcloud.com/v1")
MODEL = os.getenv("MODEL", "deepseek-v4-flash")

class LLMWrapper:
    """A wrapper class for interacting with language models using Langchain."""
    
    def __init__(self):
        """Initialize the LLM wrapper with chat model, prompt, and chain."""
        self.chat_model = ChatOpenAI(
            model=MODEL,
            openai_api_key=API_KEY,
            openai_api_base=BASE_URL,
            temperature=0.6
        )
        system_prompt_template = SystemMessagePromptTemplate.from_template(
            ""
        )
        human_prompt_template = HumanMessagePromptTemplate.from_template("{user_prompt}") 

        chat_prompt = ChatPromptTemplate.from_messages(
            [system_prompt_template, human_prompt_template]
        )

        # Output Parser - To get a simple string output
        output_parser = StrOutputParser()

        # Chains the prompt formatting, model invocation, and output parsing
        self.chain = chat_prompt | self.chat_model | output_parser

    def _build_prompt(self, llm_input: dict) -> str:
        prompt = f"""
 
    """.strip()
        return prompt




    def chat_stream(self, llm_input: dict):
        """Chats with the model using Langchain and streams the response."""
        print("Streaming response:")
        prompt = self._build_prompt(llm_input)

        try:
            for chunk in self.chain.stream({"user_prompt": prompt}):
                print(chunk, end='', flush=True)
            print("\n--- End of Stream ---")
        except Exception as e:
            print(f"\nAn error occurred during streaming: {e}")

    def chat_non_stream(self, llm_input: dict):
        """Chats with the model using Langchain without streaming."""
        print("Getting non-streaming response...")
        prompt = self._build_prompt(llm_input)
        try:
            response = self.chain.invoke({"user_prompt": prompt})
            print("\nResponse:")
            print(response)
            print("--- End of Response ---")
            return response
        except Exception as e:
            print(f"\nAn error occurred during invocation: {e}")
            
CONTINUOUS_SENTIMENT_COLUMNS = [
    "title_sent_pos",
    "title_sent_neg",
    "content_sent_pos",
    "content_sent_neg",
]
SENTIMENT_COLUMNS = [
    "title_sent_pos_disc",
    "title_sent_neg_disc",
    "content_sent_pos_disc",
    "content_sent_neg_disc",
]


def alpha_prompt(ticker: str, df_train: pd.DataFrame) -> str:
    """Build the alpha-generation prompt from the data actually available."""
    company_name = TICKER_DICT.get(ticker, ticker)
    available_columns = ", ".join(df_train.columns)
    data_sample = df_train.tail(20).to_json(orient="split", date_format="iso")

    return f"""
        Objective: Generate formulaic alpha signals to predict {company_name}'s stock prices using:
        1. Basic stock features (e.g., open, high, low, close, volume),
        2. Statistical and momentum indicators (e.g., percentage changes, rolling standard deviations, EWMA),
        3. Discrete, rule-based news sentiment signals split by article section (Title vs. Content).

        Input Data:
        The DataFrame has these available columns: {available_columns}.
        The following JSON sample uses pandas orient='split' and contains the latest 20 rows
        from the training period:
        {data_sample}

        Discrete sentiment features:
        - title_sent_pos_disc, content_sent_pos_disc: 1 if highly positive, otherwise 0.
        - title_sent_neg_disc, content_sent_neg_disc: -1 if highly negative, otherwise 0.

        Requirements:
        1. Propose exactly 5 distinct, interpretable formulaic alphas. Every formula must use
        only columns listed above and must meaningfully combine market data with at least
        one discrete sentiment feature.
        2. Never put sentiment in a denominator. Guard every other denominator against zero
        and avoid numerically unstable or forward-looking calculations.
        3. Assume the DataFrame is named df. Put all executable Python code in exactly one
        ```python ... ``` block and assign results as df['alpha_1'] through df['alpha_5'].
        The code may use pandas as pd and numpy as np, but no undefined helper functions.
        4. Outside the code block, briefly explain the financial intuition of each alpha and
        recommend normalization, clipping, and missing-value handling.
        5. Do not invent columns that are absent from the available-column list.
        """.strip()


def generate_alphas_company(ticker, llm=None):
    print(f"Generating alphas for {ticker}...")
    print(f"Loading sentiment data for {ticker}...")
    sentiment_data_path = SENTIMENT_DATA_DIR / f"{ticker}_sentiment_features.csv"
    if not sentiment_data_path.exists():
        print(f"Sentiment data file for {ticker} not found at {sentiment_data_path}. Skipping.")
        return None
    df = pd.read_csv(sentiment_data_path)
    if df.empty:
        print(f"Sentiment data for {ticker} is empty. Skipping.")
        return None
    if "time" not in df.columns:
        raise ValueError(f"Missing required 'time' column in {sentiment_data_path}")

    missing_sentiment = [column for column in SENTIMENT_COLUMNS if column not in df.columns]
    if missing_sentiment:
        raise ValueError(
            f"Missing discrete sentiment columns for {ticker}: {', '.join(missing_sentiment)}"
        )

    df = df.set_index("time").sort_index()
    df = df.drop(columns=["ticker", *CONTINUOUS_SENTIMENT_COLUMNS], errors="ignore")
    df[SENTIMENT_COLUMNS] = df[SENTIMENT_COLUMNS].fillna(0)
    
    # Split training data
    train_size = max(1, int(len(df) * 0.7))
    df_train = df.iloc[:train_size]
    prompt = alpha_prompt(ticker, df_train)

    # Use the configured LLMWrapper chain; the wrapper itself remains unchanged.
    llm = llm or LLMWrapper()
    print(f"Sending prompt to {MODEL}...")
    response = llm.chain.invoke({"user_prompt": prompt})
    if not isinstance(response, str) or not response.strip():
        raise RuntimeError(f"The LLM returned an empty response for {ticker}")

    # Save response to txt file
    output_path = ALPHAS_DIR / f"{ticker}_alphas.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(response)

    print(f"Alphas for {ticker} saved to {output_path}")
    return output_path
    

def main(ticker_list, delay_seconds=60):
    tickers = list(ticker_list)
    llm = LLMWrapper()
    failures = []

    for index, ticker in enumerate(tickers):
        try:
            generate_alphas_company(ticker, llm=llm)
        except Exception as exc:
            failures.append((ticker, exc))
            print(f"Failed to generate alphas for {ticker}: {exc}")

        if delay_seconds > 0 and index < len(tickers) - 1:
            print(
                f"Waiting for {delay_seconds} seconds before processing the next ticker "
                "to respect rate limits..."
            )
            time.sleep(delay_seconds)

    if failures:
        failed_tickers = ", ".join(ticker for ticker, _ in failures)
        raise RuntimeError(f"Alpha generation failed for: {failed_tickers}")


if __name__ == "__main__":
    main(TICKER_DICT.keys())
