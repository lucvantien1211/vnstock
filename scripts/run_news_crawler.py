import os
import sys

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.insert(0, project_root)

from modules.news_crawler import *

# VN30_TICKERS = [
#     "ACB", "BID", "CTG", "HDB", "MBB", "SSB", "SHB", "STB", "TCB", "VCB",
#     "VPB", "LPB", "BCM", "VHM", "VIC", "FPT", "GAS", "GVR", "HPG", "MSN",
#     "VNM", "PLX", "VJC", "MWG", "SAB", "SSI", "TPB", "VIB", "VPL", "VRE"
# ]

VN30_BANK_TICKERS = [
    "ACB", "BID", "CTG", "HDB", "MBB", "SSB", "SHB",
    "STB", "TCB", "VCB", "VPB", "LPB", "TPB", "VIB"
    "EIB", "OCB", "MSB", "ABB", "BAB", "KLB",
    "BVB", "VBB", "NAB", "PGB", "SGB", "NVB", "VAB"
]

if __name__ == "__main__":
    run_bulk_crawler(
        ticker_list=VN30_BANK_TICKERS,
    )
    
    run_bulk_content_crawler(
        df_news_dir="./stock_data/raw/finance_news",
        ticker_list=VN30_BANK_TICKERS
    )