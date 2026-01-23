import sys
import os
import pandas as pd

current_dir = os.path.dirname(os.path.abspath(__file__))
root_dir = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from elasticsearch_base import *

es = client()
datasets = {
    "fin_ratio": os.path.join(root_dir, "stock_data/raw/financial_ratios.parquet"),
    "ref_vn30": os.path.join(root_dir, "stock_data/raw/vn30_index_data.parquet"),
    "sjcgold": os.path.join(root_dir, "stock_data/raw/sjc_gold_data.parquet"),
    "trading-history": os.path.join(root_dir, "stock_data/raw/trading_history.parquet"),
}

def main():
    for index_name, parquet_file in datasets.items():
        if es.client.indices.exists(index=index_name):
            es.client.delete_by_query(
                index=index_name,
                body={"query": {"match_all": {}}}
            )
            print(f"Temporarily deleted index {index_name}.")
        else:
            es.create_index(index_name, settings={})
            print(f"Created index {index_name}.")

        if os.path.exists(parquet_file):
            df = pd.read_parquet(parquet_file)
            if index_name == "fin_ratio":
                df = df.fillna(value=-1) # Fill NaN with -1 for financial ratios
            records = df.to_dict(orient="records")
            es.inserts(index_name, records)
            print(f"Inserted {len(records)} records into {index_name} index.")

if __name__ == "__main__":
    main()