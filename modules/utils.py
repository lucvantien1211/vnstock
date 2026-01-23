import pandas as pd
import numpy as np
import holidays
from pandas.tseries.offsets import CustomBusinessDay
import yaml
import os
import logging
import glob, os
from datetime import datetime
logger = logging.getLogger(__name__)

def reorder_columns(df, col_to_reorder, col_to_move_after):
    df_copy = df.copy()
    cols = df_copy.columns.tolist()
    cols.insert(cols.index(col_to_move_after) + 1, cols.pop(cols.index(col_to_reorder)))
    return df_copy[cols]

def check_data(data):
    """check prerequisite dataset characteristics, including data types, null values, duplicates, etc.
    """
    dict={}

    valid_instances = data.shape[0]
    for col in data.columns:
        dtype = data[col].dtypes
        unique = data[col].nunique()
        null_count = data[col].isnull().sum()
        null_pct = round((null_count/valid_instances)*100,2)
        duplicates = data[col].duplicated().sum()
        dict[col] = dtype,valid_instances,unique,null_count, null_pct, duplicates
        data_check = pd.DataFrame(dict, index=["dtype","valid_instances","unique","total_null","null_pct","duplicates"]).T
    return data_check

def estimate_next_day(last_date, period = 30):
    vn_hols = holidays.Vietnam(years=range(2020, 2030))
    vn_bday = CustomBusinessDay(holidays=list(vn_hols.keys()))

    if not isinstance(last_date, pd.Timestamp):
        last_date = pd.Timestamp(last_date)
    def next_n_vn_days(last_date: pd.Timestamp, n: int = 2):
        return list(pd.date_range(
            start=last_date + vn_bday,
            periods=n,
            freq=vn_bday
        ))
    def prev_n_vn_days(last_date: pd.Timestamp, n: int = 2):
        return list(pd.date_range(
            end=last_date - vn_bday,
            periods=abs(n),
            freq=vn_bday
        ))
    try:
        if period > 0:
            list_days = next_n_vn_days(last_date, period)
            searched_day = list_days[-1]
        elif period < 0:
            list_days = prev_n_vn_days(last_date, period)
            searched_day = list_days[0]
        else:
            raise ValueError("Period must be greater than 0 or less than 0")
        return str(searched_day.date()), list_days
    except Exception as e:
        raise e

def list_day_inbetween(start_date, end_date):
    vn_hols = holidays.Vietnam(years=range(2020, 2030))
    vn_bday = CustomBusinessDay(holidays=list(vn_hols.keys()))
    day_list = list(pd.date_range(start=start_date, end=end_date, freq=vn_bday))
    day_list = [str(day.date()) for day in day_list]
    return day_list

def load_yaml(file_path):
    try:
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        logger.error(f"YAML file not found: {file_path}")
        return None
    except yaml.YAMLError as e:
        logger.error(f"Error parsing YAML file {file_path}: {e}")
        return None

def save_yaml(data, file_path):
    try:
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
        logger.info(f"Saved YAML to {file_path}")
    except Exception as e:
        logger.error(f"Error saving YAML file {file_path}: {e}")

def extract_ts(path):
    base = os.path.basename(path)
    name, _ = os.path.splitext(base)
    parts = name.split("_")
    date_part = parts[-2]
    time_part = parts[-1]
    return datetime.strptime(
        f"{date_part}_{time_part}",
        "%Y-%m-%d_%H-%M-%S"
    )