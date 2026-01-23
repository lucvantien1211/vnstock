import optbinning
from tabulate import tabulate
import pandas as pd
import numpy as np

def calculate_woe_iv(X, y, variable, feature_list, IV_list, special_value=None, max_bins=20):
    if str(X.dtype) != "object":
        optb = optbinning.OptimalBinning(name=variable, dtype="numerical", max_n_bins=max_bins)
    else:
        optb = optbinning.OptimalBinning(name=variable, dtype="categorical", max_n_bins=max_bins)

    try:
        optb.fit(X, y)
        binning_table = optb.binning_table.build()
        IV = binning_table["IV"].max()

        feature_list.append(variable)
        IV_list.append(IV)

    except ValueError:
        feature_list.append(variable)
        IV_list.append(np.nan)


def calc_iv_return_rel_features(df, feature_col, target_col, iv_threshold=0.02):
    """Calculates Information Value (IV) for all features and returns a filtered list.

    Args:
        df (pd.DataFrame): The input DataFrame containing features and target.
        feature_col (list): List of feature column names.
        target_col (str): The name of the target column.
        iv_threshold (float): The minimum IV for a feature to be considered relevant.

    Returns:
        tuple: A tuple containing:
            - iv_df (pd.DataFrame): DataFrame with features and their IV scores.
            - rel_features (list): List of relevant feature names.
    """
    feature_list = []
    IV_list = []
    for col in feature_col:
        df_copy = df[[col, target_col]].dropna()
        # Ensure the column is numeric and finite before processing
        if pd.api.types.is_numeric_dtype(df_copy[col]):
            df_copy = df_copy[np.isfinite(df_copy[col])]

        if df_copy[col].nunique() < 2 or df_copy[target_col].nunique() < 2:
            feature_list.append(col)
            IV_list.append(np.nan)
            continue

        calculate_woe_iv(df_copy[col], df_copy[target_col], col, feature_list, IV_list)

    iv_df = pd.DataFrame({"feature": feature_list, "IV": IV_list})
    iv_df = iv_df.sort_values("IV", ascending=False).reset_index(drop=True)
    
    # A feature is relevant if its IV is above the threshold or if IV calculation failed (NaN)
    rel_features = iv_df[(iv_df["IV"] >= iv_threshold) | (iv_df["IV"].isna())]["feature"].values.tolist()

    return iv_df, rel_features