# =========================
# Data loading
# =========================
import pandas as pd
import numpy as np

def load_dataset(csv_path, wn_start=None, wn_end=None):
    """Load CSV, return X (features) and y (target hdpe)."""
    df = pd.read_csv(csv_path)

    if "hdpe" not in df.columns:
        raise ValueError(f"'hdpe' column not found in {csv_path}")

    y = df["hdpe"].astype(float).values

    # use only columns that start with "wn_" as intensity features
    all_feature_cols = [c for c in df.columns if c.startswith("wn_")]
    if not all_feature_cols:
        raise ValueError(
            f"No feature columns starting with 'wn_' found in {csv_path}."
        )

    if wn_start is not None and wn_end is not None and wn_start > wn_end:
        raise ValueError(f"wn_start ({wn_start}) is greater than wn_end ({wn_end}).")

    if wn_start is not None or wn_end is not None:
        feature_cols = []
        for c in all_feature_cols:
            try:
                wn_value = float(c[3:])  # parse number after 'wn_'
            except ValueError:
                # Skip columns that don't parse cleanly
                continue

            if (wn_start is None or wn_value >= wn_start) and \
               (wn_end   is None or wn_value <= wn_end):
                feature_cols.append(c)
    else:
        feature_cols = all_feature_cols

    if not feature_cols:
        raise ValueError(
            f"No 'wn_' columns within the specified wavenumber range "
            f"({wn_start}, {wn_end}) in {csv_path}."
        )

    feature_df = df[feature_cols]
    feature_df = feature_df.select_dtypes(include=[np.number])

    if feature_df.shape[1] == 0:
        raise ValueError(
            "No numeric feature columns found among 'wn_' columns."
        )

    X = feature_df.values

    return X, y


def load_features_and_names(csv_path, wn_start=None, wn_end=None, file_col="file"):
    """
    Load CSV and return:
        X      : features from wn_* columns
        names  : values from the `file` column

    Does NOT require or read the 'hdpe' column.
    """
    df = pd.read_csv(csv_path)

    if file_col not in df.columns:
        raise ValueError(f"'{file_col}' column not found in {csv_path}")

    names = df[file_col].astype(str).values

    # use only columns that start with "wn_" as intensity features
    all_feature_cols = [c for c in df.columns if c.startswith("wn_")]
    if not all_feature_cols:
        raise ValueError(
            f"No feature columns starting with 'wn_' found in {csv_path}."
        )

    if wn_start is not None and wn_end is not None and wn_start > wn_end:
        raise ValueError(f"wn_start ({wn_start}) is greater than wn_end ({wn_end}).")

    if wn_start is not None or wn_end is not None:
        feature_cols = []
        for c in all_feature_cols:
            try:
                wn_value = float(c[3:])  # parse number after 'wn_'
            except ValueError:
                # Skip columns that don't parse cleanly
                continue

            if (wn_start is None or wn_value >= wn_start) and \
               (wn_end   is None or wn_value <= wn_end):
                feature_cols.append(c)
    else:
        feature_cols = all_feature_cols

    if not feature_cols:
        raise ValueError(
            f"No 'wn_' columns within the specified wavenumber range "
            f"({wn_start}, {wn_end}) in {csv_path}."
        )

    feature_df = df[feature_cols]
    feature_df = feature_df.select_dtypes(include=[np.number])

    if feature_df.shape[1] == 0:
        raise ValueError(
            "No numeric feature columns found among 'wn_' columns."
        )

    X = feature_df.values
    return X, names

