"""Preprocess the Kepler KOI dataset for exoplanet classification.

Loads the raw CSV, splits rows by disposition into training and inference sets,
selects numeric features, and handles missing values according to the project
specification.
"""

from __future__ import annotations

import os
from typing import Tuple

import pandas as pd

RANDOM_STATE = 0
MISSING_THRESHOLD = 0.20

# Numeric features used for training/inference. Text/ID columns are dropped.
FEATURE_COLUMNS = [
    "koi_period",
    "koi_depth",
    "koi_prad",
    "koi_teq",
    "koi_insol",
    "koi_model_snr",
]

# Label mapping for the disposition column.
DISPOSITION_LABELS = {"CONFIRMED": 1, "FALSE POSITIVE": 0}


def load_data(csv_path: str) -> pd.DataFrame:
    """Load the KOI cumulative table from a CSV file.

    Args:
        csv_path: Path to the kepler_koi.csv file.

    Returns:
        A DataFrame containing the raw KOI data.
    """
    df = pd.read_csv(csv_path)
    return df


def split_dispositions(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split the DataFrame by koi_disposition into training and inference sets.

    Rows with disposition CONFIRMED or FALSE POSITIVE are kept for training.
    Rows with disposition CANDIDATE are isolated for inference only and are
    never mixed into the training data (no data leakage).

    Args:
        df: Raw KOI DataFrame containing a koi_disposition column.

    Returns:
        A tuple of (df_train, df_cand) where df_train contains confirmed and
        false positive rows, and df_cand contains candidate rows.
    """
    disposition = df["koi_disposition"].astype(str).str.strip().str.upper()

    train_mask = disposition.isin(DISPOSITION_LABELS.keys())
    cand_mask = disposition == "CANDIDATE"

    df_train = df.loc[train_mask].copy()
    df_cand = df.loc[cand_mask].copy()

    return df_train, df_cand


def select_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select the numeric feature columns and drop text/ID columns.

    Args:
        df: DataFrame to select features from.

    Returns:
        A DataFrame containing only the numeric feature columns.
    """
    return df[FEATURE_COLUMNS].copy()


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values in the feature DataFrame.

    Drops any feature column where more than 20% of the values are missing,
    then fills remaining NaNs in each numeric column with that column's median
    (a vectorized pandas operation).

    Args:
        df: Feature DataFrame with possible missing values.

    Returns:
        A DataFrame with missing columns dropped and remaining NaNs imputed.
    """
    # Drop columns where the fraction of missing values exceeds the threshold.
    missing_fraction = df.isna().mean()
    cols_to_drop = missing_fraction[missing_fraction > MISSING_THRESHOLD].index
    if len(cols_to_drop) > 0:
        df = df.drop(columns=cols_to_drop)

    # Fill remaining NaNs with the column median (vectorized, no loops).
    df = df.fillna(df.median(numeric_only=True))

    return df


def preprocess(csv_path: str) -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Run the full preprocessing pipeline.

    Loads the CSV, splits dispositions, selects features, handles missing
    values, maps labels, and returns arrays ready for Scikit-Learn.

    Args:
        csv_path: Path to the kepler_koi.csv file.

    Returns:
        A tuple of (X_train, y_train, X_cand) where:
            X_train: Feature DataFrame for training (confirmed + false positive).
            y_train: Label Series (1 for confirmed, 0 for false positive).
            X_cand: Feature DataFrame for inference (candidate rows only).
    """
    df = load_data(csv_path)
    df_train, df_cand = split_dispositions(df)

    # Map dispositions to numeric labels for the training set.
    disposition = df_train["koi_disposition"].astype(str).str.strip().str.upper()
    y_train = disposition.map(DISPOSITION_LABELS).astype(int)

    # Select features and handle missing values independently for each set.
    X_train = select_features(df_train)
    X_train = handle_missing_values(X_train)

    X_cand = select_features(df_cand)
    X_cand = handle_missing_values(X_cand)

    # Align candidate columns with training columns (same feature order).
    X_cand = X_cand[X_train.columns]

    return X_train, y_train, X_cand


def main() -> None:
    """Entry point: preprocess the dataset and print summary statistics."""
    csv_path = os.path.join("data", "kepler_koi.csv")
    X_train, y_train, X_cand = preprocess(csv_path)

    print(f"X_train shape: {X_train.shape}")
    print(f"y_train shape: {y_train.shape}")
    print(f"X_cand shape: {X_cand.shape}")
    print("y_train value counts:")
    print(y_train.value_counts())


if __name__ == "__main__":
    main()
