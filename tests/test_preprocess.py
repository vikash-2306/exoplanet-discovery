"""Tests for the data preprocessing pipeline.

Verifies that koi_disposition labels are mapped correctly, no CANDIDATE rows
leak into the training data, row counts are consistent, and no missing values
remain after imputation.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.preprocess import DISPOSITION_LABELS, load_data, preprocess

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = PROJECT_ROOT / "data" / "kepler_koi.csv"


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    """Load the raw KOI dataset once for the whole test module."""
    return load_data(str(CSV_PATH))


@pytest.fixture(scope="module")
def preprocessed_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Run the full preprocessing pipeline once for the whole test module."""
    return preprocess(str(CSV_PATH))


@pytest.mark.parametrize(
    "disposition,expected_label",
    [
        ("CONFIRMED", 1),
        ("FALSE POSITIVE", 0),
    ],
)
def test_disposition_mapping(disposition: str, expected_label: int) -> None:
    """Test that koi_disposition values map to the correct numeric labels.

    CONFIRMED -> 1, FALSE POSITIVE -> 0.
    """
    assert DISPOSITION_LABELS[disposition] == expected_label


def test_no_candidate_rows_leak(
    preprocessed_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Test that no CANDIDATE rows leak into X_train/y_train.

    y_train must contain only the binary labels 0 (false positive) and
    1 (confirmed); any other value (e.g. NaN from an unmapped CANDIDATE)
    would fail this assertion.
    """
    _, y_train, _ = preprocessed_data
    unique_labels = set(y_train.unique())
    assert unique_labels == {0, 1}


def test_x_cand_row_count(
    preprocessed_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
    raw_df: pd.DataFrame,
) -> None:
    """Test that X_cand contains exactly the CANDIDATE rows from the raw data."""
    _, _, X_cand = preprocessed_data
    disposition = raw_df["koi_disposition"].astype(str).str.strip().str.upper()
    expected_count = int((disposition == "CANDIDATE").sum())
    assert len(X_cand) == expected_count


def test_train_lengths_match(
    preprocessed_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Test that X_train and y_train have matching lengths."""
    X_train, y_train, _ = preprocessed_data
    assert len(X_train) == len(y_train)


def test_no_nan_in_x_train(
    preprocessed_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Test that no NaN values remain in X_train after imputation."""
    X_train, _, _ = preprocessed_data
    assert X_train.isna().sum().sum() == 0


def test_no_nan_in_x_cand(
    preprocessed_data: tuple[pd.DataFrame, pd.Series, pd.DataFrame],
) -> None:
    """Test that no NaN values remain in X_cand after imputation."""
    _, _, X_cand = preprocessed_data
    assert X_cand.isna().sum().sum() == 0
