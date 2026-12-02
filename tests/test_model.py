"""Tests for the model training and inference results.

Verifies that the validation AUC exceeds the required threshold, that the
high-probability candidate count is within a valid range, and that the
candidate probability array aligns with the total candidate count.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_ROOT / "data" / "results.json"


@pytest.fixture(scope="module")
def results() -> dict:
    """Load the model results JSON once for the whole test module."""
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def test_auc_above_threshold(results: dict) -> None:
    """Test that the validation AUC is greater than 0.95."""
    assert results["auc"] > 0.95


def test_high_probability_count_positive(results: dict) -> None:
    """Test that there is at least one high-probability candidate (>0.9)."""
    assert results["high_probability_count"] > 0


def test_high_probability_count_less_than_total(results: dict) -> None:
    """Test that the high-probability count is less than total candidates."""
    assert results["high_probability_count"] < results["total_candidates"]


def test_candidate_probabilities_length_matches_total(results: dict) -> None:
    """Test that candidate_probabilities has the same length as total_candidates."""
    assert len(results["candidate_probabilities"]) == results["total_candidates"]
