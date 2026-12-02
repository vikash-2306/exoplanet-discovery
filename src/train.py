"""Train the exoplanet classification model and save inference results.

Imports preprocessed Kepler KOI data, trains a HistGradientBoostingClassifier,
evaluates ROC-AUC on a held-out validation set, runs inference on unconfirmed
candidates, and serializes metrics + scatter plot data to JSON for the
frontend dashboard.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# Ensure the project root (parent of the src package) is on sys.path so that
# "from src.preprocess import ..." works whether run as "python src/train.py"
# or as a module from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.preprocess import preprocess

CSV_PATH = os.path.join("data", "kepler_koi.csv")
RESULTS_PATH = os.path.join("data", "results.json")
RANDOM_STATE = 0
TEST_SIZE = 0.20
MAX_ITER = 200
LEARNING_RATE = 0.1
HIGH_PROBABILITY_THRESHOLD = 0.9

# Feature column indices within X_train / X_cand (see FEATURE_COLUMNS in
# src/preprocess.py: 0=koi_period, 1=koi_depth, 2=koi_prad, ...).
PERIOD_COLUMN = 0  # koi_period
RADIUS_COLUMN = 2  # koi_prad


def load_data() -> Tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Load preprocessed training and candidate data.

    Returns:
        A tuple of (X_train, y_train, X_cand) sourced from src.preprocess.
    """
    return preprocess(CSV_PATH)


def train_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> HistGradientBoostingClassifier:
    """Initialize and train a HistGradientBoostingClassifier.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels (1=confirmed, 0=false positive).

    Returns:
        The fitted classifier.
    """
    model = HistGradientBoostingClassifier(
        random_state=RANDOM_STATE,
        learning_rate=LEARNING_RATE,
        max_iter=MAX_ITER,
    )
    model.fit(X_train, y_train)
    return model


def evaluate_model(
    model: HistGradientBoostingClassifier,
    X_val: pd.DataFrame,
    y_val: pd.Series,
) -> float:
    """Compute the ROC-AUC score on the validation set.

    Uses the probability of the positive class (class 1) for the AUC
    calculation, as required by roc_auc_score.

    Args:
        model: Fitted classifier with predict_proba.
        X_val: Validation feature matrix.
        y_val: Validation labels.

    Returns:
        The validation ROC-AUC score.
    """
    y_val_prob = model.predict_proba(X_val)[:, 1]
    return float(roc_auc_score(y_val, y_val_prob))


def predict_candidates(
    model: HistGradientBoostingClassifier, X_cand: pd.DataFrame
) -> np.ndarray:
    """Return class-1 (planet) probabilities for unconfirmed candidates.

    Args:
        model: Fitted classifier.
        X_cand: Candidate feature matrix (never used in training/validation).

    Returns:
        1-D array of probabilities for class 1.
    """
    return model.predict_proba(X_cand)[:, 1]


def build_scatter_data(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_cand: pd.DataFrame,
    candidate_probabilities: np.ndarray,
) -> Dict[str, List[Dict[str, float]]]:
    """Build scatter plot data split by class.

    Confirmed and false positive points come from X_train (split by label).
    Candidate points come from X_cand paired with their predicted
    probabilities. Coordinates use column 0 (koi_period) and column 2
    (koi_prad).

    Args:
        X_train: Training feature matrix.
        y_train: Training labels (1=confirmed, 0=false positive).
        X_cand: Candidate feature matrix.
        candidate_probabilities: Class-1 probabilities for each candidate.

    Returns:
        A dict with confirmed, false_positive, and candidates lists.
    """
    period = X_train.iloc[:, PERIOD_COLUMN].to_numpy(dtype=float)
    radius = X_train.iloc[:, RADIUS_COLUMN].to_numpy(dtype=float)
    labels = y_train.to_numpy(dtype=int)

    confirmed_mask = labels == 1
    false_positive_mask = labels == 0

    confirmed = [
        {"period": float(p), "radius": float(r)}
        for p, r in zip(period[confirmed_mask], radius[confirmed_mask])
    ]
    false_positive = [
        {"period": float(p), "radius": float(r)}
        for p, r in zip(period[false_positive_mask], radius[false_positive_mask])
    ]

    cand_period = X_cand.iloc[:, PERIOD_COLUMN].to_numpy(dtype=float)
    cand_radius = X_cand.iloc[:, RADIUS_COLUMN].to_numpy(dtype=float)
    candidates = [
        {"period": float(p), "radius": float(r), "probability": float(prob)}
        for p, r, prob in zip(cand_period, cand_radius, candidate_probabilities)
    ]

    return {
        "confirmed": confirmed,
        "false_positive": false_positive,
        "candidates": candidates,
    }


def save_results(
    auc: float,
    total_candidates: int,
    high_probability_count: int,
    candidate_probabilities: np.ndarray,
    scatter_data: Dict[str, List[Dict[str, float]]],
    path: str = RESULTS_PATH,
) -> None:
    """Save model metrics and scatter data to a JSON file.

    Args:
        auc: Validation ROC-AUC score.
        total_candidates: Number of unconfirmed candidates.
        high_probability_count: Candidates with probability > threshold.
        candidate_probabilities: Class-1 probabilities for all candidates.
        scatter_data: Scatter plot points by class.
        path: Output JSON file path.
    """
    results: Dict[str, Any] = {
        "auc": auc,
        "total_candidates": total_candidates,
        "high_probability_count": high_probability_count,
        "threshold": HIGH_PROBABILITY_THRESHOLD,
        "candidate_probabilities": candidate_probabilities.tolist(),
        "scatter_plot": scatter_data,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


def main() -> None:
    """Run the full training, evaluation, and inference pipeline.

    Splits training data 80/20 (random_state=0), trains the model, evaluates
    ROC-AUC on the validation set, infers probabilities for unconfirmed
    candidates, counts those above 0.9, and writes results to JSON.
    """
    X_train, y_train, X_cand = load_data()

    # 80% train / 20% validation split. CANDIDATE rows (X_cand) are excluded
    # entirely -- no data leakage into training or validation.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train, y_train, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    model = train_model(X_tr, y_tr)

    auc = evaluate_model(model, X_val, y_val)
    print(f"AUC: {auc:.6f}")

    candidate_probabilities = predict_candidates(model, X_cand)
    high_probability_count = int(
        np.sum(candidate_probabilities > HIGH_PROBABILITY_THRESHOLD)
    )
    print(f"High probability candidates (>0.9): {high_probability_count}")
    print(f"Total candidates: {len(candidate_probabilities)}")

    scatter_data = build_scatter_data(X_train, y_train, X_cand, candidate_probabilities)

    save_results(
        auc=auc,
        total_candidates=len(candidate_probabilities),
        high_probability_count=high_probability_count,
        candidate_probabilities=candidate_probabilities,
        scatter_data=scatter_data,
    )
    print(f"Saved results to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
