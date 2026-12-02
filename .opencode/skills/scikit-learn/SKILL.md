---
name: scikit-learn
description: Scikit-learn ML specialist for classification, regression, preprocessing, and model evaluation.
---

# Scikit-learn

This skill provides comprehensive guidance for machine learning tasks using scikit-learn, the industry-standard Python library for classical machine learning. Use this skill for classification, regression, clustering, dimensionality reduction, preprocessing, model evaluation, and building production-ready ML pipelines.

## Installation

Install the PyPI package `scikit-learn` (not the deprecated `sklearn` package on PyPI). Import in code as `sklearn`.

```
uv pip install "scikit-learn>=1.7"
```

## Key Best Practices

- Set `random_state` explicitly for reproducibility in all random operations (train/test splits, model initialization)
- Use `train_test_split` with `random_state` for reproducible data splits
- For gradient boosting classification, use `HistGradientBoostingClassifier` with explicit `random_state` and `max_iter`
- Evaluate classification models using `roc_auc_score` from `sklearn.metrics`
- Ensure no data leakage by strictly separating training and inference datasets
