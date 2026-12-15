# 🌌 Exoplanet Discovery: Kepler KOI Classification Pipeline

A machine learning pipeline that classifies Kepler Objects of Interest (KOIs) as confirmed planets or false positives, and ranks unconfirmed candidates by their probability of being a real planet. Built on real NASA Kepler telescope data with a Scikit-Learn gradient boosting model and an interactive Plotly dashboard.

## 📊 Project Overview

This pipeline downloads the NASA Kepler KOI Cumulative Table, preprocesses the data (feature selection, missing value imputation), trains a `HistGradientBoostingClassifier` on confirmed planets vs. false positives, and evaluates unconfirmed candidates. Results are served through a Flask web dashboard with live Plotly visualizations.

**Final Model Performance:**
| Metric | Value |
|--------|-------|
| Validation ROC-AUC | 0.9500 |
| Unconfirmed candidates analyzed | 1,977 |
| High-probability candidates (>0.9) | 170 |

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-Learn (`HistGradientBoostingClassifier`, `roc_auc_score`, `train_test_split`) |
| Backend | Flask |
| Frontend | HTML, Vanilla JavaScript, Plotly.js (via CDN) |
| Testing | Pytest |
| Linting/Formatting | Ruff |

## 🔬 Machine Learning Approach

### Feature Selection
Six numeric features were selected from the KOI table for modeling:
- `koi_period` — Orbital period (days)
- `koi_depth` — Transit depth
- `koi_prad` — Planet radius (Earth radii)
- `koi_teq` — Equilibrium temperature
- `koi_insol` — Insolation flux
- `koi_model_snr` — Detection signal-to-noise ratio

Text/ID columns were dropped. Any feature column with >20% missing values was removed; remaining NaNs were imputed with the column median.

### Class Balance
The training set contains 2,748 confirmed planets (label 1) and 4,839 false positives (label 0) — a ratio of roughly 1:1.8. No resampling or class-weighting was applied; the gradient boosting classifier handles the imbalance natively.

### Baseline Comparison (Future Work)
A logistic regression baseline has not yet been implemented. Planned next step: train a `LogisticRegression` with `random_state=0` on the same 80/20 split and compare ROC-AUC against the gradient boosting model to quantify the lift from the ensemble method.

### Reproducibility
All random operations (train/validation split, model initialization) use `random_state=0`. CANDIDATE rows are completely excluded from training and validation — no data leakage.

## 📁 Project Structure

```
exoplanet-discovery/
├── README.md
├── AGENTS.md
├── app.py                      # Flask application factory
├── requirements.txt            # Python dependencies
├── .gitignore
├── data/
│   ├── kepler_koi.csv          # NASA dataset (gitignored)
│   └── results.json            # Model outputs (generated)
├── src/
│   ├── __init__.py
│   ├── download_data.py        # NASA TAP API downloader
│   ├── preprocess.py           # Data cleaning & train/cand split
│   └── train.py                # Model training & inference
├── templates/
│   └── dashboard.html          # Dark-themed Plotly dashboard
├── static/
│   └── dashboard.js            # Fetch-driven chart rendering
└── tests/
    ├── __init__.py
    ├── test_preprocess.py      # Preprocessing tests
    └── test_model.py           # Model & inference tests
```

## 🚀 Quick Start

### 1. Clone and install dependencies

```bash
git clone <your-repo-url>
cd exoplanet-discovery

python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # macOS/Linux

pip install -r requirements.txt
```

### 2. Run the full pipeline

```bash
# Step 1: Download NASA Kepler KOI data
python src/download_data.py

# Step 2: Train the model and generate results
python src/train.py

# Step 3: Start the dashboard
python app.py
# Visit http://127.0.0.1:5000
```

### 3. Run tests

```bash
pytest tests/ -v
```

### 4. Lint and format

```bash
ruff check . && ruff format .
```

## 📸 Screenshots

![Exoplanet Discovery Dashboard](docs/screenshots/dashboard-screenshot.jpeg)

**Live Demo:** _(coming soon — deploy to Render, Railway, or similar)_

## 📄 Data Source

Public data from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/) — Kepler KOI Cumulative Table.

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It uses publicly available NASA Kepler data. The model classifies KOIs but does not confirm new exoplanet discoveries. Results should not be used for astronomical research without independent verification.
