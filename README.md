# 🌌 Exoplanet Discovery

A machine learning pipeline that uses real NASA Kepler telescope data to identify new exoplanet candidates. The system trains a gradient boosting model on confirmed planets and false positives, then ranks unconfirmed candidates by their probability of being a real planet. Results are visualized on an interactive Plotly dashboard.

## 📊 Project Overview

The Exoplanet Discovery pipeline downloads the NASA Kepler KOI (Kepler Object of Interest) Cumulative Table, preprocesses the data, trains a Scikit-Learn `HistGradientBoostingClassifier`, and serves the results through a Flask web dashboard.

**Final Model Performance:**
- **Validation ROC-AUC:** 0.9500
- **Unconfirmed candidates analyzed:** 1,977
- **High-probability candidates (>0.9):** 170

## 🛠️ Tech Stack

| Layer | Technology |
|-------|------------|
| Language | Python 3.10+ |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-Learn (`HistGradientBoostingClassifier`, `roc_auc_score`) |
| Backend | Flask |
| Frontend | HTML, Vanilla JavaScript, Plotly.js (via CDN) |
| Testing | Pytest |
| Linting/Formatting | Ruff |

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

### 4. Run tests

```bash
pytest tests/ -v
```

### 5. Lint and format

```bash
ruff check . && ruff format .
```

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

## 🔬 Machine Learning Approach

- **Model:** `HistGradientBoostingClassifier(random_state=0, learning_rate=0.1, max_iter=200)`
- **Training data:** Confirmed planets (label 1) and false positives (label 0) from the NASA KOI table
- **Validation:** 80/20 train/validation split with `random_state=0`
- **Metric:** ROC-AUC score on the validation set
- **Inference:** Class-1 probabilities for all `CANDIDATE` rows (held out from training — no data leakage)
- **Reproducibility:** All random operations use `random_state=0`

## 📄 License

This project uses public data from the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/).

## ⚠️ Disclaimer

This project is for **educational and portfolio purposes only**. It uses publicly available NASA Kepler data. The model predictions are not scientifically validated exoplanet discoveries and should not be used for astronomical research without further verification.
