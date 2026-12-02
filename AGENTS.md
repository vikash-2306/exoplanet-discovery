# AGENTS.md — Exoplanet Discovery Project (End-to-End Specification)

This is the master onboarding guide for AI coding agents. It contains the full architecture, business logic, and step-by-step implementation details for the project. Read this entire document before writing code or creating files.

---

## 1. Project Objective
Build a machine learning pipeline that uses real NASA Kepler telescope data (KOI Table) to identify new exoplanet candidates. The system will train a gradient boosting model on confirmed planets and false positives, then rank unconfirmed candidates by their probability of being a real planet. The results will be visualized on a web dashboard.

**Target Output:** A model achieving an AUC ~0.984, successfully identifying ~349 high-probability (>0.9) candidates from the unconfirmed pool.

---

## 2. Tech Stack
- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (`HistGradientBoostingClassifier`, `roc_auc_score`, `train_test_split`)
- **Backend API:** Flask (serving JSON data to the frontend)
- **Frontend UI:** HTML, Vanilla JavaScript, Plotly.js (via CDN)
- **Testing:** Pytest
- **Linting:** Ruff

---

## 3. Project Structure
```text
exoplanet-discovery/
├── AGENTS.md                    # This file
├── app.py                       # Flask web server and API routes
├── requirements.txt             # Python dependencies
├── data/
│   └── kepler_koi.csv           # NASA dataset (script-downloaded, gitignored)
├── src/
│   ├── __init__.py
│   ├── download_data.py         # Fetches NASA KOI data
│   ├── preprocess.py            # Cleans data, handles NaNs, splits train/cand
│   ├── train.py                 # Trains model, calculates AUC, runs inference
│   └── constants.py             # Configuration (random state, thresholds, paths)
├── templates/
│   └── dashboard.html           # Main dashboard UI
├── static/
│   └── dashboard.js             # Plotly.js chart rendering and API fetching
└── tests/
    ├── __init__.py
    ├── test_preprocess.py       # Tests for data cleaning and splitting
    └── test_model.py            # Tests for model accuracy and inference logic
```

## 4. End-to-End Implementation Instructions

### Phase 1: Data Acquisition (src/download_data.py)

Write a script that downloads the NASA Kepler KOI Cumulative Table.

The data can be pulled directly from the NASA Exoplanet Archive API (TAP) or downloaded as a CSV.

Save the raw dataset to data/kepler_koi.csv.

Do not commit this CSV to Git; ensure data/ is in .gitignore.

### Phase 2: Preprocessing (src/preprocess.py)

Load the CSV using Pandas.

Labels: Look at the koi_disposition column.

- Map CONFIRMED to 1.
- Map FALSE POSITIVE to 0.
- Isolate CANDIDATE rows into a separate dataframe (df_cand). These are for inference only.

Features: Select relevant numeric columns such as: koi_period, koi_depth, koi_prad (planet radius), koi_teq (equilibrium temp), koi_insol, koi_model_snr. Drop text/ID columns.

Missing Values:

- Drop any feature columns where >20% of the data is missing.
- Fill remaining NaNs in numeric columns with the median value of that column.

Output: Return X_train, y_train (from confirmed/false positive rows) and X_cand (from candidate rows).

### Phase 3: Modeling & Inference (src/train.py)

Import X_train, y_train, X_cand from preprocess.py.

Split X_train and y_train into 80% training and 20% validation sets (use random_state=0).

Initialize and train a HistGradientBoostingClassifier(random_state=0, max_iter=100).

Evaluate the model on the validation set using roc_auc_score. Print the AUC.

Use model.predict_proba(X_cand) to get the probability that each unconfirmed candidate is a planet (extract the probability of class 1).

Filter the candidates where probability > 0.9. Count them and print the result.

Save the necessary outputs (AUC, candidate probabilities, scatter plot data) to a JSON file or return them for the Flask app to consume.

### Phase 4: Backend & Frontend (app.py, templates/, static/)

Flask App: Create app.py with a route / that renders the dashboard and an API route /api/results that returns the JSON data (metrics, scatter plot points, and the candidate histogram bins).

Dashboard Layout:

- A dark-themed UI similar to a data science dashboard.
- Top header with three large metric cards: AUC Score, High-Probability Candidates (>90%), and Total Signals.
- Two charts side-by-side (using Plotly.js):

  - Left Chart: Scatter plot of Planet Radius (Earth radii) vs. Orbital Period (days). Color points differently for Confirmed, False Positive, and Candidate.
  - Right Chart: Histogram showing the distribution of the model's predicted probabilities for the unconfirmed candidates.

Data Fetching: Use fetch() in dashboard.js to pull from /api/results and render the Plotly charts dynamically. Do not hardcode data.

## 5. Command Reference

Before marking any task complete, these commands must run successfully:

```bash
# 1. Download Data
python src/download_data.py

# 2. Run Preprocessing & Training (and check AUC)
python src/train.py

# 3. Start the Web Dashboard
python app.py
# (Visit http://127.0.0.1:5000)

# 4. Lint & Format
ruff check . && ruff format .

# 5. Run Tests
pytest tests/ -v
```

## 6. Strict Rules & Constraints

- **Reproducibility:** Every random operation (train/test split, model initialization) MUST use random_state=0.
- **No Deep Learning:** Strictly use Scikit-Learn's HistGradientBoostingClassifier. Do not use TensorFlow or PyTorch.
- **No Data Leakage:** Ensure CANDIDATE rows are completely excluded from the training and validation sets.
- **No Hardcoding:** The dashboard must be driven by the dynamic output of the model, not hardcoded values from the reference image.
- **Code Style:** Use type hints for all function signatures. Include a docstring for every public function explaining its inputs and outputs.

## 7. Definition of Done

A feature or phase is complete when:

- [ ] Code follows the folder structure and modularity rules.
- [ ] python src/train.py runs successfully and outputs an AUC > 0.95.
- [ ] The Flask app serves the dashboard correctly.
- [ ] The frontend shows the dynamic metrics and Plotly charts without JS errors.
- [ ] ruff check . passes.
- [ ] pytest tests/ -v passes all tests.
