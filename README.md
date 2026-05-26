# 🌾 Ethiopian Food Price Prediction — ML Pipeline

> **WFP Market Price Data · 60,343 records · 96 Commodities · 128 Markets · 2000–2026**  
> Masters Program — Machine Learning Final Project · 2026

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-1.4%2B-orange?logo=scikit-learn)](https://scikit-learn.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.32%2B-red?logo=streamlit)](https://streamlit.io)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green)](https://xgboost.readthedocs.io)

---

## 📋 Project Overview

Food price volatility in Ethiopia directly impacts food security for millions of people. This project builds a full **machine learning pipeline** that predicts retail and wholesale food prices (ETB) across 128 Ethiopian markets and 96 commodity types, using 26 years of WFP market price data.

The project is deployed as a **Streamlit web application** where users can select a commodity, market, and forecast date to instantly predict the expected price.

### Results

| Metric | Value |
|---|---|
| Best Model | RandomForest (tuned) |
| Test R² | **0.872** — 87.2% of variance explained |
| Test RMSE | **1,245 ETB** average error |
| Test MAE | **668 ETB** median absolute error |
| Train R² | 0.966 (healthy gap — not severe overfitting) |

---

## 📁 Project Structure

```
food_price_prediction/
├── data/
│   └── wfp_food_prices_eth.csv      ← WFP price data (place here)
├── models/                           ← auto-created by train.py
│   ├── best_model.pkl                ← fitted sklearn Pipeline
│   ├── encoders.pkl                  ← LabelEncoders for Streamlit dropdowns
│   ├── feature_names.json            ← metadata, metrics, commodity lists
│   ├── training_report.txt           ← human-readable performance summary
│   ├── eda_report.png                ← 4-panel EDA chart
│   └── diagnostics.png               ← residuals + feature importance chart
├── train.py                          ← full 8-step ML pipeline
├── app.py                            ← Streamlit deployment app
└── requirements.txt                  ← Python dependencies
```

---

## ⚙️ Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model (runs all 8 pipeline steps)
```bash
python train.py
```
Expected runtime: **5–15 minutes** depending on hardware.  
This generates all artifacts in `models/`.

### 3. Launch the Streamlit app
```bash
streamlit run app.py
```
Opens at `http://localhost:8501`

---

## 🔬 ML Pipeline — 8 Steps

### Step 1 — Data Loading & Validation
Loads the CSV, validates dtypes, asserts no negative prices, reports missing values. The pipeline aborts early with a clear error message if data integrity fails. Only 5 rows have missing lat/lon (handled later by median imputation).

### Step 2 — Exploratory Data Analysis
Generates a 4-panel EDA report saved to `models/eda_report.png`:
- **Log price distribution** — prices span 5 orders of magnitude; log transform is essential
- **Median price by category** — pulses/nuts and livestock are far more expensive than vegetables
- **Annual trends for top 5 commodities** — livestock prices tripled 2020–2026 showing inflation acceleration
- **Wholesale vs Retail** — retail distribution is much wider and right-skewed

### Step 3 — Feature Engineering
Creates **17 new features** from the raw 16 columns:

| Group | Features | Why |
|---|---|---|
| Temporal | `year`, `month`, `quarter` | Captures inflation trends and seasonal cycles |
| Cyclic | `year_sin`, `year_cos` | Encodes month as continuous cyclic values so Jan ≈ Dec seasonally |
| Lag | `price_lag_1m`, `price_lag_3m`, `price_lag_12m` | Food prices follow momentum — the #1 predictive signal |
| Rolling mean | `price_roll_mean_3m/6m/12m` | Smoothed trend at multiple time horizons |
| Rolling std | `price_roll_std_3m/6m/12m` | Captures recent price volatility |
| Context | `price_vs_region_median` | Flags markets that are unusually cheap or expensive vs their region |

Rows without sufficient lag history (first ~3 months per commodity/market group) are dropped, leaving **54,069 rows** for modelling.

### Step 4 — Preprocessing Pipeline
A `sklearn.ColumnTransformer` with two sub-pipelines:

- **Numeric (17 features):** `SimpleImputer(strategy='median')` → `StandardScaler`
- **Categorical (6 features):** `SimpleImputer(strategy='most_frequent')` → `OrdinalEncoder(handle_unknown='use_encoded_value')`

`StandardScaler` is critical for Ridge regression — without it, high-magnitude features dominate the L2 penalty. `OrdinalEncoder` maps unknown values (new markets at prediction time) to `-1` to prevent crashes.

### Step 5 — Model Training & Comparison
All models are evaluated with **TimeSeriesSplit (5 folds)** to prevent future data leaking into training folds.

| Model | CV RMSE | Notes |
|---|---|---|
| Ridge | 6,881 ETB | Baseline linear model; cannot capture non-linear dynamics |
| GradientBoosting | 3,848 ETB | Strong 2nd; slower to train |
| XGBoost | 3,969 ETB | Explicit L1+L2 regularization; close to GB |
| **RandomForest ✓** | **3,619 ETB** | **Best CV score; wins selection** |

### Step 6 — Hyperparameter Tuning
Uses `HalvingRandomSearchCV` instead of `RandomizedSearchCV` — **3–5× faster** via the Successive Halving algorithm:
- Round 1: evaluates ~30 candidates on 10% of data
- Round 2: keeps top ⅓, uses 30% of data
- Round 3: final 3 candidates on 100% of data

Only the best candidate trains on the full dataset.

**Best tuned parameters:**
```
n_estimators=269 · max_depth=11 · min_samples_leaf=6 · min_samples_split=3 · max_features=0.50
Best CV RMSE: 3,164 ETB (improved from 3,619 ETB)
```

### Step 7 — Evaluation & Diagnostics
Generates `models/diagnostics.png` with:
- **Residuals vs Predicted** — errors cluster near 0 for prices < 10k ETB; larger errors for livestock are expected (few training samples at that range)
- **Top 15 Feature Importances** — `price_lag_1m` dominates at ~47% importance

### Step 8 — Save Artifacts
Saves everything needed for Streamlit deployment: model pickle, encoders, feature metadata JSON, and a text performance report.

---

## 🛡️ Regularization Techniques

Each model uses different regularization strategies to prevent overfitting:

### Ridge — L2 Penalty
Adds `λ·Σ(βᵢ²)` to the loss function. Large coefficients are "taxed", forcing the model to spread weight across all features. `StandardScaler` is essential — without it, high-magnitude features dominate the penalty.

### RandomForest — Structural Regularization
- `max_depth=11` — prevents trees from memorising individual training samples
- `min_samples_leaf=6` — forces each leaf to represent ≥6 real data points, smoothing predictions
- `max_features=0.5` — random column subsampling at each split, like ensemble dropout, reducing correlation between trees

### GradientBoosting — Shrinkage + Pruning
- `learning_rate` — multiplies each tree's contribution (shrinkage), the most important GB regularizer
- `subsample` — stochastic GB: trains each tree on a random row subset, like dropout for data
- `ccp_alpha` — cost-complexity pruning: an L1-style penalty that removes leaf nodes whose gain falls below a threshold

### XGBoost — Explicit L1 + L2 + Dropout
- `reg_lambda` (L2) — shrinks all leaf weight magnitudes
- `reg_alpha` (L1) — creates sparse trees by zeroing small weights
- `gamma` — minimum loss reduction required to make a split (sparsity control)
- `min_child_weight` — prevents splits on tiny/noisy groups
- `subsample` + `colsample_bytree` — row and column dropout

---

## 🌐 Streamlit App Features

- Sidebar: commodity selector, market selector, price type (Retail/Wholesale), prediction date
- **Predicted price (ETB)** with USD estimate and 95% confidence interval
- Model quality gauge (R²)
- Historical trend chart with prediction star plotted
- Market comparison bar chart (all markets for selected commodity)
- Monthly seasonal pattern chart with ±1 std band
- Model performance shown in sidebar footer

---

## 📊 Dataset

**Source:** [WFP VAM Food Prices](https://data.humdata.org/organization/wfp)  
**File:** `wfp_food_prices_eth.csv`  
**Shape:** 60,343 rows × 16 columns

Key columns:

| Column | Description |
|---|---|
| `date` | Price observation date (2000-01-15 to 2026-03-15) |
| `commodity` | Food item name (96 unique) |
| `market` | Market name (128 unique) |
| `admin1` | Regional state (11 regions) |
| `price` | Price in Ethiopian Birr (ETB) — **target variable** |
| `pricetype` | Retail or Wholesale |
| `latitude`, `longitude` | Market GPS coordinates |
| `category` | Food category (8 types) |

---

## 🔭 Limitations & Future Work

- **Heteroscedasticity:** Errors are larger for high-value items (livestock). A quantile regression or log-target model could reduce this.
- **LSTM / Prophet:** Deep learning or dedicated time-series models may capture longer seasonal cycles better.
- **External signals:** Adding rainfall index, food inflation CPI, or conflict indicators could improve accuracy during anomalous years.
- **Multi-step forecasting:** Current model predicts one date at a time. A rolling multi-step forecast (e.g. 3-month ahead) would be more actionable for food security planning.

---

## 🧰 Dependencies

```
scikit-learn>=1.4.0
numpy>=1.26.0
pandas>=2.1.0
scipy>=1.12.0
xgboost>=2.0.0
matplotlib>=3.8.0
seaborn>=0.13.0
streamlit>=1.32.0
plotly>=5.20.0
joblib>=1.3.0
```

---

## 📄 License

For academic use — Masters Program ML Final Project, 2026.  
Data © World Food Programme (WFP VAM).
