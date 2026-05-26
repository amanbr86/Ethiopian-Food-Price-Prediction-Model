"""
Ethiopian Food Price Prediction — Full ML Pipeline
====================================================
WFP Market Price Data · 2000-2026 · 60k rows · 96 commodities

Pipeline steps
--------------
1. Data loading & validation
2. Exploratory data analysis (EDA)
3. Feature engineering
4. Preprocessing pipeline (sklearn)
5. Model training & comparison
6. Hyperparameter tuning (RandomizedSearchCV + TimeSeriesCV)
7. Evaluation & diagnostics
8. Save artifacts (model, encoders, metadata)

Usage
-----
    python train.py

Outputs (written to ./models/)
-------------------------------
    best_model.pkl        — fitted sklearn Pipeline
    encoders.pkl          — LabelEncoders dict for Streamlit
    feature_names.json    — ordered feature list
    training_report.txt   — performance summary
"""

import os
import json
import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler, OrdinalEncoder, LabelEncoder
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor, GradientBoostingRegressor
)
from sklearn.model_selection import (
    RandomizedSearchCV, TimeSeriesSplit, cross_val_score
)
from sklearn.metrics import (
    root_mean_squared_error, mean_absolute_error, r2_score
)
from scipy.stats import randint, uniform

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
DATA_PATH   = "data/wfp_food_prices_eth.csv"
MODEL_DIR   = "models"
TARGET_COL  = "price"          # ETB price
N_CV_SPLITS = 5
RANDOM_SEED = 42
os.makedirs(MODEL_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# STEP 1 — Data loading & validation
# ─────────────────────────────────────────────
def step1_load_and_validate(path: str) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 1 — Data loading & validation")
    print("=" * 60)

    df = pd.read_csv(path)
    print(f"  Shape         : {df.shape}")
    print(f"  Date range    : {df['date'].min()} → {df['date'].max()}")
    print(f"  Commodities   : {df['commodity'].nunique()}")
    print(f"  Markets       : {df['market'].nunique()}")
    print(f"  Regions       : {df['admin1'].nunique()}")
    print(f"  Price types   : {df['pricetype'].unique().tolist()}")
    print(f"\n  Missing values:\n{df.isnull().sum()[df.isnull().sum() > 0]}")

    # Validation assertions
    assert df[TARGET_COL].notnull().all(),  "Target column has nulls — abort"
    assert (df[TARGET_COL] > 0).all(),      "Negative/zero prices found — abort"
    assert "date" in df.columns,            "Date column missing"

    print("  ✓ Validation passed")
    return df


# ─────────────────────────────────────────────
# STEP 2 — Exploratory data analysis
# ─────────────────────────────────────────────
def step2_eda(df: pd.DataFrame) -> None:
    print("\n" + "=" * 60)
    print("STEP 2 — Exploratory data analysis")
    print("=" * 60)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("Ethiopian Food Prices — EDA", fontsize=14, fontweight="bold")

    # 2a — Price distribution (log scale)
    ax = axes[0, 0]
    ax.hist(np.log1p(df[TARGET_COL]), bins=60, color="#534AB7", edgecolor="white",
            linewidth=0.4, alpha=0.85)
    ax.set_title("Log price distribution (ETB)")
    ax.set_xlabel("log(price + 1)")
    ax.set_ylabel("Count")

    # 2b — Median price by category
    ax = axes[0, 1]
    cat_median = (
        df.groupby("category")[TARGET_COL]
        .median().sort_values(ascending=True)
    )
    ax.barh(cat_median.index, cat_median.values, color="#1D9E75")
    ax.set_title("Median price by category (ETB)")
    ax.set_xlabel("Median price")

    # 2c — Monthly average price trend (top 5 commodities)
    ax = axes[1, 0]
    df_ts = df.copy()
    df_ts["date"] = pd.to_datetime(df_ts["date"])
    df_ts["year_month"] = df_ts["date"].dt.to_period("Y")
    top5 = df.groupby("commodity")[TARGET_COL].median().nlargest(5).index
    for comm in top5:
        series = (
            df_ts[df_ts["commodity"] == comm]
            .groupby("year_month")[TARGET_COL]
            .median()
        )
        ax.plot(series.index.astype(str), series.values,
                label=comm, linewidth=1.2, alpha=0.85)
    ax.set_title("Annual median price — top 5 commodities")
    ax.set_xlabel("Year")
    ax.set_ylabel("Median price (ETB)")
    ax.legend(fontsize=7, ncol=2)
    tick_step = max(1, len(ax.get_xticklabels()) // 8)
    ax.set_xticks(ax.get_xticks()[::tick_step])
    ax.tick_params(axis="x", rotation=45)

    # 2d — Wholesale vs Retail price comparison
    ax = axes[1, 1]
    for ptype, color in zip(["Wholesale", "Retail"], ["#534AB7", "#D85A30"]):
        subset = df[df["pricetype"] == ptype][TARGET_COL]
        ax.hist(np.log1p(subset), bins=50, alpha=0.6,
                label=ptype, color=color, edgecolor="white", linewidth=0.3)
    ax.set_title("Wholesale vs Retail — log price")
    ax.set_xlabel("log(price + 1)")
    ax.legend()

    plt.tight_layout()
    eda_path = os.path.join(MODEL_DIR, "eda_report.png")
    plt.savefig(eda_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"  EDA plots saved → {eda_path}")

    # Print key stats
    print(f"\n  Price stats (ETB):")
    print(df[TARGET_COL].describe().to_string())
    print(f"\n  Top 5 highest-priced commodities (median ETB):")
    print(
        df.groupby("commodity")[TARGET_COL]
        .median().nlargest(5).to_string()
    )


# ─────────────────────────────────────────────
# STEP 3 — Feature engineering
# ─────────────────────────────────────────────
def step3_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    print("\n" + "=" * 60)
    print("STEP 3 — Feature engineering")
    print("=" * 60)

    df = df.copy()

    # Parse date
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["commodity", "market", "pricetype", "date"]).reset_index(drop=True)

    # Temporal features
    df["year"]    = df["date"].dt.year
    df["month"]   = df["date"].dt.month
    df["quarter"] = df["date"].dt.quarter
    df["year_sin"] = np.sin(2 * np.pi * df["month"] / 12)   # seasonality
    df["year_cos"] = np.cos(2 * np.pi * df["month"] / 12)

    # Group key for lag/rolling features
    grp_key = ["commodity", "market", "pricetype"]

    # Lag features (1-month, 3-month, 12-month)
    for lag in [1, 3, 12]:
        col = f"price_lag_{lag}m"
        df[col] = df.groupby(grp_key)[TARGET_COL].shift(lag)

    # Rolling statistics
    for window in [3, 6, 12]:
        df[f"price_roll_mean_{window}m"] = (
            df.groupby(grp_key)[TARGET_COL]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"price_roll_std_{window}m"] = (
            df.groupby(grp_key)[TARGET_COL]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())
        )

    # Price relative to regional median (market context feature)
    region_median = (
        df.groupby(["admin1", "commodity", "year", "month"])[TARGET_COL]
        .transform("median")
    )
    df["price_vs_region_median"] = df[TARGET_COL] / (region_median + 1e-9)

    # Log-transform target (makes residuals more Gaussian)
    df["log_price"] = np.log1p(df[TARGET_COL])

    # Summary
    new_cols = [c for c in df.columns if c not in pd.read_csv(DATA_PATH, nrows=1).columns]
    print(f"  New features created  : {len(new_cols)}")
    print(f"  New feature names     : {new_cols}")
    print(f"  Rows before drop NaN  : {len(df)}")

    # Drop rows where lag features are NaN (first N months per group)
    df = df.dropna(subset=["price_lag_1m", "price_lag_3m"]).reset_index(drop=True)
    print(f"  Rows after drop NaN   : {len(df)}")

    return df


# ─────────────────────────────────────────────
# STEP 4 — Preprocessing pipeline
# ─────────────────────────────────────────────
def step4_build_preprocessor(cat_features: list, num_features: list) -> ColumnTransformer:
    print("\n" + "=" * 60)
    print("STEP 4 — Building sklearn preprocessing pipeline")
    print("=" * 60)

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler",  StandardScaler()),
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(
            handle_unknown="use_encoded_value",
            unknown_value=-1
        )),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer,  num_features),
            ("cat", categorical_transformer, cat_features),
        ],
        remainder="drop",
    )

    print(f"  Numeric features  ({len(num_features)}): {num_features}")
    print(f"  Categorical feats ({len(cat_features)}): {cat_features}")
    return preprocessor


# ─────────────────────────────────────────────
# STEP 5 — Model training & comparison
# ─────────────────────────────────────────────
def step5_train_and_compare(
    X_train, y_train,
    preprocessor: ColumnTransformer,
) -> dict:
    print("\n" + "=" * 60)
    print("STEP 5 — Model training & comparison")
    print("=" * 60)

    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)

    models = {
        "Ridge": Ridge(alpha=10.0),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, n_jobs=-1, random_state=RANDOM_SEED
        ),
        "GradientBoosting": GradientBoostingRegressor(
            n_estimators=200, learning_rate=0.1,
            max_depth=5, random_state=RANDOM_SEED
        ),
    }

    # Try XGBoost if available
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=300, learning_rate=0.05,
            max_depth=6, subsample=0.8, colsample_bytree=0.8,
            n_jobs=-1, random_state=RANDOM_SEED, verbosity=0
        )
        print("  XGBoost available — added to comparison")
    except ImportError:
        print("  XGBoost not installed — skipping (pip install xgboost)")

    results = {}
    for name, model in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])
        scores = cross_val_score(
            pipe, X_train, y_train,
            cv=tscv, scoring="neg_root_mean_squared_error",
            n_jobs=-1
        )
        rmse_scores = -scores
        results[name] = {
            "model": model,
            "pipe":  pipe,
            "cv_rmse_mean": rmse_scores.mean(),
            "cv_rmse_std":  rmse_scores.std(),
        }
        print(
            f"  {name:<22} CV RMSE: {rmse_scores.mean():.2f} "
            f"± {rmse_scores.std():.2f}"
        )

    best_name = min(results, key=lambda k: results[k]["cv_rmse_mean"])
    print(f"\n  ✓ Best model (CV): {best_name}")
    return results, best_name


# ─────────────────────────────────────────────
# STEP 6 — Hyperparameter tuning
# ─────────────────────────────────────────────
def step6_tune_best_model(
    best_name: str,
    best_model,
    preprocessor: ColumnTransformer,
    X_train, y_train,
) -> Pipeline:
    print("\n" + "=" * 60)
    print(f"STEP 6 — Hyperparameter tuning ({best_name})")
    print("=" * 60)

    tscv = TimeSeriesSplit(n_splits=N_CV_SPLITS)

    param_spaces = {
        "Ridge": {
            "model__alpha": uniform(0.01, 100),
        },
        "RandomForest": {
            "model__n_estimators":      randint(100, 500),
            "model__max_depth":         randint(5, 30),
            "model__min_samples_split": randint(2, 20),
            "model__min_samples_leaf":  randint(1, 10),
            "model__max_features":      uniform(0.3, 0.7),
        },
        "GradientBoosting": {
            "model__n_estimators":  randint(100, 400),
            "model__learning_rate": uniform(0.02, 0.2),
            "model__max_depth":     randint(3, 8),
            "model__subsample":     uniform(0.6, 0.4),
        },
        "XGBoost": {
            "model__n_estimators":    randint(100, 500),
            "model__learning_rate":   uniform(0.01, 0.2),
            "model__max_depth":       randint(3, 10),
            "model__subsample":       uniform(0.5, 0.5),
            "model__colsample_bytree":uniform(0.5, 0.5),
        },
    }

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", best_model),
    ])

    param_space = param_spaces.get(best_name, {})
    if not param_space:
        print("  No tuning space defined — using defaults")
        pipe.fit(X_train, y_train)
        return pipe

    search = RandomizedSearchCV(
        pipe,
        param_distributions=param_space,
        n_iter=30,
        cv=tscv,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        random_state=RANDOM_SEED,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"  Best CV RMSE   : {-search.best_score_:.2f}")
    print(f"  Best params    : {search.best_params_}")
    return search.best_estimator_


# ─────────────────────────────────────────────
# STEP 7 — Evaluation & diagnostics
# ─────────────────────────────────────────────
def step7_evaluate(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cat_features: list,
    num_features: list,
    best_name: str,
) -> dict:
    print("\n" + "=" * 60)
    print("STEP 7 — Evaluation & diagnostics")
    print("=" * 60)

    y_pred_train = pipeline.predict(X_train)
    y_pred_test  = pipeline.predict(X_test)

    metrics = {
        "train": {
            "RMSE": root_mean_squared_error(y_train, y_pred_train),
            "MAE":  mean_absolute_error(y_train, y_pred_train),
            "R2":   r2_score(y_train, y_pred_train),
        },
        "test": {
            "RMSE": root_mean_squared_error(y_test, y_pred_test),
            "MAE":  mean_absolute_error(y_test, y_pred_test),
            "R2":   r2_score(y_test, y_pred_test),
        },
    }

    print(f"\n  {'Metric':<8}  {'Train':>10}  {'Test':>10}")
    print("  " + "-" * 32)
    for m in ["RMSE", "MAE", "R2"]:
        print(
            f"  {m:<8}  {metrics['train'][m]:>10.2f}  "
            f"{metrics['test'][m]:>10.2f}"
        )

    # Residual plot + feature importance
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(f"Model diagnostics — {best_name}", fontsize=13, fontweight="bold")

    # Residuals vs predicted
    ax = axes[0]
    residuals = y_test - y_pred_test
    ax.scatter(y_pred_test, residuals, alpha=0.2, s=6, color="#534AB7")
    ax.axhline(0, color="#D85A30", linewidth=1.2, linestyle="--")
    ax.set_xlabel("Predicted price (ETB)")
    ax.set_ylabel("Residual (actual − predicted)")
    ax.set_title("Residuals vs Predicted")

    # Feature importance (tree models only)
    ax = axes[1]
    model_step = pipeline.named_steps["model"]
    all_features = num_features + cat_features

    if hasattr(model_step, "feature_importances_"):
        importances = model_step.feature_importances_
        n = min(len(importances), len(all_features))
        feat_imp = pd.Series(importances[:n], index=all_features[:n])
        feat_imp = feat_imp.nlargest(15).sort_values()
        feat_imp.plot.barh(ax=ax, color="#1D9E75")
        ax.set_title("Top 15 feature importances")
        ax.set_xlabel("Importance")
    elif hasattr(model_step, "coef_"):
        coef = pd.Series(
            np.abs(model_step.coef_)[:len(all_features)],
            index=all_features[:len(model_step.coef_)]
        ).nlargest(15).sort_values()
        coef.plot.barh(ax=ax, color="#1D9E75")
        ax.set_title("Top 15 |coefficients|")
    else:
        ax.text(0.5, 0.5, "Feature importance\nnot available",
                ha="center", va="center", transform=ax.transAxes)

    plt.tight_layout()
    diag_path = os.path.join(MODEL_DIR, "diagnostics.png")
    plt.savefig(diag_path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"\n  Diagnostics plot saved → {diag_path}")

    return metrics


# ─────────────────────────────────────────────
# STEP 8 — Save artifacts
# ─────────────────────────────────────────────
def step8_save_artifacts(
    pipeline: Pipeline,
    df: pd.DataFrame,
    cat_features: list,
    num_features: list,
    best_name: str,
    metrics: dict,
) -> None:
    print("\n" + "=" * 60)
    print("STEP 8 — Saving artifacts")
    print("=" * 60)

    # Save pipeline
    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"  ✓ Model saved          → {model_path}")

    # Save LabelEncoders for Streamlit dropdowns
    encoders = {}
    for col in ["commodity", "market", "admin1", "category", "pricetype", "unit"]:
        le = LabelEncoder()
        le.fit(df[col].dropna().astype(str))
        encoders[col] = le

    enc_path = os.path.join(MODEL_DIR, "encoders.pkl")
    with open(enc_path, "wb") as f:
        pickle.dump(encoders, f)
    print(f"  ✓ Encoders saved       → {enc_path}")

    # Save feature metadata
    meta = {
        "model_name":    best_name,
        "cat_features":  cat_features,
        "num_features":  num_features,
        "all_features":  num_features + cat_features,
        "target":        TARGET_COL,
        "test_rmse":     round(metrics["test"]["RMSE"], 4),
        "test_mae":      round(metrics["test"]["MAE"],  4),
        "test_r2":       round(metrics["test"]["R2"],   4),
        "commodities":   sorted(df["commodity"].unique().tolist()),
        "markets":       sorted(df["market"].unique().tolist()),
        "regions":       sorted(df["admin1"].dropna().unique().tolist()),
        "price_types":   sorted(df["pricetype"].unique().tolist()),
        "categories":    sorted(df["category"].unique().tolist()),
        "date_min":      df["date"].astype(str).min(),
        "date_max":      df["date"].astype(str).max(),
    }
    meta_path = os.path.join(MODEL_DIR, "feature_names.json")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  ✓ Metadata saved       → {meta_path}")

    # Human-readable training report
    report_path = os.path.join(MODEL_DIR, "training_report.txt")
    with open(report_path, "w") as f:
        f.write("Ethiopian Food Price Prediction — Training Report\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Best model      : {best_name}\n")
        f.write(f"Training rows   : —\n")
        f.write(f"Test RMSE       : {metrics['test']['RMSE']:.2f} ETB\n")
        f.write(f"Test MAE        : {metrics['test']['MAE']:.2f} ETB\n")
        f.write(f"Test R²         : {metrics['test']['R2']:.4f}\n")
    print(f"  ✓ Report saved         → {report_path}")


# ─────────────────────────────────────────────
# MAIN ORCHESTRATOR
# ─────────────────────────────────────────────
def main():
    print("\n" + "█" * 60)
    print("  ETHIOPIAN FOOD PRICE PREDICTION — ML PIPELINE")
    print("█" * 60)

    # ── Step 1: Load ─────────────────────────
    df_raw = step1_load_and_validate(DATA_PATH)

    # ── Step 2: EDA ──────────────────────────
    step2_eda(df_raw)

    # ── Step 3: Feature engineering ──────────
    df = step3_feature_engineering(df_raw)

    # ── Define feature sets ───────────────────
    cat_features = [
        "commodity", "market", "admin1",
        "category", "pricetype", "unit",
    ]
    num_features = [
        "year", "month", "quarter",
        "year_sin", "year_cos",
        "latitude", "longitude",
        "price_lag_1m", "price_lag_3m", "price_lag_12m",
        "price_roll_mean_3m", "price_roll_mean_6m", "price_roll_mean_12m",
        "price_roll_std_3m",  "price_roll_std_6m",  "price_roll_std_12m",
        "price_vs_region_median",
    ]

    # Ensure all columns exist after feature engineering
    available_num = [c for c in num_features if c in df.columns]
    available_cat = [c for c in cat_features if c in df.columns]

    X = df[available_num + available_cat]
    y = df[TARGET_COL]

    # Time-based train/test split (80/20 chronological)
    split_idx = int(len(df) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    print(f"\n  Train set: {len(X_train)} rows | Test set: {len(X_test)} rows")

    # ── Step 4: Preprocessor ─────────────────
    preprocessor = step4_build_preprocessor(available_cat, available_num)

    # ── Step 5: Compare models ───────────────
    results, best_name = step5_train_and_compare(
        X_train, y_train, preprocessor
    )

    # ── Step 6: Tune best model ───────────────
    best_pipeline = step6_tune_best_model(
        best_name,
        results[best_name]["model"],
        step4_build_preprocessor(available_cat, available_num),  # fresh preprocessor
        X_train, y_train,
    )

    # ── Step 7: Evaluate ─────────────────────
    metrics = step7_evaluate(
        best_pipeline, X_test, y_test,
        X_train, y_train,
        available_cat, available_num,
        best_name,
    )

    # ── Step 8: Save ─────────────────────────
    df_for_meta = df_raw.copy()
    df_for_meta["date"] = pd.to_datetime(df_for_meta["date"])
    step8_save_artifacts(
        best_pipeline, df_for_meta,
        available_cat, available_num,
        best_name, metrics,
    )

    print("\n" + "█" * 60)
    print("  PIPELINE COMPLETE — Ready to deploy with app.py")
    print("█" * 60 + "\n")


if __name__ == "__main__":
    main()