import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

try:
    from src.preprocess import (
        CATEGORICAL_COLS, GROUP_COLS, NUMERIC_COLS, TARGET_COL,
        clean_and_engineer_features, load_dataset,
    )
except ImportError:
    from preprocess import (
        CATEGORICAL_COLS, GROUP_COLS, NUMERIC_COLS, TARGET_COL,
        clean_and_engineer_features, load_dataset,
    )
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "data_yield.csv"
ARTIFACTS_DIR = Path("artifacts")
ARTIFACTS_DIR.mkdir(exist_ok=True)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ]
    )


def wrap_pipeline(regressor) -> TransformedTargetRegressor:
    pipe = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("regressor", regressor),
    ])
    return TransformedTargetRegressor(
        regressor=pipe, func=np.log1p, inverse_func=np.expm1
    )


def compute_metrics(y_true, y_pred) -> dict:
    y_pred = np.clip(y_pred, 0, None)
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def evaluate_walk_forward(model, df: pd.DataFrame, features: list[str], n_folds: int = 3) -> dict:
    years = sorted(df["year"].unique())
    test_years = years[-min(n_folds, max(1, len(years) - 2)):]
    rmses, maes, r2s = [], [], []

    for yr in test_years:
        tr = df[df["year"] < yr]
        va = df[df["year"] == yr]
        if tr.empty or va.empty:
            continue
        model.fit(tr[features], tr[TARGET_COL])
        m = compute_metrics(va[TARGET_COL], model.predict(va[features]))
        rmses.append(m["RMSE"])
        maes.append(m["MAE"])
        r2s.append(m["R2"])

    return {
        "RMSE_mean": float(np.mean(rmses)),
        "MAE_mean": float(np.mean(maes)),
        "R2_mean": float(np.mean(r2s)),
        "cv_years": [int(y) for y in test_years],
    }


def tune_model(base_model, param_dist: dict, X_train: pd.DataFrame, y_train: pd.Series):
    tscv = TimeSeriesSplit(n_splits=3)
    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=tscv,
        random_state=42,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    return search.best_estimator_, search.best_params_


def save_latest_lags(raw_df: pd.DataFrame):
    df = raw_df.sort_values(GROUP_COLS + ["year"]).copy()
    for col in GROUP_COLS:
        df[col] = df[col].astype(str).str.strip()

    latest = df.groupby(GROUP_COLS, as_index=False).tail(1)[
        GROUP_COLS + ["year", TARGET_COL] + (["production"] if "production" in df.columns else [])
    ].rename(columns={"year": "last_known_year", TARGET_COL: "yield_lag_1"})

    rolling3 = (
        df.groupby(GROUP_COLS)[TARGET_COL]
        .apply(lambda s: s.tail(3).mean())
        .reset_index(name="yield_rolling_3yr")
    )
    latest = latest.merge(rolling3, on=GROUP_COLS, how="left")
    latest["prod_lag_1"] = latest["production"] if "production" in latest.columns else np.nan
    latest = latest.drop(columns=[c for c in ["production"] if c in latest.columns])
    latest.to_csv(ARTIFACTS_DIR / "latest_lags.csv", index=False)


def compute_global_shap(fitted_model: TransformedTargetRegressor, X_sample: pd.DataFrame):
    pipe = fitted_model.regressor_
    pre = pipe.named_steps["preprocessor"]
    reg = pipe.named_steps["regressor"]

    X_trans = pre.transform(X_sample)
    feat_names = pre.get_feature_names_out()

    explainer = shap.TreeExplainer(reg)
    shap_vals = explainer.shap_values(X_trans)

    # Aggregate one-hot encoded categorical columns back to original feature names
    importance = {}
    mean_abs = np.abs(shap_vals).mean(axis=0)
    for raw_name, val in zip(feat_names, mean_abs):
        clean_name = raw_name.split("__", 1)[-1]
        for cat in CATEGORICAL_COLS:
            if clean_name.startswith(f"{cat}_"):
                clean_name = cat
                break
        importance[clean_name] = importance.get(clean_name, 0.0) + float(val)

    shap_df = (
        pd.DataFrame(list(importance.items()), columns=["feature", "mean_abs_shap"])
        .sort_values("mean_abs_shap", ascending=False)
    )
    shap_df.to_csv(ARTIFACTS_DIR / "global_shap.csv", index=False)


def build_crop_benchmarks(df: pd.DataFrame) -> dict:
    """Optimal rainfall & NPK baselines from top-25% yielding historical records per crop."""
    benchmarks = {}
    for crop, grp in df.groupby("crop"):
        q75 = grp[TARGET_COL].quantile(0.75)
        top = grp[grp[TARGET_COL] >= q75]
        benchmarks[crop] = {
            "optimal_rainfall": float(top["total_rainfall"].median()),
            "optimal_N": float(top["N"].median()),
            "optimal_P": float(top["P"].median()),
            "optimal_K": float(top["K"].median()),
            "median_yield": float(grp[TARGET_COL].median()),
        }
    return benchmarks


def main():
    raw_df = load_dataset(DATA_PATH)
    df = clean_and_engineer_features(raw_df, is_training=True)
    df = df.sort_values("year").reset_index(drop=True)
    save_latest_lags(raw_df)

    features = CATEGORICAL_COLS + NUMERIC_COLS
    years = sorted(df["year"].unique())
    holdout_cutoff = years[-min(2, max(1, len(years) // 5))]

    train_df = df[df["year"] < holdout_cutoff].copy()
    holdout_df = df[df["year"] >= holdout_cutoff].copy()
    print(f"Training years < {int(holdout_cutoff)} ({len(train_df)} rows) | "
          f"Holdout years >= {int(holdout_cutoff)} ({len(holdout_df)} rows)")

    candidates = {
        "RandomForest": (
            wrap_pipeline(RandomForestRegressor(random_state=42, n_jobs=-1)),
            {
                "regressor__regressor__n_estimators": [200, 300],
                "regressor__regressor__max_depth": [12, 18, None],
                "regressor__regressor__min_samples_leaf": [1, 2, 4],
            },
        ),
        "XGBoost": (
            wrap_pipeline(XGBRegressor(random_state=42, n_jobs=-1)),
            {
                "regressor__regressor__n_estimators": [300, 500],
                "regressor__regressor__learning_rate": [0.03, 0.05, 0.1],
                "regressor__regressor__max_depth": [4, 6, 8],
                "regressor__regressor__subsample": [0.8, 1.0],
            },
        ),
    }

    results = {}
    tuned_estimators = {}

    for name, (base_pipe, param_grid) in candidates.items():
        print(f"\nTuning {name}...")
        best_est, best_params = tune_model(
            base_pipe, param_grid, train_df[features], train_df[TARGET_COL]
        )
        cv_metrics = evaluate_walk_forward(best_est, train_df, features, n_folds=3)

        best_est.fit(train_df[features], train_df[TARGET_COL])
        holdout_metrics = compute_metrics(
            holdout_df[TARGET_COL], best_est.predict(holdout_df[features])
        )

        tuned_estimators[name] = best_est
        results[name] = {
            "best_params": best_params,
            "WalkForward_CV": cv_metrics,
            "Holdout_Test": holdout_metrics,
        }
        print(json.dumps(results[name], indent=2))

    # Select winner based on unseen Holdout RMSE
    best_name = min(results, key=lambda k: results[k]["Holdout_Test"]["RMSE"])
    print(f"\nSelected Best Model: {best_name}")

    # Refit winning model on 100% of historical data for production deployment
    final_model = tuned_estimators[best_name]
    final_model.fit(df[features], df[TARGET_COL])
    joblib.dump(final_model, ARTIFACTS_DIR / "best_model.joblib")

    # Global SHAP summary on sample
    sample_X = df[features].sample(min(400, len(df)), random_state=42)
    compute_global_shap(final_model, sample_X)

    # Quantile models for 90% Confidence Intervals
    for label, alpha in [("lower", 0.05), ("upper", 0.95)]:
        q_model = wrap_pipeline(
            XGBRegressor(
                objective="reg:quantileerror",
                quantile_alpha=alpha,
                n_estimators=400,
                learning_rate=0.05,
                max_depth=5,
                random_state=42,
                n_jobs=-1,
            )
        )
        q_model.fit(df[features], df[TARGET_COL])
        joblib.dump(q_model, ARTIFACTS_DIR / f"{label}_model.joblib")

    metadata = {
        "best_model": best_name,
        "holdout_start_year": int(holdout_cutoff),
        "last_training_year": int(df["year"].max()),
        "metrics": results,
        "crops": sorted(df["crop"].unique().tolist()),
        "seasons": sorted(df["season"].unique().tolist()),
        "states": sorted(df["state"].unique().tolist()),
        "crop_benchmarks": build_crop_benchmarks(df),
    }
    with open(ARTIFACTS_DIR / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Training complete. All artifacts saved to ./artifacts/")


if __name__ == "__main__":
    main()