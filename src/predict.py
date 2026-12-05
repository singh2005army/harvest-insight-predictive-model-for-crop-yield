import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import shap

try:
    from src.preprocess import (
        CATEGORICAL_COLS, GROUP_COLS, NUMERIC_COLS,
        clean_and_engineer_features, load_dataset,
    )
except ImportError:
    from preprocess import (
        CATEGORICAL_COLS, GROUP_COLS, NUMERIC_COLS,
        clean_and_engineer_features, load_dataset,
    )

ARTIFACTS_DIR = Path("artifacts")


def load_artifacts():
    model = joblib.load(ARTIFACTS_DIR / "best_model.joblib")
    lower = joblib.load(ARTIFACTS_DIR / "lower_model.joblib")
    upper = joblib.load(ARTIFACTS_DIR / "upper_model.joblib")
    lags = pd.read_csv(ARTIFACTS_DIR / "latest_lags.csv")
    global_shap = pd.read_csv(ARTIFACTS_DIR / "global_shap.csv")
    with open(ARTIFACTS_DIR / "metadata.json") as f:
        meta = json.load(f)
    return model, lower, upper, lags, global_shap, meta


def attach_latest_lags(df_future: pd.DataFrame, lags: pd.DataFrame, meta: dict) -> pd.DataFrame:
    df = df_future.copy()
    for col in GROUP_COLS:
        df[col] = df[col].astype(str).str.strip()

    df = df.merge(
        lags[GROUP_COLS + ["yield_lag_1", "yield_rolling_3yr", "prod_lag_1"]],
        on=GROUP_COLS,
        how="left",
    )
    fallback = df["crop"].map(
        {c: v["median_yield"] for c, v in meta["crop_benchmarks"].items()}
    ).fillna(1.0)

    df["yield_lag_1"] = df["yield_lag_1"].fillna(fallback)
    df["yield_rolling_3yr"] = df["yield_rolling_3yr"].fillna(df["yield_lag_1"])
    df["prod_lag_1"] = df["prod_lag_1"].fillna(df["yield_lag_1"] * df["area"])
    return df


def predict_future_with_ci(df_future: pd.DataFrame) -> pd.DataFrame:
    model, lower, upper, lags, _, meta = load_artifacts()
    df_lagged = attach_latest_lags(df_future, lags, meta)
    df_clean = clean_and_engineer_features(df_lagged, is_training=False)

    X = df_clean[CATEGORICAL_COLS + NUMERIC_COLS]
    pred = np.clip(model.predict(X), 0, None)
    lo = np.clip(lower.predict(X), 0, None)
    hi = np.clip(upper.predict(X), 0, None)

    out = df_future.copy()
    out["predicted_yield"] = pred
    out["predicted_production"] = pred * df_clean["area"].values
    out["ci_lower_90"] = np.minimum(lo, pred)
    out["ci_upper_90"] = np.maximum(hi, pred)
    return out


def explain_single_prediction(row_dict: dict) -> pd.DataFrame:
    """Compute local SHAP contributions for one farm input."""
    model, _, _, lags, _, meta = load_artifacts()
    df_lagged = attach_latest_lags(pd.DataFrame([row_dict]), lags, meta)
    df_clean = clean_and_engineer_features(df_lagged, is_training=False)
    X = df_clean[CATEGORICAL_COLS + NUMERIC_COLS]

    pipe = model.regressor_
    pre = pipe.named_steps["preprocessor"]
    reg = pipe.named_steps["regressor"]

    X_trans = pre.transform(X)
    feat_names = pre.get_feature_names_out()
    explainer = shap.TreeExplainer(reg)
    shap_vals = explainer.shap_values(X_trans)[0]

    grouped = {}
    for raw_name, s_val in zip(feat_names, shap_vals):
        clean_name = raw_name.split("__", 1)[-1]
        for cat in CATEGORICAL_COLS:
            if clean_name.startswith(f"{cat}_"):
                clean_name = cat
                break
        grouped[clean_name] = grouped.get(clean_name, 0.0) + float(s_val)

    exp_df = pd.DataFrame([
        {"feature": k, "shap_impact_log_yield": v} for k, v in grouped.items()
    ])
    exp_df["abs_impact"] = exp_df["shap_impact_log_yield"].abs()
    return exp_df.sort_values("abs_impact", ascending=False).drop(columns=["abs_impact"])


def recommend_adjustments(row_dict: dict) -> list[dict]:
    """Generate fertilizer, soil NPK/pH, and irrigation recommendations."""
    model, _, _, lags, _, meta = load_artifacts()
    base_df = clean_and_engineer_features(
        attach_latest_lags(pd.DataFrame([row_dict]), lags, meta), is_training=False
    )
    features = CATEGORICAL_COLS + NUMERIC_COLS
    base_pred = float(model.predict(base_df[features])[0])

    recs = []
    # 1. Model-guided nutrient & fertilizer optimization
    for col, multipliers in {
        "N": [0.85, 1.15, 1.30],
        "P": [0.85, 1.15, 1.30],
        "K": [0.85, 1.15, 1.30],
        "fertilizer_per_ha": [0.90, 1.10, 1.20],
    }.items():
        best_val = float(base_df[col].iloc[0])
        best_gain = 0.0
        for mult in multipliers:
            cand = base_df.copy()
            cand[col] = cand[col] * mult
            if col in ("N", "P"):
                cand["npk_ratio_n_p"] = cand["N"] / (cand["P"] + 1e-3)
            gain = float(model.predict(cand[features])[0]) - base_pred
            if gain > best_gain:
                best_gain = gain
                best_val = float(cand[col].iloc[0])

        if best_gain > 0.01 * max(base_pred, 0.1):
            recs.append({
                "Category": "Nutrient / Input",
                "Parameter": col,
                "Current": f"{float(base_df[col].iloc[0]):.2f}",
                "Recommended": f"{best_val:.2f}",
                "Action / Expected Effect": f"+{best_gain:.4f} yield/ha",
            })

    # 2. Irrigation guidance based on top-quartile crop rainfall benchmark
    crop_name = str(row_dict["crop"]).strip()
    bench = meta["crop_benchmarks"].get(crop_name)
    if bench:
        rain = float(base_df["total_rainfall"].iloc[0])
        opt_rain = bench["optimal_rainfall"]
        if rain < 0.85 * opt_rain:
            deficit = opt_rain - rain
            recs.append({
                "Category": "Irrigation",
                "Parameter": "Water Supply (Rainfall Deficit)",
                "Current": f"{rain:.0f} mm",
                "Recommended": f"~{opt_rain:.0f} mm",
                "Action / Expected Effect": f"Schedule supplemental irrigation (~{deficit:.0f} mm deficit)",
            })
        elif rain > 1.25 * opt_rain:
            recs.append({
                "Category": "Irrigation",
                "Parameter": "Drainage (Excess Rainfall)",
                "Current": f"{rain:.0f} mm",
                "Recommended": f"~{opt_rain:.0f} mm",
                "Action / Expected Effect": "Ensure field drainage to prevent waterlogging & nutrient leaching",
            })

    # 3. Soil pH guardrail
    ph = float(base_df["pH"].iloc[0])
    if ph < 5.5:
        recs.append({
            "Category": "Soil Health",
            "Parameter": "Soil pH (Acidic)",
            "Current": f"{ph:.2f}",
            "Recommended": "6.0 - 6.5",
            "Action / Expected Effect": "Apply agricultural lime to unlock P and N uptake",
        })
    elif ph > 7.8:
        recs.append({
            "Category": "Soil Health",
            "Parameter": "Soil pH (Alkaline)",
            "Current": f"{ph:.2f}",
            "Recommended": "6.5 - 7.5",
            "Action / Expected Effect": "Apply gypsum / organic compost to balance alkalinity",
        })

    return recs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Future crop yield prediction CLI")
    PROJECT_ROOT = Path(__file__).resolve().parent.parent
    parser.add_argument("--input",default=str(PROJECT_ROOT / "data" / "data_yield.csv"),help="Input CSV or Parquet path")
    parser.add_argument("--output", default="predictions.csv", help="Output CSV path")
    args = parser.parse_args()

    df_in = load_dataset(args.input)
    df_out = predict_future_with_ci(df_in)
    df_out.to_csv(args.output, index=False)
    print(f"Saved {len(df_out)} future predictions to {args.output}")