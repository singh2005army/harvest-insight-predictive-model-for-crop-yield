import numpy as np
import pandas as pd

TARGET_COL = "yield"
GROUP_COLS = ["state", "crop", "season"]
CATEGORICAL_COLS = ["crop", "season", "state"]
NUMERIC_COLS = [
    "area",
    "fertilizer_per_ha",
    "pesticide_per_ha",
    "avg_temp_c",
    "total_rainfall",
    "avg_humidity",
    "N",
    "P",
    "K",
    "pH",
    "npk_ratio_n_p",
    "yield_lag_1",
    "yield_rolling_3yr",
    "prod_lag_1",
]


def load_dataset(path: str) -> pd.DataFrame:
    if str(path).lower().endswith(".parquet"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    alias_prefixes = {
        "avg_temp_c": ["avg_temp", "temp"],
        "total_rainfall": ["total_rain", "rain"],
        "avg_humidity": ["avg_hum", "hum"],
    }
    for canonical, prefixes in alias_prefixes.items():
        if canonical not in df.columns:
            for col in df.columns:
                if any(col.lower().startswith(p) for p in prefixes):
                    df = df.rename(columns={col: canonical})
                    break
    return df


def add_historical_lags(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only lags per (state, crop, season)."""
    df = df.sort_values(GROUP_COLS + ["year"]).copy()
    grp = df.groupby(GROUP_COLS, group_keys=False)

    df["yield_lag_1"] = grp[TARGET_COL].shift(1)
    df["yield_rolling_3yr"] = grp[TARGET_COL].transform(
        lambda s: s.shift(1).rolling(window=3, min_periods=1).mean()
    )
    df["prod_lag_1"] = grp["production"].shift(1) if "production" in df.columns else np.nan

    crop_medians = df.groupby("crop")[TARGET_COL].transform("median")
    df["yield_lag_1"] = df["yield_lag_1"].fillna(crop_medians)
    df["yield_rolling_3yr"] = df["yield_rolling_3yr"].fillna(df["yield_lag_1"])
    df["prod_lag_1"] = df["prod_lag_1"].fillna(df["yield_lag_1"] * df["area"])
    return df


def clean_and_engineer_features(df: pd.DataFrame, is_training: bool = True) -> pd.DataFrame:
    df = standardize_columns(df)

    for col in CATEGORICAL_COLS:
        if col in df.columns:
            df[col] = df[col].astype(str).str.strip()

    df["area"] = pd.to_numeric(df["area"], errors="coerce").clip(lower=1e-3)
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce")

    if "fertilizer_per_ha" not in df.columns and "fertilizer" in df.columns:
        df["fertilizer_per_ha"] = pd.to_numeric(df["fertilizer"], errors="coerce") / df["area"]
    if "pesticide_per_ha" not in df.columns and "pesticide" in df.columns:
        df["pesticide_per_ha"] = pd.to_numeric(df["pesticide"], errors="coerce") / df["area"]

    df["npk_ratio_n_p"] = pd.to_numeric(df["N"], errors="coerce") / (
        pd.to_numeric(df["P"], errors="coerce") + 1e-3
    )

    if is_training:
        df = df.dropna(subset=[TARGET_COL, "year"])
        df = df[df[TARGET_COL] >= 0]
        df = add_historical_lags(df)
        if "production" in df.columns:
            df = df.drop(columns=["production"])

    for col in NUMERIC_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(df[col].median())

    return df