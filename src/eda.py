from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

try:
    from src.preprocess import clean_and_engineer_features, load_dataset
except ImportError:
    from preprocess import clean_and_engineer_features, load_dataset

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "data_yield.csv"
EDA_DIR = BASE_DIR / "artifacts" / "eda_plots"

def run_eda():
    EDA_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(DATA_PATH)
    df = clean_and_engineer_features(raw_df, is_training=True)
    sns.set_theme(style="whitegrid")

    # 1. Yield distribution (log scale to handle high-yield crops like Coconut)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.histplot(np.log1p(df["yield"]), bins=40, kde=True, color="#2e7d32", ax=ax)
    ax.set_title("Distribution of Log-Transformed Crop Yield (log1p)")
    ax.set_xlabel("log1p(Yield)")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "yield_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Top 12 crops by median yield
    top_crops = df.groupby("crop")["yield"].median().sort_values(ascending=False).head(12).index
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=df[df["crop"].isin(top_crops)],
        y="crop",
        x="yield",
        order=top_crops,
        ax=ax,
    )
    ax.set_xscale("log")
    ax.set_title("Yield Spread Across Top Crops (Log Scale)")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "crop_yield_boxplot.png", dpi=150)
    plt.close(fig)

    # 3. Correlation heatmap of soil, weather, inputs, and yield
    corr_cols = [
        "yield", "yield_lag_1", "fertilizer_per_ha", "pesticide_per_ha",
        "avg_temp_c", "total_rainfall", "avg_humidity", "N", "P", "K", "pH",
    ]
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="YlGnBu", ax=ax)
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 4. Rainfall vs Yield Trend (excluding extreme outliers for readability)
    q95 = df["yield"].quantile(0.95)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.scatterplot(
        data=df[df["yield"] <= q95].sample(min(2500, len(df)), random_state=42),
        x="total_rainfall",
        y="yield",
        hue="season",
        alpha=0.55,
        ax=ax,
    )
    ax.set_title("Total Rainfall vs. Crop Yield by Season (<= 95th Percentile)")
    fig.tight_layout()
    fig.savefig(EDA_DIR / "rainfall_vs_yield.png", dpi=150)
    plt.close(fig)

    print(f"Saved 4 EDA plots to {EDA_DIR}/")


if __name__ == "__main__":
    run_eda()