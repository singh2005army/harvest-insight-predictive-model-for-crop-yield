from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from src.predict import (
    explain_single_prediction,
    load_artifacts,
    predict_future_with_ci,
    recommend_adjustments,
)

st.set_page_config(page_title="Harvest Insight Predictive Model for Crop Yield", layout="wide")
st.title("Explainable Harvest Insight & Resource Optimization")

_, _, _, _, global_shap, meta = load_artifacts()

with st.sidebar:
    st.header("Active Deployment Model")
    best = meta["best_model"]
    holdout = meta["metrics"][best]["Holdout_Test"]
    st.success(f"**{best}** (Tuned)")
    st.metric("Holdout R²", f"{holdout['R2']:.3f}")
    st.metric("Holdout RMSE", f"{holdout['RMSE']:.3f}")
    st.metric("Holdout MAE", f"{holdout['MAE']:.3f}")
    st.caption(f"Trained on records up to {meta['last_training_year']}")

tab1, tab2, tab3, tab4 = st.tabs([
    "Yield Forecast & Advice",
    "Model Comparison & SHAP",
    "EDA Insights",
    "Batch Prediction",
])

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        crop = st.selectbox("Crop", meta["crops"])
        season = st.selectbox("Season", meta["seasons"])
        state = st.selectbox("State", meta["states"])
        year = st.number_input(
            "Target Forecast Year",
            min_value=2000,
            max_value=2040,
            value=meta["last_training_year"] + 1,
        )
        area = st.number_input("Planned Area (hectares)", min_value=0.1, value=10.0)

    with c2:
        fertilizer = st.number_input("Planned Total Fertilizer (kg)", min_value=0.0, value=950.0)
        pesticide = st.number_input("Planned Total Pesticide (kg)", min_value=0.0, value=3.1)
        avg_temp_c = st.number_input("Expected Avg Temperature (°C)", value=23.5)
        total_rainfall = st.number_input("Expected Total Rainfall (mm)", min_value=0.0, value=1400.0)
        avg_humidity = st.number_input(
            "Expected Avg Humidity (%)",
            min_value=0.0,
            max_value=100.0,
            value=70.0,
        )

    with c3:
        N = st.number_input("Soil Nitrogen (N)", min_value=0.0, value=60.0)
        P = st.number_input("Soil Phosphorus (P)", min_value=0.0, value=18.0)
        K = st.number_input("Soil Potassium (K)", min_value=0.0, value=38.0)
        pH = st.number_input("Soil pH", min_value=3.0, max_value=10.0, value=5.88, step=0.05)

    if st.button("Predict Future Yield & Explain", type="primary"):
        sample = {
            "crop": crop,
            "year": year,
            "season": season,
            "state": state,
            "area": area,
            "fertilizer": fertilizer,
            "pesticide": pesticide,
            "avg_temp_c": avg_temp_c,
            "total_rainfall": total_rainfall,
            "avg_humidity": avg_humidity,
            "N": N,
            "P": P,
            "K": K,
            "pH": pH,
        }

        res = predict_future_with_ci(pd.DataFrame([sample])).iloc[0]

        st.subheader("Forecast Summary")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Predicted Yield (tonnes/ha)", f"{res['predicted_yield']:.3f}")
        m2.metric("Expected Total Production(tonnes)", f"{res['predicted_production']:.1f}")
        m3.metric("90% CI Lower", f"{res['ci_lower_90']:.3f}")
        m4.metric("90% CI Upper", f"{res['ci_upper_90']:.3f}")

        left, right = st.columns(2)
        with left:
            st.subheader("Why This Prediction? (Local SHAP Drivers)")
            shap_df = explain_single_prediction(sample).head(10)
            shap_df["Direction"] = shap_df["shap_impact_log_yield"].apply(
                lambda x: "Increases Yield" if x >= 0 else "Reduces Yield"
            )
            fig = px.bar(
                shap_df.sort_values("shap_impact_log_yield"),
                x="shap_impact_log_yield",
                y="feature",
                color="Direction",
                orientation="h",
                color_discrete_map={
                    "Increases Yield": "#2e7d32",
                    "Reduces Yield": "#c62828",
                },
                title="Top Feature Contributions (SHAP)",
            )
            st.plotly_chart(fig, use_container_width=True)

        with right:
            st.subheader("Recommended Resource & Irrigation Adjustments")

            recs = recommend_adjustments(sample)

            if recs:
                # Existing technical table
                st.dataframe(
                    pd.DataFrame(recs),
                    use_container_width=True,
                    hide_index=True,
                )

                st.divider()
                st.subheader("Detailed Field Advisory Report")

                crop_name = crop

                for rec in recs:
                    factor = rec.get("factor", "")
                    current = rec.get("current", 0)
                    optimal = rec.get("optimal", 0)

                    if factor.lower() == "rainfall":
                        diff = optimal - current

                        if diff > 0:
                            st.warning(
                                f"""
🌧 **Rainfall Advisory**

For **{crop_name}**, high-yield farms in our historical data typically received around
**{optimal:.0f} mm** of rainfall.

The current forecast is **{current:.0f} mm**, which is about
**{diff:.0f} mm lower** than the ideal level.

**What this means:**
- The crop may experience water stress during important growth stages.
- Yield could be lower than expected if rainfall remains insufficient.

**Suggested Action:**
- Plan supplemental irrigation if available.
- Avoid long dry periods during flowering and grain-filling stages.
- Monitor soil moisture regularly.
                                """
                            )

                    elif factor == "N":
                        st.info(
                            f"""
🌱 **Nitrogen Advisory**

The current Nitrogen (N) level is **{current:.1f}**.

Historical analysis of high-performing **{crop_name}** fields shows an average
Nitrogen level of approximately **{optimal:.1f}**.

**What this means:**
- Nitrogen strongly affects leaf growth and crop development.
- Lower nitrogen availability may reduce final yield.

**Suggested Action:**
- Consider increasing Nitrogen fertilizer application.
- Apply in split doses if possible for better nutrient utilization.
                            """
                        )

                    elif factor == "P":
                        st.info(
                            f"""
🌾 **Phosphorus Advisory**

Current Phosphorus (P) level: **{current:.1f}**
Recommended benchmark: **{optimal:.1f}**

**What this means:**
- Phosphorus supports root development and crop establishment.
- Insufficient phosphorus can limit plant growth early in the season.

**Suggested Action:**
- Consider balanced phosphorus supplementation.
- Ensure proper soil incorporation during field preparation.
                            """
                        )

                    elif factor == "K":
                        st.info(
                            f"""
🍃 **Potassium Advisory**

Current Potassium (K) level: **{current:.1f}**
Recommended benchmark: **{optimal:.1f}**

**What this means:**
- Potassium improves stress tolerance and crop quality.
- Low potassium can affect plant health and productivity.

**Suggested Action:**
- Increase potassium application if feasible.
- Follow local agronomic recommendations.
                            """
                        )

                st.success(
                    f"""
✅ **Summary**

Based on historical records and the trained machine learning model,
the predicted yield for **{crop_name}** is approximately
**{res['predicted_yield']:.2f} per hectare**.

The model expects actual yield to fall between
**{res['ci_lower_90']:.2f}** and **{res['ci_upper_90']:.2f}**
with 90% confidence.

Following the recommendations above may help bring field conditions
closer to those observed in high-yield historical farms.
                    """
                )

            else:
                st.success(
                    f"""
✅ **Field Advisory Report**

The soil nutrients, rainfall forecast, and environmental conditions are already
close to the levels observed in high-yield historical **{crop}** farms.

The model predicts a yield of approximately
**{res['predicted_yield']:.2f} per hectare**.

No major resource adjustments are currently recommended.

Continue normal crop management practices and monitor weather conditions
throughout the growing season.
                    """
                )

with tab2:
    st.subheader("Model Comparison: Random Forest vs. XGBoost")
    rows = []
    for model_name, stats in meta["metrics"].items():
        rows.append({
            "Model": model_name,
            "Walk-Forward CV RMSE": round(stats["WalkForward_CV"]["RMSE_mean"], 4),
            "Walk-Forward CV MAE": round(stats["WalkForward_CV"]["MAE_mean"], 4),
            "Walk-Forward CV R²": round(stats["WalkForward_CV"]["R2_mean"], 4),
            "Holdout RMSE": round(stats["Holdout_Test"]["RMSE"], 4),
            "Holdout MAE": round(stats["Holdout_Test"]["MAE"], 4),
            "Holdout R²": round(stats["Holdout_Test"]["R2"], 4),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Global Feature Importance (SHAP)")
    fig_g = px.bar(
        global_shap.sort_values("mean_abs_shap"),
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Global Mean |SHAP| Impact Across Dataset",
    )
    st.plotly_chart(fig_g, use_container_width=True)

with tab3:
    st.subheader("Exploratory Data Analysis")
    eda_dir = Path("artifacts/eda_plots")
    plots = sorted(eda_dir.glob("*.png"))
    if plots:
        for i in range(0, len(plots), 2):
            cols = st.columns(2)
            for col, p in zip(cols, plots[i:i + 2]):
                col.image(str(p), use_container_width=True)
    else:
        st.warning("Run `python -m src.eda` to generate EDA plots.")

with tab4:
    st.subheader("Batch Prediction for Farmers & Extension Agents")
    uploaded = st.file_uploader(
        "Upload Future Field Data (CSV or Parquet)",
        type=["csv", "parquet"],
    )
    if uploaded is not None:
        df_up = (
            pd.read_parquet(uploaded)
            if uploaded.name.endswith(".parquet")
            else pd.read_csv(uploaded)
        )
        preds_df = predict_future_with_ci(df_up)
        st.dataframe(preds_df.head(50), use_container_width=True)
        st.download_button(
            "Download Predictions CSV",
            preds_df.to_csv(index=False).encode("utf-8"),
            file_name="future_yield_predictions.csv",
            mime="text/csv",
        )