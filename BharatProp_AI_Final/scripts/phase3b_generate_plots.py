"""
phase3b_generate_plots.py  -  Generate genuine Phase 3B evaluation charts via Plotly

Saves interactive standalone HTML visualizations to results/phase3b_v1/plots/
using Plotly (already installed in venv; zero extra dependencies required).
Also generates a clean summary JSON listing all generated artifacts.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = PROJECT_ROOT / "results" / "phase3b_v1"
HIST_DIR = PROJECT_ROOT / "results"
PLOT_DIR = RES_DIR / "plots"


def save_fig(fig, filename: str, manifest: list):
    out_path = PLOT_DIR / filename
    fig.write_html(str(out_path), include_plotlyjs="cdn")
    manifest.append(filename)
    print(f"  Saved {out_path.name}")


def main():
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    print("=" * 70)
    print("PHASE 3B - GENERATING EVALUATION VISUALIZATIONS (PLOTLY)")
    print("=" * 70)

    preds_df = pd.read_csv(RES_DIR / "lightgbm_tuned_test_predictions.csv", low_memory=False)
    comp_df = pd.read_csv(RES_DIR / "model_comparison_phase3b.csv")
    city_df = pd.read_csv(RES_DIR / "lightgbm_error_by_city.csv")
    band_df = pd.read_csv(RES_DIR / "lightgbm_error_by_price_band.csv")
    fi_df = pd.read_csv(RES_DIR / "lightgbm_tuned_feature_importance.csv")

    # 1. Actual vs Predicted (random 5,000-row sample for crisp rendering, capped axes at 99th pct)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(preds_df), size=min(5000, len(preds_df)), replace=False)
    sdf = preds_df.iloc[sample_idx].copy()
    sdf["actual_lakh"] = sdf["actual_price"] / 1e5
    sdf["pred_lakh"] = sdf["predicted_price"] / 1e5
    cap = float(sdf["actual_lakh"].quantile(0.99))

    fig1 = px.scatter(
        sdf[sdf["actual_lakh"] <= cap],
        x="actual_lakh", y="pred_lakh",
        color="city", opacity=0.45,
        labels={"actual_lakh": "Actual Listing Price (₹ Lakh)", "pred_lakh": "Predicted Price (₹ Lakh)"},
        title="Actual vs Predicted Listing Price (Phase 3B Tuned LightGBM, n=5,000 sample, <= p99)",
    )
    fig1.add_trace(go.Scatter(x=[0, cap], y=[0, cap], mode="lines", name="Ideal y=x", line=dict(color="#0F2942", dash="dash")))
    fig1.update_layout(template="plotly_white", height=540)
    save_fig(fig1, "01_actual_vs_predicted.html", manifest)

    # 2. Residual Distribution (clipped view to p1..p99 for readability, full range noted)
    res_lakh = preds_df["residual"] / 1e5
    lo, hi = float(res_lakh.quantile(0.01)), float(res_lakh.quantile(0.99))
    fig2 = px.histogram(
        res_lakh[(res_lakh >= lo) & (res_lakh <= hi)],
        nbins=80,
        labels={"value": "Residual: Actual - Predicted (₹ Lakh)"},
        title=f"Residual Distribution (p1={lo:.1f}L to p99={hi:.1f}L; median={res_lakh.median():.2f}L)",
        color_discrete_sequence=["#0F766E"],
    )
    fig2.add_vline(x=0, line_dash="dash", line_color="#DC2626")
    fig2.update_layout(template="plotly_white", showlegend=False, height=480)
    save_fig(fig2, "02_residual_distribution.html", manifest)

    # 3. Model Performance Comparison (MAE, Median AE, RMSE in Lakh)
    c_plot = comp_df.copy()
    c_plot["MAE (₹L)"] = c_plot["MAE_Raw_INR"] / 1e5
    c_plot["Median AE (₹L)"] = c_plot["Median_AE_Raw_INR"] / 1e5
    c_plot["RMSE (₹L)"] = c_plot["RMSE_Raw_INR"] / 1e5
    fig3 = px.bar(
        c_plot, x="Model", y=["MAE (₹L)", "Median AE (₹L)", "RMSE (₹L)"],
        barmode="group", text_auto=".2f",
        title="Phase 3B Honest Holdout Comparison (Zero Leakage, Raw Predictions, ₹ Lakh)",
        color_discrete_sequence=["#0F2942", "#0F766E", "#D97706"],
    )
    fig3.update_layout(template="plotly_white", yaxis_title="Error (₹ Lakh)", height=500)
    save_fig(fig3, "03_model_performance_comparison.html", manifest)

    # 4. Error by City
    ce = city_df.sort_values("MAE", ascending=False).copy()
    ce["MAE (₹L)"] = ce["MAE"] / 1e5
    ce["Median AE (₹L)"] = ce["Median_AE"] / 1e5
    fig4 = px.bar(
        ce, x="city", y=["MAE (₹L)", "Median AE (₹L)"],
        barmode="group", text_auto=".1f",
        title="Phase 3B Tuned LightGBM Error by Dataset City Label (₹ Lakh)",
        color_discrete_sequence=["#0F2942", "#10B981"],
    )
    fig4.update_layout(template="plotly_white", xaxis_title="City Label", yaxis_title="Error (₹ Lakh)", height=500)
    save_fig(fig4, "04_error_by_city.html", manifest)

    # 5. Error by Price Band
    order = ["<25L", "25-50L", "50L-1Cr", "1-2Cr", "2-5Cr", ">5Cr"]
    be = band_df.copy()
    be["price_band"] = pd.Categorical(be["price_band"], categories=order, ordered=True)
    be = be.sort_values("price_band")
    be["MAE (₹L)"] = be["MAE"] / 1e5
    be["Median AE (₹L)"] = be["Median_AE"] / 1e5
    fig5 = px.bar(
        be, x="price_band", y=["MAE (₹L)", "Median AE (₹L)"],
        barmode="group", text_auto=".1f",
        title="Phase 3B Tuned LightGBM Error by Price Segment (₹ Lakh)",
        color_discrete_sequence=["#0F2942", "#0F766E"],
    )
    fig5.update_layout(template="plotly_white", xaxis_title="Actual Price Band", yaxis_title="Error (₹ Lakh)", height=480)
    save_fig(fig5, "05_error_by_price_band.html", manifest)

    # 6. Top 20 Feature Importance
    top20 = fi_df.head(20).iloc[::-1]
    fig6 = px.bar(
        top20, x="importance", y="feature", orientation="h",
        title="Top 20 Feature Importances (Phase 3B Tuned LightGBM, Split Count)",
        color_discrete_sequence=["#0F766E"],
    )
    fig6.update_layout(template="plotly_white", height=600)
    save_fig(fig6, "06_feature_importance.html", manifest)

    # 7. Before vs After Leakage Correction Comparison
    old_comp = pd.read_csv(HIST_DIR / "final_model_comparison.csv")
    old_mae_row = old_comp[old_comp["Metric"] == "MAE"].iloc[0]
    old_r2_row = old_comp[old_comp["Metric"] == "R2"].iloc[0]
    old_med_row = old_comp[old_comp["Metric"] == "Median Absolute Error"].iloc[0]

    def get_new(label, col):
        return float(comp_df[comp_df["Model"] == label][col].iloc[0])

    ba_rows = [
        {"Model": "RF Baseline", "Split": "Original (Leaky)", "MAE (₹L)": float(old_mae_row["RF_Baseline"]) / 1e5, "MedAE (₹L)": float(old_med_row["RF_Baseline"]) / 1e5, "R2": float(old_r2_row["RF_Baseline"])},
        {"Model": "RF Baseline", "Split": "Phase 3B (Leak-Free)", "MAE (₹L)": get_new("Random Forest Baseline", "MAE_Raw_INR") / 1e5, "MedAE (₹L)": get_new("Random Forest Baseline", "Median_AE_Raw_INR") / 1e5, "R2": get_new("Random Forest Baseline", "R2_Raw")},
        {"Model": "LGB Baseline", "Split": "Original (Leaky)", "MAE (₹L)": float(old_mae_row["LGB_Baseline"]) / 1e5, "MedAE (₹L)": float(old_med_row["LGB_Baseline"]) / 1e5, "R2": float(old_r2_row["LGB_Baseline"])},
        {"Model": "LGB Baseline", "Split": "Phase 3B (Leak-Free)", "MAE (₹L)": get_new("LightGBM Baseline", "MAE_Raw_INR") / 1e5, "MedAE (₹L)": get_new("LightGBM Baseline", "Median_AE_Raw_INR") / 1e5, "R2": get_new("LightGBM Baseline", "R2_Raw")},
        {"Model": "LGB Tuned", "Split": "Original (Leaky)", "MAE (₹L)": float(old_mae_row["LGB_Tuned"]) / 1e5, "MedAE (₹L)": float(old_med_row["LGB_Tuned"]) / 1e5, "R2": float(old_r2_row["LGB_Tuned"])},
        {"Model": "LGB Tuned", "Split": "Phase 3B (Leak-Free)", "MAE (₹L)": get_new("LightGBM Tuned (Phase 3B)", "MAE_Raw_INR") / 1e5, "MedAE (₹L)": get_new("LightGBM Tuned (Phase 3B)", "Median_AE_Raw_INR") / 1e5, "R2": get_new("LightGBM Tuned (Phase 3B)", "R2_Raw")},
    ]
    ba_df = pd.DataFrame(ba_rows)
    ba_df.to_csv(RES_DIR / "before_vs_after_leakage_comparison.csv", index=False)

    fig7 = px.bar(
        ba_df, x="Model", y="MAE (₹L)", color="Split", barmode="group", text_auto=".2f",
        title="Before vs After Leakage Correction — Holdout MAE (₹ Lakh, Lower is Better)",
        color_discrete_sequence=["#DC2626", "#0F766E"],
    )
    fig7.update_layout(template="plotly_white", height=480)
    save_fig(fig7, "07_before_vs_after_leakage.html", manifest)

    (PLOT_DIR / "plots_manifest.json").write_text(json.dumps({"plots": manifest}, indent=2), encoding="utf-8")
    print(f"Generated {len(manifest)} plots in {PLOT_DIR}")


if __name__ == "__main__":
    main()
