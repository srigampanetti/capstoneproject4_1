import json
import pandas as pd

print("========== MODEL COMPARISON ==========")

rf_metrics  = json.load(open("results/rf_baseline_metrics.json"))
lgb_metrics = json.load(open("results/lightgbm_baseline_metrics.json"))

metrics = ["MAE", "RMSE", "R2", "median_absolute_error",
           "training_time_seconds", "inference_time_seconds"]

labels = {
    "MAE": "MAE",
    "RMSE": "RMSE",
    "R2": "R2",
    "median_absolute_error": "Median Absolute Error",
    "training_time_seconds": "Training Time (s)",
    "inference_time_seconds": "Inference Time (s)"
}

rows = []
for m in metrics:
    rf_val  = rf_metrics[m]
    lgb_val = lgb_metrics[m]
    diff    = lgb_val - rf_val
    pct_chg = (diff / abs(rf_val)) * 100 if rf_val != 0 else float("nan")
    rows.append({
        "Metric":            labels[m],
        "RandomForest":      rf_val,
        "LightGBM":          lgb_val,
        "Difference (LGB-RF)": diff,
        "PctChange (%)":     round(pct_chg, 2)
    })

comparison_df = pd.DataFrame(rows)

print(comparison_df.to_string(index=False))

comparison_df.to_csv("results/model_comparison.csv", index=False)
print("\nSaved to results/model_comparison.csv")

# Summary text
print("\n========== SUMMARY ==========")
print(f"RF  MAE : {rf_metrics['MAE']:>18,.2f}")
print(f"LGB MAE : {lgb_metrics['MAE']:>18,.2f}")
print(f"RF  R2  : {rf_metrics['R2']:>18.6f}")
print(f"LGB R2  : {lgb_metrics['R2']:>18.6f}")
print(f"RF  Train Time : {rf_metrics['training_time_seconds']:>10.2f} s")
print(f"LGB Train Time : {lgb_metrics['training_time_seconds']:>10.2f} s")
