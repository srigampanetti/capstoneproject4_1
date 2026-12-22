"""
57_compare_final_models.py
Three-model comparison: RF baseline | LightGBM baseline | LightGBM tuned
Does NOT retrain anything – reads saved JSON metric files.
"""
import json
import pandas as pd

print("========== FINAL THREE-MODEL COMPARISON ==========")

rf   = json.load(open("results/rf_baseline_metrics.json"))
lgb  = json.load(open("results/lightgbm_baseline_metrics.json"))
tuned= json.load(open("results/lightgbm_tuned_metrics.json"))

metrics = [
    ("MAE",                     "MAE"),
    ("RMSE",                    "RMSE"),
    ("R2",                      "R2"),
    ("median_absolute_error",   "Median Absolute Error"),
    ("training_time_seconds",   "Training Time (s)"),
    ("inference_time_seconds",  "Inference Time (s)"),
]

rows = []
for key, label in metrics:
    rv  = rf[key]
    lv  = lgb[key]
    tv  = tuned[key]

    def pct(new, base):
        return round((new - base) / abs(base) * 100, 2) if base != 0 else float("nan")

    # For time metrics, lower is better; for R2, higher is better;
    # for error metrics, lower is better.
    if key == "R2":
        best = max([(rv,"RF"),(lv,"LGB"),(tv,"Tuned LGB")], key=lambda x: x[0])[1]
    else:
        best = min([(rv,"RF"),(lv,"LGB"),(tv,"Tuned LGB")], key=lambda x: x[0])[1]

    rows.append({
        "Metric":                label,
        "RF_Baseline":           rv,
        "LGB_Baseline":          lv,
        "LGB_Tuned":             tv,
        "Tuned_vs_LGBBase (%)":  pct(tv, lv),
        "Tuned_vs_RF (%)":       pct(tv, rv),
        "Best_Model":            best,
    })

df = pd.DataFrame(rows)
pd.set_option("display.float_format", lambda x: f"{x:,.4f}")
print(df.to_string(index=False))

df.to_csv("results/final_model_comparison.csv", index=False)
print("\nSaved to results/final_model_comparison.csv")

# Per-metric winner
print("\n========== PER-METRIC WINNER ==========")
for _, r in df.iterrows():
    print(f"  {r['Metric']:<25} : {r['Best_Model']}")
