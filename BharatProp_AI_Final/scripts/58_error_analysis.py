"""
58_error_analysis.py
Post-hoc error analysis on the tuned LightGBM test predictions.
Breaks down MAE / Median AE / RMSE by:
  - city
  - property_type
  - price band (INR)
Does NOT retrain or tune anything.
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error

print("========== LIGHTGBM TUNED ERROR ANALYSIS ==========")

df = pd.read_csv("results/lightgbm_tuned_test_predictions.csv")
print(f"Test rows loaded: {len(df):,}")

# -------------------------------------------------------
# Price bands (in INR)
# -------------------------------------------------------
bins   = [0, 2_500_000, 5_000_000, 10_000_000, 20_000_000, 50_000_000, float("inf")]
labels = ["<25L", "25-50L", "50L-1Cr", "1-2Cr", "2-5Cr", ">5Cr"]
df["price_band"] = pd.cut(df["actual_price"], bins=bins, labels=labels, right=False)

# -------------------------------------------------------
# Helper to compute grouped metrics
# -------------------------------------------------------
def group_metrics(df, groupby_col):
    rows = []
    for name, grp in df.groupby(groupby_col, observed=True):
        act  = grp["actual_price"].values
        pred = grp["predicted_price"].values
        rows.append({
            groupby_col:       name,
            "count":           len(grp),
            "MAE":             mean_absolute_error(act, pred),
            "Median_AE":       median_absolute_error(act, pred),
            "RMSE":            np.sqrt(mean_squared_error(act, pred)),
            "Mean_Actual":     act.mean(),
            "Mean_Predicted":  pred.mean(),
        })
    out = pd.DataFrame(rows).sort_values("MAE", ascending=False).reset_index(drop=True)
    return out

# -------------------------------------------------------
# By city
# -------------------------------------------------------
city_df = group_metrics(df, "city")
city_df.to_csv("results/lightgbm_error_by_city.csv", index=False)
print("\n--- Error by City ---")
print(city_df.to_string(index=False))

# -------------------------------------------------------
# By property_type
# -------------------------------------------------------
ptype_df = group_metrics(df, "property_type")
ptype_df.to_csv("results/lightgbm_error_by_property_type.csv", index=False)
print("\n--- Error by Property Type ---")
print(ptype_df.to_string(index=False))

# -------------------------------------------------------
# By price band
# -------------------------------------------------------
band_df = group_metrics(df, "price_band")
band_df.to_csv("results/lightgbm_error_by_price_band.csv", index=False)
print("\n--- Error by Price Band ---")
print(band_df.to_string(index=False))

print("\nAll error-analysis files saved.")
