"""
56_test_tuned_lightgbm_reload.py
Reload the tuned LightGBM bundle and verify predictions are reproducible.
"""
import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack

print("========== TUNED LIGHTGBM RELOAD TEST ==========")

try:
    bundle = joblib.load("models/lightgbm_tuned_bundle.joblib")
    print("Bundle loaded successfully.")
except Exception as e:
    print(f"FAIL: Could not load bundle – {e}")
    exit(1)

model               = bundle["model"]
encoder             = bundle["encoder"]
location_mapping    = bundle["location_mapping"]
coordinate_medians  = bundle["coordinate_medians"]
numeric_columns     = bundle["numeric_columns"]
categorical_columns = bundle["categorical_columns"]

results_df = pd.read_csv("results/lightgbm_tuned_test_predictions.csv")
sample = results_df.head(10).copy()
original_preds = sample["predicted_price"].values

# Preprocess sample with reloaded artifacts
rare_mask = ~sample["location"].isin(location_mapping)
sample.loc[rare_mask, "location"] = "Other"
sample["Latitude"]  = sample["Latitude"].fillna(coordinate_medians["Latitude"])
sample["Longitude"] = sample["Longitude"].fillna(coordinate_medians["Longitude"])

sample_cat   = encoder.transform(sample[categorical_columns])
sample_num   = sample[numeric_columns].values
sample_final = hstack([sample_num, sample_cat])

reloaded_preds = model.predict(sample_final)

is_match = np.allclose(original_preds, reloaded_preds, rtol=1e-5)

print("\n========== RELOAD TEST RESULTS ==========")
for i in range(len(original_preds)):
    print(f"Row {i}: Original={original_preds[i]:>18,.2f}  Reloaded={reloaded_preds[i]:>18,.2f}")

if is_match:
    print("\n[PASS] Reloaded predictions match the saved predictions exactly.")
else:
    print("\n[FAIL] Predictions do not match – investigate persistence.")
