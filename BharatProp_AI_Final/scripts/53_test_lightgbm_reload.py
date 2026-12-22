import numpy as np
import pandas as pd
import joblib
from scipy.sparse import hstack

print("========== LIGHTGBM RELOAD TEST ==========")

# Load bundle
try:
    bundle = joblib.load("models/lightgbm_baseline_bundle.joblib")
    print("Bundle loaded successfully.")
except Exception as e:
    print(f"Failed to load bundle: {e}")
    exit(1)

model              = bundle["model"]
encoder            = bundle["encoder"]
location_mapping   = bundle["location_mapping"]
coordinate_medians = bundle["coordinate_medians"]
numeric_columns    = bundle["numeric_columns"]
categorical_columns = bundle["categorical_columns"]

# Load saved predictions for comparison
results_df = pd.read_csv("results/lightgbm_test_predictions.csv")
sample = results_df.head(10).copy()
original_preds = sample["predicted_price"].values

# Preprocess sample using reloaded artifacts
print("Preprocessing sample with reloaded artifacts...")

# Location grouping
rare_mask = ~sample["location"].isin(location_mapping)
sample.loc[rare_mask, "location"] = "Other"

# Coordinate imputation
sample["Latitude"]  = sample["Latitude"].fillna(coordinate_medians["Latitude"])
sample["Longitude"] = sample["Longitude"].fillna(coordinate_medians["Longitude"])

# Encode categoricals
sample_cat = encoder.transform(sample[categorical_columns])
sample_num = sample[numeric_columns].values
sample_final = hstack([sample_num, sample_cat])

# Predict
print("Running inference...")
reloaded_preds = model.predict(sample_final)

# Compare
is_match = np.allclose(original_preds, reloaded_preds, rtol=1e-5)

print("\n========== RELOAD TEST RESULTS ==========")
for i in range(len(original_preds)):
    print(f"Row {i}: Original = {original_preds[i]:,.2f}, Reloaded = {reloaded_preds[i]:,.2f}")

if is_match:
    print("\n[PASS] Reloaded predictions match the original predictions exactly.")
else:
    print("\n[FAIL] Reloaded predictions DO NOT match.")
