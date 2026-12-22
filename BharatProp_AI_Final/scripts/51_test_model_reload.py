import pandas as pd
import numpy as np
import joblib
from scipy.sparse import hstack

print("========== MODEL RELOAD TEST ==========")

# Load bundle
try:
    bundle = joblib.load("models/rf_baseline_bundle.joblib")
    print("Bundle loaded successfully.")
except Exception as e:
    print(f"Failed to load bundle: {e}")
    exit(1)

model = bundle["model"]
encoder = bundle["encoder"]
location_mapping = bundle["location_mapping"]
coordinate_medians = bundle["coordinate_medians"]
numeric_columns = bundle["numeric_columns"]
categorical_columns = bundle["categorical_columns"]

# Load predictions (to compare)
results_df = pd.read_csv("results/rf_test_predictions.csv")

# Take a sample
sample = results_df.head(10).copy()
actual_predictions = sample["predicted_price"].values

# Preprocess sample using the loaded artifacts
print("Preprocessing sample with reloaded artifacts...")

# Location
sample_loc_mask = ~sample["location"].isin(location_mapping)
sample.loc[sample_loc_mask, "location"] = "Other"

# Coordinates
sample["Latitude"] = sample["Latitude"].fillna(coordinate_medians["Latitude"])
sample["Longitude"] = sample["Longitude"].fillna(coordinate_medians["Longitude"])

# Categorical
sample_cat = encoder.transform(sample[categorical_columns])

# Numeric
sample_num = sample[numeric_columns].values

# Combine
sample_final = hstack([sample_num, sample_cat])

# Predict
print("Running inference...")
reloaded_predictions = model.predict(sample_final)

# Compare
is_match = np.allclose(actual_predictions, reloaded_predictions, rtol=1e-5)

print("\n========== RELOAD TEST RESULTS ==========")
for i in range(len(actual_predictions)):
    print(f"Row {i}: Original = {actual_predictions[i]:.2f}, Reloaded = {reloaded_predictions[i]:.2f}")

if is_match:
    print("\n[PASS] Reloaded predictions match the original predictions exactly.")
else:
    print("\n[FAIL] Reloaded predictions DO NOT match.")
