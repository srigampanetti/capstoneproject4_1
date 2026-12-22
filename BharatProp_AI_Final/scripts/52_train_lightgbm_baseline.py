import sys
import os
import json
import time
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
import joblib

sys.path.append('scripts')
from ml_preprocessing import load_and_preprocess_data

print("========== LIGHTGBM BASELINE ==========")
print(f"LightGBM version: {lgb.__version__}")

# -------------------------------------------------------
# Load data using the SAME preprocessing pipeline as RF
# -------------------------------------------------------
start_pre = time.time()
data = load_and_preprocess_data()
preprocess_time = time.time() - start_pre
print(f"Preprocessing time: {preprocess_time:.2f} seconds")

# Guard: verify same split counts as RF
assert data["X_train"].shape[0] == 236439, (
    f"Train rows mismatch: got {data['X_train'].shape[0]}, expected 236439. STOP."
)
assert data["X_test"].shape[0] == 59110, (
    f"Test rows mismatch: got {data['X_test'].shape[0]}, expected 59110. STOP."
)
print("Split counts verified: train=236439, test=59110")

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# -------------------------------------------------------
# Train LightGBM
# -------------------------------------------------------
print("\n========== TRAINING MODEL ==========")
model = lgb.LGBMRegressor(
    n_estimators=500,
    learning_rate=0.05,
    num_leaves=31,
    random_state=42,
    n_jobs=-1,
    verbosity=-1
)

start_train = time.time()
model.fit(data["X_train"], data["y_train"])
train_time = time.time() - start_train
print(f"Training complete in {train_time:.2f} seconds")

# -------------------------------------------------------
# Evaluate
# -------------------------------------------------------
print("\n========== EVALUATION ==========")
start_inf = time.time()
predictions = model.predict(data["X_test"])
inf_time = time.time() - start_inf
print(f"Inference complete in {inf_time:.4f} seconds")

mae   = mean_absolute_error(data["y_test"], predictions)
rmse  = np.sqrt(mean_squared_error(data["y_test"], predictions))
r2    = r2_score(data["y_test"], predictions)
medae = median_absolute_error(data["y_test"], predictions)

print(f"MAE             : {mae}")
print(f"RMSE            : {rmse}")
print(f"R2              : {r2}")
print(f"Median Abs Error: {medae}")

# -------------------------------------------------------
# Sanity checks
# -------------------------------------------------------
print("\n========== SANITY CHECK ==========")
neg_count = int((predictions < 0).sum())
nan_count = int(np.isnan(predictions).sum())
inf_count = int(np.isinf(predictions).sum())
max_err   = float(np.abs(data["y_test"].values - predictions).max())
print(f"Negative predictions : {neg_count}")
print(f"NaN predictions      : {nan_count}")
print(f"Inf predictions      : {inf_count}")
print(f"Largest absolute err : {max_err:,.0f}")

# 10 lowest actual price
y_test_arr = data["y_test"].values
lowest_10_idx  = np.argsort(y_test_arr)[:10]
highest_10_idx = np.argsort(y_test_arr)[-10:]
biggest_err_idx = np.argsort(np.abs(y_test_arr - predictions))[-10:]

print("\n--- 10 Lowest Actual Price ---")
for i in lowest_10_idx:
    print(f"  actual={y_test_arr[i]:,.0f}  predicted={predictions[i]:,.0f}")

print("--- 10 Highest Actual Price ---")
for i in highest_10_idx:
    print(f"  actual={y_test_arr[i]:,.0f}  predicted={predictions[i]:,.0f}")

print("--- 10 Largest Absolute Errors ---")
for i in biggest_err_idx:
    print(f"  actual={y_test_arr[i]:,.0f}  predicted={predictions[i]:,.0f}  err={abs(y_test_arr[i]-predictions[i]):,.0f}")

# -------------------------------------------------------
# Save metrics
# -------------------------------------------------------
metrics = {
    "model": "LGBMRegressor",
    "lightgbm_version": lgb.__version__,
    "target": "price",
    "target_unit": "INR",
    "train_rows": int(data["X_train"].shape[0]),
    "test_rows": int(data["X_test"].shape[0]),
    "original_feature_count": len(data["numeric_columns"]) + len(data["categorical_columns"]),
    "encoded_feature_count": int(data["X_train"].shape[1]),
    "hyperparameters": model.get_params(),
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "median_absolute_error": medae,
    "training_time_seconds": train_time,
    "inference_time_seconds": inf_time,
    "random_state": 42
}

with open("results/lightgbm_baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)
print("\nSaved metrics to results/lightgbm_baseline_metrics.json")

# -------------------------------------------------------
# Save predictions
# -------------------------------------------------------
results_df = data["X_test_original"].copy()
results_df["actual_price"]    = data["y_test"].values
results_df["predicted_price"] = predictions
results_df["residual"]        = results_df["actual_price"] - results_df["predicted_price"]
results_df["absolute_error"]  = results_df["residual"].abs()

results_df.to_csv("results/lightgbm_test_predictions.csv", index=False)
print("Saved predictions to results/lightgbm_test_predictions.csv")

# -------------------------------------------------------
# Feature importance
# -------------------------------------------------------
importance_vals = model.feature_importances_
feature_names   = data["feature_names"]
fi_df = pd.DataFrame({
    "feature":    feature_names,
    "importance": importance_vals
}).sort_values("importance", ascending=False).reset_index(drop=True)

fi_df.to_csv("results/lightgbm_feature_importance.csv", index=False)
print("Saved feature importance to results/lightgbm_feature_importance.csv")

print("\n========== TOP 20 FEATURES ==========")
print(fi_df.head(20).to_string(index=False))

# -------------------------------------------------------
# Save bundle
# -------------------------------------------------------
print("\n========== SAVING ARTIFACTS ==========")
bundle = {
    "model":               model,
    "encoder":             data["encoder"],
    "location_mapping":    data["location_mapping"],
    "coordinate_medians":  data["coordinate_medians"],
    "feature_names":       data["feature_names"],
    "numeric_columns":     data["numeric_columns"],
    "categorical_columns": data["categorical_columns"]
}
joblib.dump(bundle, "models/lightgbm_baseline_bundle.joblib")
print("Saved bundle to models/lightgbm_baseline_bundle.joblib")
