import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, median_absolute_error
import joblib
import os
import json
import time
import sys
sys.path.append('scripts')
from ml_preprocessing import load_and_preprocess_data

print("========== RANDOM FOREST BASELINE ==========")

# Load data using pipeline
start_time = time.time()
data = load_and_preprocess_data()
preprocess_time = time.time() - start_time
print(f"Preprocessing time: {preprocess_time:.2f} seconds")

# Create directories
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

# -------------------------------------------------
# Train Model
# -------------------------------------------------
print("\n========== TRAINING MODEL ==========")
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

start_train = time.time()
model.fit(data["X_train"], data["y_train"])
train_time = time.time() - start_train
print(f"Training complete in {train_time:.2f} seconds")

# -------------------------------------------------
# Evaluate Model
# -------------------------------------------------
print("\n========== EVALUATION ==========")
start_inf = time.time()
predictions = model.predict(data["X_test"])
inf_time = time.time() - start_inf
print(f"Inference complete in {inf_time:.4f} seconds")

mae = mean_absolute_error(data["y_test"], predictions)
rmse = np.sqrt(mean_squared_error(data["y_test"], predictions))
r2 = r2_score(data["y_test"], predictions)
medae = median_absolute_error(data["y_test"], predictions)

print("MAE             :", mae)
print("RMSE            :", rmse)
print("R²              :", r2)
print("Median Abs Error:", medae)

# -------------------------------------------------
# Save Results
# -------------------------------------------------
metrics = {
    "model": "RandomForestRegressor",
    "target": "price",
    "target_unit": "INR",
    "train_rows": data["X_train"].shape[0],
    "test_rows": data["X_test"].shape[0],
    "original_feature_count": len(data["numeric_columns"]) + len(data["categorical_columns"]),
    "encoded_feature_count": data["X_train"].shape[1],
    "hyperparameters": model.get_params(),
    "MAE": mae,
    "RMSE": rmse,
    "R2": r2,
    "median_absolute_error": medae,
    "training_time_seconds": train_time,
    "inference_time_seconds": inf_time,
    "random_state": 42
}

with open("results/rf_baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)
print("\nSaved metrics to results/rf_baseline_metrics.json")

results_df = data["X_test_original"].copy()
results_df["actual_price"] = data["y_test"].values
results_df["predicted_price"] = predictions
results_df["residual"] = results_df["actual_price"] - results_df["predicted_price"]
results_df["absolute_error"] = results_df["residual"].abs()

results_df.to_csv("results/rf_test_predictions.csv", index=False)
print("Saved predictions to results/rf_test_predictions.csv")

# -------------------------------------------------
# Save Artifacts
# -------------------------------------------------
print("\n========== SAVING ARTIFACTS ==========")
model_bundle = {
    "model": model,
    "encoder": data["encoder"],
    "location_mapping": data["location_mapping"],
    "coordinate_medians": data["coordinate_medians"],
    "feature_names": data["feature_names"],
    "numeric_columns": data["numeric_columns"],
    "categorical_columns": data["categorical_columns"]
}
joblib.dump(model_bundle, "models/rf_baseline_bundle.joblib")
print("Saved complete pipeline to models/rf_baseline_bundle.joblib")
