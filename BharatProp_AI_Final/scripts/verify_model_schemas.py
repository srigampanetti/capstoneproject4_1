import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
rf = joblib.load(ROOT / "models" / "rf_baseline_bundle.joblib")
lgb = joblib.load(ROOT / "models" / "lightgbm_tuned_bundle.joblib")

print("--- MODEL SCHEMA VERIFICATION ---")
print("RF Keys:", list(rf.keys()))
print("LGB Keys:", list(lgb.keys()))
print("Numeric Columns (6):", lgb["numeric_columns"])
print("Categorical Columns (8):", lgb["categorical_columns"])
print("Encoder n_features_in_:", lgb["encoder"].n_features_in_)
print("Encoder total one-hot features:", len(lgb["encoder"].get_feature_names_out()))
print("Total input feature matrix columns:", len(lgb["numeric_columns"]) + len(lgb["encoder"].get_feature_names_out()))
