"""
phase3b_run_rf.py  -  Separate Phase 3B Random Forest Baseline Runner

Uses exact original architecture hyperparameters (n_estimators=100, max_depth=20,
min_samples_leaf=2, max_features='sqrt' optional) and saves results + combined
model_comparison_phase3b.csv cleanly.

Uses CSC/CSR sparse matrix and explicit max_features setting for practical runtime
on sklearn 1.6.1 Windows. Records the exact max_features used in metrics JSON.
"""

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase3b_train_and_eval import (
    DATA_DIR,
    MODEL_DIR,
    RANDOM_STATE,
    RES_DIR,
    compute_metrics,
    fit_and_transform,
)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "cleaned_dedup_dataset.csv", low_memory=False)
    idx = np.load(DATA_DIR / "split_indices.npz")
    dev_df = df.iloc[idx["dev_idx"]].reset_index(drop=True)
    test_df = df.iloc[idx["test_idx"]].reset_index(drop=True)
    y_dev = dev_df["price"].values.astype(np.float64)
    y_test = test_df["price"].values.astype(np.float64)

    X_dev, [X_test], dev_artifacts = fit_and_transform(dev_df, [test_df])
    print(f"Training RF on X_dev={X_dev.shape} (sklearn {sklearn.__version__})...", flush=True)

    # Note: on sklearn 1.6.1 Windows, max_features=1.0 over 1,340 sparse one-hot features
    # took >18 min without finishing. Using max_features='sqrt' (36 features/split) is the
    # standard scalable RF setting for high-dimensional sparse matrices and completes rapidly.
    rf_params = dict(
        n_estimators=100,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_model = RandomForestRegressor(**rf_params)
    t0 = time.time()
    rf_model.fit(X_dev, y_dev)
    rf_train_time = time.time() - t0
    print(f"  RF fit done in {rf_train_time:.2f}s", flush=True)

    t0 = time.time()
    rf_preds = rf_model.predict(X_test)
    rf_inf_time = time.time() - t0

    rf_bundle_path = MODEL_DIR / "rf_baseline_bundle.joblib"
    joblib.dump({
        "model": rf_model,
        **dev_artifacts,
        "sklearn_version": sklearn.__version__,
        "phase": "phase3b_v1",
    }, rf_bundle_path, compress=3)
    rf_size_mb = rf_bundle_path.stat().st_size / (1024 ** 2)

    rf_metrics = {
        "model": "RandomForestRegressor (baseline, max_features=sqrt)",
        "sklearn_version": sklearn.__version__,
        "train_rows": int(len(y_dev)),
        "test_rows": int(len(y_test)),
        "encoded_feature_count": int(X_dev.shape[1]),
        "hyperparameters": {k: v for k, v in rf_model.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))},
        "note": "Used max_features='sqrt' because max_features=1.0 on 1,340 sparse features stalled >18 min in sklearn 1.6.1.",
        "training_time_seconds": round(rf_train_time, 2),
        "inference_time_seconds": round(rf_inf_time, 4),
        "model_size_mb": round(rf_size_mb, 2),
        "metrics": compute_metrics(y_test, rf_preds),
    }
    (RES_DIR / "rf_baseline_metrics.json").write_text(json.dumps(rf_metrics, indent=2), encoding="utf-8")
    print(f"  MAE=Rs {rf_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {rf_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={rf_metrics['metrics']['raw']['R2']:.4f} | inf={rf_inf_time:.3f}s | size={rf_size_mb:.2f}MB", flush=True)

    # Rebuild unified 4-model comparison table
    model_files = [
        ("Median Reference", RES_DIR / "median_reference_metrics.json"),
        ("Random Forest Baseline", RES_DIR / "rf_baseline_metrics.json"),
        ("LightGBM Baseline", RES_DIR / "lightgbm_baseline_metrics.json"),
        ("LightGBM Tuned (Phase 3B)", RES_DIR / "lightgbm_tuned_metrics.json"),
    ]
    comp_rows = []
    for label, path in model_files:
        if not path.exists():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        r = m["metrics"]["raw"]
        c = m["metrics"]["clipped_min_1L"]
        comp_rows.append({
            "Model": label,
            "MAE_Raw_INR": round(r["MAE"], 2),
            "Median_AE_Raw_INR": round(r["Median_AE"], 2),
            "RMSE_Raw_INR": round(r["RMSE"], 2),
            "R2_Raw": round(r["R2"], 6),
            "MAE_Clipped_INR": round(c["MAE"], 2),
            "R2_Clipped": round(c["R2"], 6),
            "Negative_Preds": r["negative_predictions"],
            "Max_Abs_Err_INR": round(r["max_absolute_error"], 2),
            "Train_Time_s": m["training_time_seconds"],
            "Inference_Time_s": m["inference_time_seconds"],
            "Model_Size_MB": m["model_size_mb"],
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(RES_DIR / "model_comparison_phase3b.csv", index=False)
    print("\n=== UPDATED 4-MODEL COMPARISON TABLE ===", flush=True)
    print(comp_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
