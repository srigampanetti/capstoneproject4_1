"""
phase3b_run_lgb.py  -  Fast, Checkpointed Phase 3B Pipeline for Median + LightGBM Baseline + Tuned LightGBM

Runs in ~2-4 minutes total, printing with flush=True and saving checkpoints after every step.
Reuses helpers from scripts/phase3b_train_and_eval.py.
"""

import json
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.phase3b_train_and_eval import (
    DATA_DIR,
    MODEL_DIR,
    RANDOM_STATE,
    RES_DIR,
    build_locality_intel,
    compute_metrics,
    fit_and_transform,
    group_error_table,
)


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70, flush=True)
    print("PHASE 3B - MEDIAN + LIGHTGBM BASELINE + REGULARIZED TUNING", flush=True)
    print(f"sklearn={sklearn.__version__} | lightgbm={lgb.__version__} | joblib={joblib.__version__}", flush=True)
    print("=" * 70, flush=True)

    df = pd.read_csv(DATA_DIR / "cleaned_dedup_dataset.csv", low_memory=False)
    idx = np.load(DATA_DIR / "split_indices.npz")
    dev_idx, train_idx, val_idx, test_idx = idx["dev_idx"], idx["train_idx"], idx["val_idx"], idx["test_idx"]

    dev_df = df.iloc[dev_idx].reset_index(drop=True)
    subtrain_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    y_dev = dev_df["price"].values.astype(np.float64)
    y_subtrain = subtrain_df["price"].values.astype(np.float64)
    y_val = val_df["price"].values.astype(np.float64)
    y_test = test_df["price"].values.astype(np.float64)

    print(f"Splits: subtrain={len(subtrain_df):,} | val={len(val_df):,} | dev={len(dev_df):,} | test={len(test_df):,}", flush=True)

    # 1. Preprocess (train-only for tuning, dev-only for final untouched test eval)
    print("\n[1] Fitting train-only preprocessing for tuning...", flush=True)
    X_subtrain, [X_val], _ = fit_and_transform(subtrain_df, [val_df])
    print("[2] Fitting dev-only preprocessing for final test...", flush=True)
    X_dev, [X_test], dev_artifacts = fit_and_transform(dev_df, [test_df])
    print(f"    X_dev={X_dev.shape} | X_test={X_test.shape}", flush=True)

    # 2. Median Reference
    print("\n[3] Median Reference Predictor...", flush=True)
    t0 = time.time()
    med_val = float(np.median(y_dev))
    med_train_time = time.time() - t0
    t0 = time.time()
    med_preds = np.full_like(y_test, med_val)
    med_inf_time = time.time() - t0
    med_metrics = {
        "model": "Median Reference (train-only median)",
        "median_value_inr": med_val,
        "train_rows": int(len(y_dev)),
        "test_rows": int(len(y_test)),
        "training_time_seconds": round(med_train_time, 4),
        "inference_time_seconds": round(med_inf_time, 6),
        "model_size_mb": 0.0,
        "metrics": compute_metrics(y_test, med_preds),
    }
    (RES_DIR / "median_reference_metrics.json").write_text(json.dumps(med_metrics, indent=2), encoding="utf-8")
    print(f"    MAE=Rs {med_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {med_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={med_metrics['metrics']['raw']['R2']:.4f}", flush=True)

    # 3. LightGBM Baseline
    print("\n[4] LightGBM Baseline (500 trees, num_leaves=31, lr=0.05, MSE)...", flush=True)
    lgb_base = lgb.LGBMRegressor(
        n_estimators=500, learning_rate=0.05, num_leaves=31,
        random_state=RANDOM_STATE, n_jobs=-1, verbosity=-1,
    )
    t0 = time.time()
    lgb_base.fit(X_dev, y_dev)
    lgb_base_train_time = time.time() - t0
    t0 = time.time()
    lgb_base_preds = lgb_base.predict(X_test)
    lgb_base_inf_time = time.time() - t0

    lgb_base_path = MODEL_DIR / "lightgbm_baseline_bundle.joblib"
    joblib.dump({
        "model": lgb_base,
        **dev_artifacts,
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lgb.__version__,
        "phase": "phase3b_v1",
    }, lgb_base_path, compress=3)
    lgb_base_size_mb = lgb_base_path.stat().st_size / (1024 ** 2)

    lgb_base_metrics = {
        "model": "LGBMRegressor (baseline)",
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lgb.__version__,
        "train_rows": int(len(y_dev)),
        "test_rows": int(len(y_test)),
        "encoded_feature_count": int(X_dev.shape[1]),
        "training_time_seconds": round(lgb_base_train_time, 2),
        "inference_time_seconds": round(lgb_base_inf_time, 4),
        "model_size_mb": round(lgb_base_size_mb, 2),
        "metrics": compute_metrics(y_test, lgb_base_preds),
    }
    (RES_DIR / "lightgbm_baseline_metrics.json").write_text(json.dumps(lgb_base_metrics, indent=2), encoding="utf-8")
    print(f"    MAE=Rs {lgb_base_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {lgb_base_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={lgb_base_metrics['metrics']['raw']['R2']:.4f} | train={lgb_base_train_time:.1f}s | inf={lgb_base_inf_time:.3f}s | size={lgb_base_size_mb:.2f}MB", flush=True)

    # 4. Focused Regularized LightGBM Tuning (validation-only, early stopping=50)
    print("\n[5] Regularized LightGBM Tuning (8 trials, subtrain->val, early stopping=50)...", flush=True)
    TRIALS = [
        ("regression_l1", 31,  -1, 0.05, 50,  0.85, 0.85, 0.5, 2.0),
        ("regression_l1", 63,  12, 0.05, 50,  0.85, 0.85, 0.5, 2.0),
        ("regression_l1", 63,  -1, 0.05, 40,  0.90, 0.90, 0.1, 1.0),
        ("regression_l1", 95,  14, 0.05, 40,  0.85, 0.85, 0.5, 5.0),
        ("regression_l1", 127, 16, 0.05, 30,  0.85, 0.85, 1.0, 5.0),
        ("regression_l1", 127, -1, 0.05, 20,  1.00, 1.00, 0.0, 0.0),
        ("regression",    63,  12, 0.05, 50,  0.85, 0.85, 0.5, 2.0),
        ("regression",    95,  14, 0.05, 40,  0.85, 0.85, 0.5, 5.0),
    ]

    callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False), lgb.log_evaluation(period=-1)]
    trials_csv = RES_DIR / "lightgbm_tuning_trials.csv"
    rows = []

    for i, (obj, nl, md, lr, mc, ss, cs, ra, rl) in enumerate(TRIALS, 1):
        params = dict(
            n_estimators=1800,
            objective=obj,
            metric="mae",
            num_leaves=nl,
            max_depth=md,
            learning_rate=lr,
            min_child_samples=mc,
            subsample=ss,
            colsample_bytree=cs,
            reg_alpha=ra,
            reg_lambda=rl,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbosity=-1,
        )
        if ss < 1.0:
            params["subsample_freq"] = 1

        t0 = time.time()
        m = lgb.LGBMRegressor(**params)
        m.fit(X_subtrain, y_subtrain, eval_set=[(X_val, y_val)], callbacks=callbacks)
        elapsed = time.time() - t0
        vp = m.predict(X_val)
        v_mae = float(mean_absolute_error(y_val, vp))
        v_medae = float(median_absolute_error(y_val, vp))
        v_rmse = float(np.sqrt(mean_squared_error(y_val, vp)))
        v_r2 = float(r2_score(y_val, vp))

        rows.append({
            "trial": i, "objective": obj, "num_leaves": nl, "max_depth": md,
            "learning_rate": lr, "min_child_samples": mc, "subsample": ss,
            "colsample_bytree": cs, "reg_alpha": ra, "reg_lambda": rl,
            "best_iteration": int(m.best_iteration_),
            "val_MAE": v_mae, "val_MedianAE": v_medae, "val_RMSE": v_rmse, "val_R2": v_r2,
            "train_time_s": round(elapsed, 2),
        })
        pd.DataFrame(rows).sort_values("val_MAE").to_csv(trials_csv, index=False)
        print(f"    [Trial {i}/{len(TRIALS)}] {obj:<13} nl={nl:3d} md={md:2d} ra={ra} rl={rl} | bi={m.best_iteration_:4d} | val_MAE=Rs {v_mae:,.0f} | val_R2={v_r2:.4f} | {elapsed:.1f}s", flush=True)

    trials_df = pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)
    best = trials_df.iloc[0]
    best_n_est = max(int(round(best["best_iteration"] * 1.10)), 100)
    best_params = {
        "objective": str(best["objective"]),
        "num_leaves": int(best["num_leaves"]),
        "max_depth": int(best["max_depth"]),
        "learning_rate": float(best["learning_rate"]),
        "min_child_samples": int(best["min_child_samples"]),
        "subsample": float(best["subsample"]),
        "colsample_bytree": float(best["colsample_bytree"]),
        "reg_alpha": float(best["reg_alpha"]),
        "reg_lambda": float(best["reg_lambda"]),
        "n_estimators": best_n_est,
        "metric": "mae",
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
        "verbosity": -1,
    }
    if best_params["subsample"] < 1.0:
        best_params["subsample_freq"] = 1

    (RES_DIR / "lightgbm_best_params.json").write_text(json.dumps({
        **best_params,
        "selected_by": "validation MAE (subtrain->val, untouched test set)",
        "val_best_iteration": int(best["best_iteration"]),
        "val_MAE": float(best["val_MAE"]),
        "val_MedianAE": float(best["val_MedianAE"]),
        "val_RMSE": float(best["val_RMSE"]),
        "val_R2": float(best["val_R2"]),
    }, indent=2), encoding="utf-8")

    print(f"\n[6] Refitting winning LightGBM on full dev ({len(y_dev):,} rows, n_estimators={best_n_est})...", flush=True)
    lgb_tuned = lgb.LGBMRegressor(**best_params)
    t0 = time.time()
    lgb_tuned.fit(X_dev, y_dev)
    lgb_tuned_train_time = time.time() - t0
    t0 = time.time()
    lgb_tuned_preds = lgb_tuned.predict(X_test)
    lgb_tuned_inf_time = time.time() - t0

    lgb_tuned_path = MODEL_DIR / "lightgbm_tuned_bundle.joblib"
    joblib.dump({
        "model": lgb_tuned,
        **dev_artifacts,
        "hyperparameters": best_params,
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lgb.__version__,
        "phase": "phase3b_v1",
    }, lgb_tuned_path, compress=3)
    lgb_tuned_size_mb = lgb_tuned_path.stat().st_size / (1024 ** 2)

    lgb_tuned_metrics = {
        "model": "LGBMRegressor (tuned & regularized)",
        "sklearn_version": sklearn.__version__,
        "lightgbm_version": lgb.__version__,
        "train_rows": int(len(y_dev)),
        "test_rows": int(len(y_test)),
        "encoded_feature_count": int(X_dev.shape[1]),
        "hyperparameters": best_params,
        "training_time_seconds": round(lgb_tuned_train_time, 2),
        "inference_time_seconds": round(lgb_tuned_inf_time, 4),
        "model_size_mb": round(lgb_tuned_size_mb, 2),
        "metrics": compute_metrics(y_test, lgb_tuned_preds),
    }
    (RES_DIR / "lightgbm_tuned_metrics.json").write_text(json.dumps(lgb_tuned_metrics, indent=2), encoding="utf-8")
    print(f"    MAE=Rs {lgb_tuned_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {lgb_tuned_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={lgb_tuned_metrics['metrics']['raw']['R2']:.4f} | train={lgb_tuned_train_time:.1f}s | inf={lgb_tuned_inf_time:.3f}s | size={lgb_tuned_size_mb:.2f}MB", flush=True)

    # 5. Save test predictions, error breakdowns, feature importance, & locality intelligence
    eval_df = test_df.copy()
    eval_df["actual_price"] = y_test
    eval_df["predicted_price"] = lgb_tuned_preds
    eval_df["predicted_price_clipped"] = np.maximum(lgb_tuned_preds, 100_000.0)
    eval_df["residual"] = eval_df["actual_price"] - eval_df["predicted_price"]
    eval_df["absolute_error"] = eval_df["residual"].abs()
    eval_df.to_csv(RES_DIR / "lightgbm_tuned_test_predictions.csv", index=False)

    bins = [0, 2_500_000, 5_000_000, 10_000_000, 20_000_000, 50_000_000, float("inf")]
    labels = ["<25L", "25-50L", "50L-1Cr", "1-2Cr", "2-5Cr", ">5Cr"]
    eval_df["price_band"] = pd.cut(eval_df["actual_price"], bins=bins, labels=labels, right=False)

    city_err_df = group_error_table(eval_df, "city")
    band_err_df = group_error_table(eval_df, "price_band")
    ptype_err_df = group_error_table(eval_df, "property_type")
    city_err_df.to_csv(RES_DIR / "lightgbm_error_by_city.csv", index=False)
    band_err_df.to_csv(RES_DIR / "lightgbm_error_by_price_band.csv", index=False)
    ptype_err_df.to_csv(RES_DIR / "lightgbm_error_by_property_type.csv", index=False)

    fi_df = pd.DataFrame({
        "feature": dev_artifacts["feature_names"],
        "importance": lgb_tuned.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(RES_DIR / "lightgbm_tuned_feature_importance.csv", index=False)

    city_err_map = {
        row["city"]: {"MAE": float(row["MAE"]), "Median_AE": float(row["Median_AE"]), "RMSE": float(row["RMSE"])}
        for _, row in city_err_df.iterrows()
    }
    intel_train = build_locality_intel(dev_df, city_err_map, "train_dev_only_no_test_leakage")
    intel_desc = build_locality_intel(df, city_err_map, "full_cleaned_descriptive_app_view")
    (RES_DIR / "locality_intelligence_train_only.json").write_text(json.dumps(intel_train, indent=2), encoding="utf-8")
    (RES_DIR / "locality_intelligence_descriptive.json").write_text(json.dumps(intel_desc, indent=2), encoding="utf-8")

    (RES_DIR / "environment_versions.json").write_text(json.dumps({
        "recorded_at": datetime.now().isoformat(),
        "python": sys.version,
        "sklearn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }, indent=2), encoding="utf-8")

    print("\nDONE! LightGBM Phase 3B pipeline finished cleanly.", flush=True)


if __name__ == "__main__":
    main()
