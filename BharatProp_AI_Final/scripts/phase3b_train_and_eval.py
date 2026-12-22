"""
phase3b_train_and_eval.py  -  Phase 3B Honest Model Re-evaluation & Checkpointed Training

Trains and evaluates all 4 models on the IDENTICAL leakage-free group-aware split
created by scripts/phase3b_prepare_data.py:
  1. Median Reference Predictor (train-only median)
  2. Random Forest Baseline (100 trees, max_depth=20, min_samples_leaf=2)
  3. LightGBM Baseline (500 trees, num_leaves=31, lr=0.05, MSE)
  4. LightGBM Tuned (regularized validation-only search with early stopping)

Strict ML Hygiene:
- Encoders, rare-location mapping (>=20 rows in train), and coordinate medians
  are fitted EXCLUSIVELY on training data (dev split for final refit, sub-train for tuning).
- Final held-out test set is NEVER touched during preprocessing fitting, tuning, or selection.
- Distinguishes raw predictions vs clipped (>= Rs 1,00,000) predictions explicitly.
- Saves incremental tuning checkpoint CSV after each trial.
- Stores ALL outputs in versioned models/phase3b_v1/ and results/phase3b_v1/.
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
from scipy.sparse import csr_matrix, hstack
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.preprocessing import OneHotEncoder

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "phase3b_v1"
MODEL_DIR = PROJECT_ROOT / "models" / "phase3b_v1"
RES_DIR = PROJECT_ROOT / "results" / "phase3b_v1"

NUMERIC_COLS = ["area_sqft", "bedrooms", "Latitude", "Longitude", "latitude_missing", "longitude_missing"]
CATEGORICAL_COLS = [
    "city", "location", "property_type", "furnishing",
    "Property_status", "Property_building_status", "ready_to_move", "rera_registered",
]
RANDOM_STATE = 42


def fit_and_transform(train_df: pd.DataFrame, other_dfs: list):
    """Fit rare-location map, coordinate medians, and OneHotEncoder strictly on train_df."""
    tr = train_df.copy()
    others = [d.copy() for d in other_dfs]

    # 1. Rare locations learned from TRAIN ONLY
    loc_counts = tr["location"].value_counts()
    valid_locations = loc_counts[loc_counts >= 20].index
    tr.loc[~tr["location"].isin(valid_locations), "location"] = "Other"
    for d in others:
        d.loc[~d["location"].isin(valid_locations), "location"] = "Other"

    # 2. Coordinate medians learned from TRAIN ONLY (city-level + global fallback)
    global_lat = float(tr["Latitude"].median())
    global_lon = float(tr["Longitude"].median())
    city_lat_med = tr.groupby("city")["Latitude"].median().to_dict()
    city_lon_med = tr.groupby("city")["Longitude"].median().to_dict()

    def fill_coords(frame: pd.DataFrame):
        lat_fill = frame["city"].map(city_lat_med).fillna(global_lat)
        lon_fill = frame["city"].map(city_lon_med).fillna(global_lon)
        frame["Latitude"] = frame["Latitude"].fillna(lat_fill)
        frame["Longitude"] = frame["Longitude"].fillna(lon_fill)

    fill_coords(tr)
    for d in others:
        fill_coords(d)

    # 3. OneHotEncoder fitted on TRAIN ONLY
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    X_tr_cat = encoder.fit_transform(tr[CATEGORICAL_COLS])
    cat_names = list(encoder.get_feature_names_out(CATEGORICAL_COLS))
    feature_names = NUMERIC_COLS + cat_names

    X_tr = csr_matrix(hstack([tr[NUMERIC_COLS].values.astype(np.float64), X_tr_cat]))
    X_others = []
    for d in others:
        Xc = encoder.transform(d[CATEGORICAL_COLS])
        X_others.append(csr_matrix(hstack([d[NUMERIC_COLS].values.astype(np.float64), Xc])))

    artifacts = {
        "encoder": encoder,
        "location_mapping": valid_locations,
        "coordinate_medians": {"Latitude": global_lat, "Longitude": global_lon},
        "city_coordinate_medians": {
            c: {"Latitude": float(city_lat_med[c]), "Longitude": float(city_lon_med[c])}
            for c in city_lat_med
            if pd.notna(city_lat_med[c]) and pd.notna(city_lon_med.get(c))
        },
        "feature_names": feature_names,
        "numeric_columns": NUMERIC_COLS,
        "categorical_columns": CATEGORICAL_COLS,
    }
    return X_tr, X_others, artifacts


def compute_metrics(y_true: np.ndarray, y_pred_raw: np.ndarray, clip_min: float = 100_000.0):
    y_clip = np.maximum(y_pred_raw, clip_min)
    return {
        "raw": {
            "MAE": float(mean_absolute_error(y_true, y_pred_raw)),
            "Median_AE": float(median_absolute_error(y_true, y_pred_raw)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred_raw))),
            "R2": float(r2_score(y_true, y_pred_raw)),
            "negative_predictions": int((y_pred_raw < 0).sum()),
            "below_1l_predictions": int((y_pred_raw < clip_min).sum()),
            "max_absolute_error": float(np.abs(y_true - y_pred_raw).max()),
        },
        "clipped_min_1L": {
            "MAE": float(mean_absolute_error(y_true, y_clip)),
            "Median_AE": float(median_absolute_error(y_true, y_clip)),
            "RMSE": float(np.sqrt(mean_squared_error(y_true, y_clip))),
            "R2": float(r2_score(y_true, y_clip)),
            "max_absolute_error": float(np.abs(y_true - y_clip).max()),
        },
    }


def group_error_table(df_eval: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for name, grp in df_eval.groupby(col, observed=True):
        act = grp["actual_price"].values
        pred = grp["predicted_price"].values
        rows.append({
            col: name,
            "count": int(len(grp)),
            "MAE": float(mean_absolute_error(act, pred)),
            "Median_AE": float(median_absolute_error(act, pred)),
            "RMSE": float(np.sqrt(mean_squared_error(act, pred))),
            "Mean_Actual": float(act.mean()),
            "Mean_Predicted": float(pred.mean()),
        })
    return pd.DataFrame(rows).sort_values("MAE", ascending=False).reset_index(drop=True)


def build_locality_intel(frame: pd.DataFrame, city_err_map: dict, scope_label: str) -> dict:
    """Build city/locality intelligence JSON from the provided dataframe only."""
    d = frame.copy()
    d["price_per_sqft"] = d["price"] / d["area_sqft"]
    d = d[(d["price_per_sqft"] >= 500) & (d["price_per_sqft"] <= 200_000)].copy()

    city_stats = {}
    for city, grp in d.groupby("city"):
        city_stats[city] = {
            "count": int(len(grp)),
            "median_price": float(grp["price"].median()),
            "median_price_per_sqft": float(grp["price_per_sqft"].median()),
            "mean_price_per_sqft": float(grp["price_per_sqft"].mean()),
            "std_price_per_sqft": float(grp["price_per_sqft"].std()) if len(grp) > 1 else 0.0,
            "p25_price_per_sqft": float(grp["price_per_sqft"].quantile(0.25)),
            "p75_price_per_sqft": float(grp["price_per_sqft"].quantile(0.75)),
        }

    locality_stats = {}
    for (city, loc), grp in d.groupby(["city", "location"]):
        count = len(grp)
        med_ppsqft = float(grp["price_per_sqft"].median())
        mean_ppsqft = float(grp["price_per_sqft"].mean())
        std_ppsqft = float(grp["price_per_sqft"].std()) if count > 1 else float(city_stats[city]["std_price_per_sqft"])
        if np.isnan(std_ppsqft) or std_ppsqft == 0:
            std_ppsqft = float(city_stats[city]["std_price_per_sqft"]) * 0.5
        cv = (std_ppsqft / mean_ppsqft) if mean_ppsqft > 0 else 0.25
        vol_tier = "Low" if cv < 0.20 else ("Moderate" if cv < 0.40 else "High")
        rel_ratio = med_ppsqft / city_stats[city]["median_price_per_sqft"] if city_stats[city]["median_price_per_sqft"] > 0 else 1.0
        if rel_ratio > 1.4:
            est_cagr, profile = 0.065, "Mature Prime / Steady Growth (Illustrative Tier)"
        elif rel_ratio > 0.85:
            est_cagr, profile = 0.088, "High Demand / Strong Growth (Illustrative Tier)"
        elif rel_ratio > 0.5:
            est_cagr, profile = 0.078, "Developing / Moderate Growth (Illustrative Tier)"
        else:
            est_cagr, profile = 0.055, "Peripheral / Conservative Growth (Illustrative Tier)"

        locality_stats[f"{city}::{loc}"] = {
            "city": city,
            "location": loc,
            "sample_count": int(count),
            "median_price": float(grp["price"].median()),
            "median_price_per_sqft": round(med_ppsqft, 2),
            "mean_price_per_sqft": round(mean_ppsqft, 2),
            "std_price_per_sqft": round(std_ppsqft, 2),
            "cv_volatility": round(cv, 4),
            "volatility_tier": vol_tier,
            "estimated_annual_cagr": round(est_cagr, 4),
            "trend_profile": profile,
            "rera_compliance_rate": round(float((grp["rera_registered"].astype(str).str.lower() == "true").mean()), 3),
            "ready_to_move_ratio": round(float((grp["ready_to_move"].astype(str).str.lower() == "true").mean()), 3),
        }

    return {
        "summary": {
            "scope": scope_label,
            "created_at": datetime.now().isoformat(),
            "total_records_analyzed": int(len(d)),
            "total_cities": int(len(city_stats)),
            "total_localities": int(len(locality_stats)),
        },
        "city_stats": city_stats,
        "city_model_errors": city_err_map,
        "locality_stats": locality_stats,
    }


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("PHASE 3B - HONEST MODEL RE-EVALUATION (SEPARATE VERSIONED PIPELINE)")
    print(f"Python sklearn={sklearn.__version__} | lightgbm={lgb.__version__} | joblib={joblib.__version__}")
    print("=" * 70)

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

    print(f"Splits: subtrain={len(subtrain_df):,} | val={len(val_df):,} | dev={len(dev_df):,} | test={len(test_df):,}")

    # ------------------------------------------------------------------
    # A. PREPROCESS (TRAIN-ONLY FOR TUNING, DEV-ONLY FOR FINAL TEST)
    # ------------------------------------------------------------------
    print("\n[Step 1] Fitting train-only preprocessing for validation tuning...")
    X_subtrain, [X_val], _ = fit_and_transform(subtrain_df, [val_df])

    print("[Step 2] Fitting dev-only preprocessing for final untouched test eval...")
    X_dev, [X_test], dev_artifacts = fit_and_transform(dev_df, [test_df])
    print(f"Encoded feature matrix: X_dev={X_dev.shape}, X_test={X_test.shape}")

    # ------------------------------------------------------------------
    # B. MODEL 1: MEDIAN REFERENCE (DEV MEDIAN ONLY)
    # ------------------------------------------------------------------
    print("\n[Model 1] Median Reference Predictor...")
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
    print(f"  MAE=Rs {med_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {med_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={med_metrics['metrics']['raw']['R2']:.4f}")

    # ------------------------------------------------------------------
    # C. MODEL 2: RANDOM FOREST BASELINE
    # ------------------------------------------------------------------
    print("\n[Model 2] Random Forest Baseline (100 trees, max_depth=20, min_samples_leaf=2)...")
    rf_model = RandomForestRegressor(
        n_estimators=100, max_depth=20, min_samples_leaf=2, random_state=RANDOM_STATE, n_jobs=-1
    )
    t0 = time.time()
    rf_model.fit(X_dev, y_dev)
    rf_train_time = time.time() - t0
    t0 = time.time()
    rf_preds = rf_model.predict(X_test)
    rf_inf_time = time.time() - t0

    rf_bundle_path = MODEL_DIR / "rf_baseline_bundle.joblib"
    rf_bundle = {
        "model": rf_model,
        **dev_artifacts,
        "sklearn_version": sklearn.__version__,
        "phase": "phase3b_v1",
    }
    joblib.dump(rf_bundle, rf_bundle_path, compress=3)
    rf_size_mb = rf_bundle_path.stat().st_size / (1024 ** 2)

    rf_metrics = {
        "model": "RandomForestRegressor (baseline)",
        "sklearn_version": sklearn.__version__,
        "train_rows": int(len(y_dev)),
        "test_rows": int(len(y_test)),
        "encoded_feature_count": int(X_dev.shape[1]),
        "hyperparameters": {k: v for k, v in rf_model.get_params().items() if isinstance(v, (int, float, str, bool, type(None)))},
        "training_time_seconds": round(rf_train_time, 2),
        "inference_time_seconds": round(rf_inf_time, 4),
        "model_size_mb": round(rf_size_mb, 2),
        "metrics": compute_metrics(y_test, rf_preds),
    }
    (RES_DIR / "rf_baseline_metrics.json").write_text(json.dumps(rf_metrics, indent=2), encoding="utf-8")
    print(f"  MAE=Rs {rf_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {rf_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={rf_metrics['metrics']['raw']['R2']:.4f} | train={rf_train_time:.1f}s | inf={rf_inf_time:.3f}s | size={rf_size_mb:.1f}MB")

    # ------------------------------------------------------------------
    # D. MODEL 3: LIGHTGBM BASELINE
    # ------------------------------------------------------------------
    print("\n[Model 3] LightGBM Baseline (500 trees, num_leaves=31, lr=0.05, MSE)...")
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
    print(f"  MAE=Rs {lgb_base_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {lgb_base_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={lgb_base_metrics['metrics']['raw']['R2']:.4f} | train={lgb_base_train_time:.1f}s | inf={lgb_base_inf_time:.3f}s | size={lgb_base_size_mb:.2f}MB")

    # ------------------------------------------------------------------
    # E. MODEL 4: TUNED REGULARIZED LIGHTGBM (VALIDATION-ONLY, CHECKPOINTED)
    # ------------------------------------------------------------------
    print("\n[Model 4] Focused Regularized LightGBM Tuning (subtrain -> val, early stopping=50)...")
    # (objective, num_leaves, max_depth, lr, min_child_samples, subsample, colsample, reg_alpha, reg_lambda)
    TRIALS = [
        ("regression_l1", 31,  -1, 0.05, 50,  0.85, 0.85, 0.5, 2.0),
        ("regression_l1", 63,  12, 0.05, 50,  0.85, 0.85, 0.5, 2.0),
        ("regression_l1", 63,  -1, 0.05, 40,  0.90, 0.90, 0.1, 1.0),
        ("regression_l1", 95,  14, 0.05, 40,  0.85, 0.85, 0.5, 5.0),
        ("regression_l1", 127, 16, 0.05, 30,  0.85, 0.85, 1.0, 5.0),
        ("regression_l1", 127, -1, 0.05, 20,  1.00, 1.00, 0.0, 0.0),  # mirrors old unregularized winner
        ("regression",    63,  12, 0.05, 50,  0.85, 0.85, 0.5, 2.0),
        ("regression",    95,  14, 0.05, 40,  0.85, 0.85, 0.5, 5.0),
        ("regression",    63,  -1, 0.05, 40,  0.90, 0.90, 0.1, 1.0),
        ("regression",    127, 16, 0.05, 30,  0.85, 0.85, 1.0, 5.0),
    ]

    callbacks = [lgb.early_stopping(stopping_rounds=50, verbose=False), lgb.log_evaluation(period=-1)]
    trials_csv = RES_DIR / "lightgbm_tuning_trials.csv"
    rows = []

    for i, (obj, nl, md, lr, mc, ss, cs, ra, rl) in enumerate(TRIALS, 1):
        params = dict(
            n_estimators=2000,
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
        print(f"  [Trial {i:2d}/{len(TRIALS)}] {obj:<13} nl={nl:3d} md={md:2d} ra={ra} rl={rl} | bi={m.best_iteration_:4d} | val_MAE=Rs {v_mae:,.0f} | val_R2={v_r2:.4f} | {elapsed:.1f}s")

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

    # Refit winning configuration on FULL dev split (train+val), evaluate ONCE on test
    print(f"\n  Refitting best LightGBM config on full dev ({len(y_dev):,} rows, n_estimators={best_n_est})...")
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
    print(f"  MAE=Rs {lgb_tuned_metrics['metrics']['raw']['MAE']:,.0f} | MedAE=Rs {lgb_tuned_metrics['metrics']['raw']['Median_AE']:,.0f} | R2={lgb_tuned_metrics['metrics']['raw']['R2']:.4f} | train={lgb_tuned_train_time:.1f}s | inf={lgb_tuned_inf_time:.3f}s | size={lgb_tuned_size_mb:.2f}MB")

    # ------------------------------------------------------------------
    # F. SAVE COMPARISON TABLE, PREDICTIONS, ERROR BREAKDOWNS, FEATURE IMPORTANCE
    # ------------------------------------------------------------------
    comp_rows = []
    for label, m in [
        ("Median Reference", med_metrics),
        ("Random Forest Baseline", rf_metrics),
        ("LightGBM Baseline", lgb_base_metrics),
        ("LightGBM Tuned (Phase 3B)", lgb_tuned_metrics),
    ]:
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

    # Save tuned LightGBM test predictions & error breakdowns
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

    # Feature importance
    fi_df = pd.DataFrame({
        "feature": dev_artifacts["feature_names"],
        "importance": lgb_tuned.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    fi_df.to_csv(RES_DIR / "lightgbm_tuned_feature_importance.csv", index=False)

    # ------------------------------------------------------------------
    # G. TRAIN-ONLY vs DESCRIPTIVE LOCALITY INTELLIGENCE
    # ------------------------------------------------------------------
    city_err_map = {
        row["city"]: {"MAE": float(row["MAE"]), "Median_AE": float(row["Median_AE"]), "RMSE": float(row["RMSE"])}
        for _, row in city_err_df.iterrows()
    }
    intel_train = build_locality_intel(dev_df, city_err_map, "train_dev_only_no_test_leakage")
    intel_desc = build_locality_intel(df, city_err_map, "full_cleaned_descriptive_app_view")
    (RES_DIR / "locality_intelligence_train_only.json").write_text(json.dumps(intel_train, indent=2), encoding="utf-8")
    (RES_DIR / "locality_intelligence_descriptive.json").write_text(json.dumps(intel_desc, indent=2), encoding="utf-8")

    # Also record exact environment metadata
    env_info = {
        "recorded_at": datetime.now().isoformat(),
        "python": sys.version,
        "sklearn": sklearn.__version__,
        "lightgbm": lgb.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": joblib.__version__,
    }
    (RES_DIR / "environment_versions.json").write_text(json.dumps(env_info, indent=2), encoding="utf-8")

    print("\n=== FINAL PHASE 3B COMPARISON TABLE ===")
    print(comp_df.to_string(index=False))
    print(f"\nAll Phase 3B models saved to: {MODEL_DIR}")
    print(f"All Phase 3B results saved to: {RES_DIR}")


if __name__ == "__main__":
    main()
