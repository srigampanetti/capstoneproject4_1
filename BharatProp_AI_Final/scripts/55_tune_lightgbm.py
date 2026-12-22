"""
55_tune_lightgbm.py  - focused 20-trial search
Uses an internal 80/20 sub-split of the training data.
Does NOT touch the 59,110-row held-out test set.
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score, median_absolute_error)
import joblib

sys.path.append('scripts')
from ml_preprocessing import load_and_preprocess_data

print("========== LIGHTGBM TUNING ==========")
print(f"LightGBM version: {lgb.__version__}")

os.makedirs("results", exist_ok=True)
os.makedirs("models",  exist_ok=True)

# -- 1. Load preprocessed data -----------------------------------------------
data = load_and_preprocess_data()
assert data["X_train"].shape[0] == 236439, "Train rows mismatch - abort."
assert data["X_test"].shape[0]  == 59110,  "Test rows mismatch - abort."

# -- 2. Internal train/validation split (train-only) -------------------------
n = data["X_train"].shape[0]
train_idx, val_idx = train_test_split(np.arange(n), test_size=0.20, random_state=42)

X_csr      = csr_matrix(data["X_train"])
X_subtrain = X_csr[train_idx];  y_subtrain = data["y_train"].iloc[train_idx].values
X_val      = X_csr[val_idx];    y_val      = data["y_train"].iloc[val_idx].values

print(f"Sub-train : {X_subtrain.shape[0]:,}")
print(f"Validation: {X_val.shape[0]:,}")
print(f"Test (untouched): {data['X_test'].shape[0]:,}")

# -- 3. Trial definitions -----------------------------------------------------
# (objective, num_leaves, max_depth, lr, min_child, subsample, colsample, reg_alpha, reg_lambda)
TRIALS = [
    # --- regression (MSE) ---
    ("regression", 31,  -1, 0.05, 50,  0.9, 0.9, 0.1, 1.0),
    ("regression", 63,  -1, 0.05, 50,  0.9, 0.9, 0.1, 1.0),
    ("regression", 63,  12, 0.05, 100, 0.8, 0.8, 0.1, 5.0),
    ("regression", 63,  12, 0.03, 50,  0.9, 0.9, 0.1, 1.0),
    ("regression", 127, 12, 0.05, 50,  0.8, 0.9, 0.1, 1.0),
    ("regression", 127, 16, 0.05, 50,  0.9, 0.9, 0,   0.1),
    ("regression", 31,   8, 0.03, 200, 0.8, 0.8, 1.0, 5.0),
    ("regression", 63,   8, 0.03, 200, 0.8, 0.8, 1.0, 5.0),
    ("regression", 63,  -1, 0.08, 50,  0.8, 0.8, 0,   0.1),
    ("regression", 127, -1, 0.05, 20,  1.0, 1.0, 0,   0  ),
    # --- regression_l1 (MAE objective) ---
    ("regression_l1", 31,  -1, 0.05, 50,  0.9, 0.9, 0.1, 1.0),
    ("regression_l1", 63,  -1, 0.05, 50,  0.9, 0.9, 0.1, 1.0),
    ("regression_l1", 63,  12, 0.05, 100, 0.8, 0.8, 0.1, 5.0),
    ("regression_l1", 63,  12, 0.03, 50,  0.9, 0.9, 0.1, 1.0),
    ("regression_l1", 127, 12, 0.05, 50,  0.8, 0.9, 0.1, 1.0),
    ("regression_l1", 127, 16, 0.05, 50,  0.9, 0.9, 0,   0.1),
    ("regression_l1", 31,   8, 0.03, 200, 0.8, 0.8, 1.0, 5.0),
    ("regression_l1", 63,   8, 0.03, 200, 0.8, 0.8, 1.0, 5.0),
    ("regression_l1", 63,  -1, 0.08, 50,  0.8, 0.8, 0,   0.1),
    ("regression_l1", 127, -1, 0.05, 20,  1.0, 1.0, 0,   0  ),
]

callbacks = [
    lgb.early_stopping(stopping_rounds=50, verbose=False),
    lgb.log_evaluation(period=-1),
]

rows = []
for i, (obj, nl, md, lr, mc, ss, cs, ra, rl) in enumerate(TRIALS, 1):
    params = dict(
        n_estimators      = 3000,
        objective         = obj,
        metric            = "mae",
        num_leaves        = nl,
        max_depth         = md,
        learning_rate     = lr,
        min_child_samples = mc,
        subsample         = ss,
        colsample_bytree  = cs,
        reg_alpha         = ra,
        reg_lambda        = rl,
        random_state      = 42,
        n_jobs            = -1,
        verbosity         = -1,
    )
    if ss < 1.0:
        params["subsample_freq"] = 1

    t0 = time.time()
    m = lgb.LGBMRegressor(**params)
    m.fit(X_subtrain, y_subtrain, eval_set=[(X_val, y_val)], callbacks=callbacks)
    elapsed = time.time() - t0

    preds   = m.predict(X_val)
    v_mae   = mean_absolute_error(y_val, preds)
    v_rmse  = np.sqrt(mean_squared_error(y_val, preds))
    v_r2    = r2_score(y_val, preds)
    v_medae = median_absolute_error(y_val, preds)

    rows.append(dict(
        trial=i, objective=obj,
        num_leaves=nl, max_depth=md, learning_rate=lr,
        min_child_samples=mc, subsample=ss, colsample_bytree=cs,
        reg_alpha=ra, reg_lambda=rl,
        best_iteration=m.best_iteration_,
        val_MAE=v_mae, val_RMSE=v_rmse, val_R2=v_r2, val_MedianAE=v_medae,
        train_time_s=elapsed,
    ))
    
    # Save incrementally AFTER each trial (Before printing to console)
    trials_df = pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)
    trials_df.to_csv("results/lightgbm_tuning_trials.csv", index=False)
    
    print(f"[{i:>2}] obj={obj:<15} nl={nl:>3} md={md:>3} lr={lr:.2f} mc={mc:>3} "
          f"| bi={m.best_iteration_:>5} | val_MAE={v_mae:>13,.0f} | R2={v_r2:.4f} | {elapsed:.1f}s")

# -- 4. Save trials -----------------------------------------------------------
trials_df = pd.DataFrame(rows).sort_values("val_MAE").reset_index(drop=True)
trials_df.to_csv("results/lightgbm_tuning_trials.csv", index=False)
print(f"\nSaved {len(trials_df)} trials -> results/lightgbm_tuning_trials.csv")

print("\n===== TOP 10 BY VAL MAE =====")
print(trials_df.head(10)[
    ["trial","objective","num_leaves","max_depth","learning_rate",
     "min_child_samples","reg_alpha","reg_lambda",
     "best_iteration","val_MAE","val_RMSE","val_R2","val_MedianAE"]
].to_string(index=False))

# -- 5. Select best -----------------------------------------------------------
best = trials_df.iloc[0]
print("\n===== BEST CONFIG =====")
print(best.to_string())

best_params = {
    "objective":         best["objective"],
    "num_leaves":        int(best["num_leaves"]),
    "max_depth":         int(best["max_depth"]),
    "learning_rate":     float(best["learning_rate"]),
    "min_child_samples": int(best["min_child_samples"]),
    "subsample":         float(best["subsample"]),
    "colsample_bytree":  float(best["colsample_bytree"]),
    "reg_alpha":         float(best["reg_alpha"]),
    "reg_lambda":        float(best["reg_lambda"]),
    "best_iteration":    int(best["best_iteration"]),
    "val_MAE":           float(best["val_MAE"]),
    "val_RMSE":          float(best["val_RMSE"]),
    "val_R2":            float(best["val_R2"]),
    "val_MedianAE":      float(best["val_MedianAE"]),
    "random_state":      42,
    "n_jobs":            -1,
}
with open("results/lightgbm_best_params.json", "w") as f:
    json.dump(best_params, f, indent=4)
print("Saved -> results/lightgbm_best_params.json")

# -- 6. Train final model on FULL 236,439-row training set -------------------
print("\n===== TRAINING FINAL TUNED MODEL (full training set) =====")
final_n_est = int(best["best_iteration"] * 1.10)  # 10% buffer for full data
final_params = {k: v for k, v in best_params.items()
                if k not in ("best_iteration","val_MAE","val_RMSE","val_R2","val_MedianAE")}
final_params["n_estimators"] = final_n_est
final_params["metric"]       = "mae"
final_params["verbosity"]    = -1
if best_params["subsample"] < 1.0:
    final_params["subsample_freq"] = 1

t0 = time.time()
final_model = lgb.LGBMRegressor(**final_params)
final_model.fit(data["X_train"], data["y_train"])
train_time = time.time() - t0
print(f"Trained on {data['X_train'].shape[0]:,} rows in {train_time:.2f}s, n_estimators={final_n_est}")

# -- 7. Evaluate on held-out test set (ONE SHOT) ------------------------------
print("\n===== FINAL TEST EVALUATION =====")
t0 = time.time()
test_preds = final_model.predict(csr_matrix(data["X_test"]))
inf_time   = time.time() - t0

y_test  = data["y_test"].values
t_mae   = mean_absolute_error(y_test, test_preds)
t_rmse  = np.sqrt(mean_squared_error(y_test, test_preds))
t_r2    = r2_score(y_test, test_preds)
t_medae = median_absolute_error(y_test, test_preds)
neg_cnt = int((test_preds < 0).sum())
nan_cnt = int(np.isnan(test_preds).sum())
inf_cnt = int(np.isinf(test_preds).sum())
max_err = float(np.abs(y_test - test_preds).max())

print(f"MAE             : {t_mae:>18,.2f}")
print(f"RMSE            : {t_rmse:>18,.2f}")
print(f"R2              : {t_r2:>18.6f}")
print(f"Median Abs Error: {t_medae:>18,.2f}")
print(f"Training time   : {train_time:.2f}s")
print(f"Inference time  : {inf_time:.4f}s")
print(f"Negative preds  : {neg_cnt}")
print(f"NaN preds       : {nan_cnt}")
print(f"Inf preds       : {inf_cnt}")
print(f"Max abs error   : {max_err:>18,.0f}")

# -- 8. Save metrics ----------------------------------------------------------
tuned_metrics = {
    "model":                  "LGBMRegressor (tuned)",
    "lightgbm_version":       lgb.__version__,
    "target":                 "price",
    "target_unit":            "INR",
    "train_rows":             int(data["X_train"].shape[0]),
    "test_rows":              int(data["X_test"].shape[0]),
    "encoded_feature_count":  int(data["X_train"].shape[1]),
    "hyperparameters":        final_params,
    "selected_by":            "validation MAE (train-only tuning)",
    "MAE":                    t_mae,
    "RMSE":                   t_rmse,
    "R2":                     t_r2,
    "median_absolute_error":  t_medae,
    "negative_predictions":   neg_cnt,
    "max_absolute_error":     max_err,
    "training_time_seconds":  train_time,
    "inference_time_seconds": inf_time,
    "random_state":           42,
}
with open("results/lightgbm_tuned_metrics.json", "w") as f:
    json.dump(tuned_metrics, f, indent=4)
print("Saved -> results/lightgbm_tuned_metrics.json")

# -- 9. Save predictions ------------------------------------------------------
preds_df = data["X_test_original"].copy()
preds_df["actual_price"]    = y_test
preds_df["predicted_price"] = test_preds
preds_df["residual"]        = preds_df["actual_price"] - preds_df["predicted_price"]
preds_df["absolute_error"]  = preds_df["residual"].abs()
preds_df.to_csv("results/lightgbm_tuned_test_predictions.csv", index=False)
print("Saved -> results/lightgbm_tuned_test_predictions.csv")

# -- 10. Feature importance ---------------------------------------------------
fi_df = pd.DataFrame({
    "feature":    data["feature_names"],
    "importance": final_model.feature_importances_,
}).sort_values("importance", ascending=False).reset_index(drop=True)
fi_df.to_csv("results/lightgbm_tuned_feature_importance.csv", index=False)
print("Saved -> results/lightgbm_tuned_feature_importance.csv")
print("\n===== TOP 20 FEATURES =====")
print(fi_df.head(20).to_string(index=False))

# -- 11. Save bundle ----------------------------------------------------------
bundle = {
    "model":               final_model,
    "encoder":             data["encoder"],
    "location_mapping":    data["location_mapping"],
    "coordinate_medians":  data["coordinate_medians"],
    "feature_names":       data["feature_names"],
    "numeric_columns":     data["numeric_columns"],
    "categorical_columns": data["categorical_columns"],
    "hyperparameters":     final_params,
}
joblib.dump(bundle, "models/lightgbm_tuned_bundle.joblib")
print("Saved -> models/lightgbm_tuned_bundle.joblib")
print("\nTUNING COMPLETE.")
