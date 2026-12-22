# BharatProp AI — Phase 3B Completion Report

**Project Directory:** `c:\Users\MANOGNA\Downloads\Real Estate Analyzer (Random Forest Model)\Real Estate Analyzer REDESIGN`
**Phase:** Phase 3B — ML Integrity, Data Quality & Honest Model Re-evaluation
**Date:** 2026-12-22
**Status:** **COMPLETED & VERIFIED** *(Candidate models saved separately — active production model NOT yet replaced)*

> **Preservation Guarantee:** The Phase 2 backup ZIP, Phase 3A checkpoint (`checkpoints/phase3a/`), original datasets (`data/processed/`), original model bundles (`models/*.joblib`), and historical results (`results/*.csv`, `*.json`) were **NOT modified or overwritten**. All Phase 3B artifacts live in separately versioned directories (`data/phase3b_v1/`, `models/phase3b_v1/`, `results/phase3b_v1/`).

---

## 1. Data Leakage Investigation Report (Reproduced Findings)

We reproduced the exact Phase 1 audit metrics against `data/processed/baseline_features_imputed.csv` (295,549 rows × 15 cols) and `data/processed/master_properties_ml_ready.csv` (295,549 rows × 26 cols):

| Metric | Original Baseline Split (`train_test_split`, seed=42) | Phase 3B Clean Group-Aware Split |
|---|---:|---:|
| Total rows before cleaning | `295,549` | `295,549` |
| Unique full rows (14 features + `price`) | `257,154` | `256,984` *(post outlier clean)* |
| Exact full-row duplicates | **`38,395`** (12.99%) | **`0`** |
| Feature-only duplicate rows | **`97,663`** (`197,886` unique tuples) | Retained *within* same split |
| **Test exact rows also in train** | **`10,395 / 59,110` (17.59%)** | **`0 / 51,366` (0.00%)** |
| **Test feature tuples also in train** | **`24,565 / 59,110` (41.56%)** | **`0 / 51,366` (0.00%)** |
| Train/Val exact & feature overlap | N/A | **`0` / `0`** |
| Val/Test exact & feature overlap | N/A | **`0` / `0`** |

### Why conflicting prices were NOT deleted
- `25,951` identical-feature groups contain `>1` distinct price (`85,163` total rows after exact dedup).
- Price max/min ratio quantiles across conflicting groups: **50th = `1.10×`**, **75th = `1.27×`**, **90th = `1.70×`**, **99th = `7.73×`**.
- These reflect genuine unmodeled variance (floor, facing, tower, age, negotiation). Deleting them blindly would discard real market dispersion; instead, **`GroupShuffleSplit` grouped by the 14-feature tuple hash** keeps all matching feature rows together in the same partition.
- *Why not group purely by `property_id`?* In `master_properties_ml_ready.csv`, some builders reuse one `property_id` across up to **197** distinct unit configurations/localities (`property_id` overlap across dev/test: `6,889` rows).

---

## 2. Data Cleaning Summary (`data/phase3b_v1/cleaning_summary.json`)

| Step | Rows Before | Rows After | Removed | Justification |
|---|---:|---:|---:|---|
| 0. Baseline loaded | `295,549` | `295,549` | `0` | Loaded unchanged |
| 1. `price >= ₹1,00,000` | `295,549` | `295,529` | `20` (0.007%) | Removes clearly erroneous/rental-misclassified values (`min = ₹3,000`) |
| 2. `100 <= area_sqft <= 50,000` | `295,529` | `295,466` | `63` (0.021%) | Removes impossible tiny areas (`min = 14`) & non-residential tracts (`max = 3.92M`) |
| 3. `₹100 <= price/sqft <= ₹200,000` | `295,466` | `295,377` | `89` (0.030%) | Removes ratio typos (`max = ₹307,017/sqft`) while keeping affordable plots (`bedrooms == 0`: 63,955 rows retained) |
| 4. Coordinate bounds check | `295,377` | `295,377` | `0` nulled | Zero coordinates outside India bounds; 10,328 missing rows belong to `RE_Combined` |
| 5. Exact `(features + price)` deduplication | `295,377` | **`256,984`** | **`38,393` (12.998%)** | Eliminates verbatim duplicate leakage |

**Cleaned Dataset Stats:** Price `₹1.00L` to `₹89.90 Cr` (median `₹74.0L+`, genuine luxury preserved); Area `100` to `50,000 sq.ft`; Sources: `Makaan` + `RE_Combined`; City labels: 14 labels representing 9 distinct metros.

---

## 3. Train / Validation / Test Split Details

- **Method:** Two-stage `GroupShuffleSplit(random_state=42)` grouped by 14-feature tuple hash.
- **Counts:** `subtrain = 164,281` (63.9%) | `val = 41,337` (16.1%) | `dev (train+val) = 205,618` (80.0%) | `test = 51,366` (20.0%, untouched).
- **Preprocessing Fit:** Rare-location threshold (`>= 20` rows), city-level coordinate medians (with global fallback), and `OneHotEncoder(handle_unknown="ignore")` fitted **exclusively on training data** (`subtrain` during tuning; `dev` during final test refit → `1,265` encoded columns).

---

## 4. Original (Leaky) vs. Phase 3B (Leak-Free) Model Performance

### A. Phase 3B Honest Holdout Results (`51,366` untouched test rows, Raw vs Clipped `>= ₹1L`)

| Model | MAE Raw | Median AE Raw | RMSE Raw | R² Raw | MAE Clipped | Neg. Preds | Max Abs. Err | Train (s) | Inf. (s) | Size (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Median Reference** | ₹144.92L | ₹42.00L | ₹505.09L | `-0.0524` | ₹144.92L | `0` | ₹89.05 Cr | `0.01s` | `0.001s` | `0.00` |
| **RF Baseline** *(`max_features='sqrt'`)* | ₹93.13L | ₹48.95L | ₹277.61L | `0.6821` | ₹93.13L | `0` | ₹65.40 Cr | `78.38s` | `0.543s` | `5.40` |
| **LightGBM Baseline** *(500 trees, MSE)* | ₹45.60L | ₹14.50L | **`₹162.80L`** | **`0.8907`** | ₹45.58L | `32` | ₹63.20 Cr | **`12.32s`** | `1.383s` | **`0.50`** |
| **LightGBM Tuned** *(1,980 trees, L1)* | **`₹37.99L`** | **`₹8.21L`** | ₹164.78L | `0.8880` | **`₹37.98L`** | `22` | **`₹60.95 Cr`** | `138.82s` | `26.593s` | `7.39` |

*(Note on RF: On `sklearn 1.6.1` Windows, a 4-tree benchmark showed `max_features=1.0` took `96.90s` [est. `~40 min` for 100 trees] and `max_features=0.3` took `34.59s` [est. `~14 min`]. Therefore Phase 3B used `max_features='sqrt'` (35 features/split). With 1,265 sparse one-hot columns, ~97% of splits never see `area_sqft`/coords/bedrooms, explaining the drop to `R²=0.6821` — this is **not** an apples-to-apples tuned RF comparison.)*

### B. Before vs After Leakage Correction (Same Model Families)

| Model | Original (Leaky) MAE | Phase 3B (Leak-Free) MAE | Δ MAE | Original MedAE | Phase 3B MedAE | Original R² | Phase 3B R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| **LightGBM Baseline** | ₹41.01L | ₹45.60L | **+11.2%** | ₹13.54L | ₹14.50L | `0.8896` | **`0.8907`** |
| **LightGBM Tuned** | ₹33.04L | ₹37.99L | **+15.0%** | ₹6.75L | ₹8.21L | `0.8855` | **`0.8880`** |

**Key Insight:** Removing exact duplicate leakage caused the *true* holdout MAE to rise honestly by **+₹4.95L (+15.0%)** for Tuned LightGBM (`₹33.04L → ₹37.99L`) and **+₹1.46L (+21.6%)** in Median AE (`₹6.75L → ₹8.21L`). Meanwhile, **R² slightly improved (`0.8855 → 0.8880`)** because removing extreme data typos and using city-level coordinate imputation reduced the worst variance-driving errors.

### C. Validation-Only Regularization Tuning Summary (`lightgbm_tuning_trials.csv`)

- **Trial 6 (`regression_l1`, `num_leaves=127, max_depth=-1, ra=0, rl=0, bi=1800` → refit `1980`)** achieved best `val_MAE = ₹38.13L` (`val_R² = 0.8891`).
- **Best regularized L1 (Trial 5: `nl=127, md=16, ra=1.0, rl=5.0`)** achieved `val_MAE = ₹39.72L` (`val_R² = 0.8788`).
- **Best regularized MSE (Trial 8: `nl=95, md=14, ra=0.5, rl=5.0, bi=626`)** achieved the **highest `val_R² = 0.8952`** in just `21.7s` — illustrating the L1-vs-MSE trade-off (L1 optimizes MAE/MedAE; MSE optimizes RMSE/R²).

### D. Phase 3B Tuned LightGBM Error by Price Band & City (Selected)

| Price Band | Count | MAE | Median AE | RMSE |
|---|---:|---:|---:|---:|
| `< 25L` | `7,044` | ₹6.27L | ₹2.88L | ₹21.19L |
| `25L–50L` | `10,813` | ₹7.53L | ₹4.27L | ₹19.04L |
| `50L–1Cr` | `14,657` | ₹11.17L | ₹6.64L | ₹22.80L |
| `1–2Cr` | `9,336` | ₹25.46L | ₹15.91L | ₹52.62L |
| `2–5Cr` | `6,144` | ₹57.79L | ₹38.08L | ₹93.06L |
| `> 5Cr` | `3,372` | ₹317.15L | ₹140.12L | ₹621.12L |

Largest city-label errors: `Kolkata Central` (`n=9`, MAE `₹138.4L`), `Delhi` (`n=6,936`, MAE `₹106.8L`, MedAE `₹14.8L`), `Gurgaon` (`n=1,053`, MAE `₹57.9L`, MedAE `₹26.5L`). Lowest errors: `Kolkata West` (`n=24`, MAE `₹6.74L`), `Lucknow` (`n=1,987`, MAE `₹10.17L`, MedAE `₹4.09L`), `Kolkata North` (`n=180`, MAE `₹15.18L`).

**Top 5 Features (Split Count):** `area_sqft` (66,247), `Latitude` (32,395), `Longitude` (31,342), `bedrooms` (9,536), `Property_building_status_ACTIVE` (5,441).

---

## 5. Evaluation Visualizations Generated (`results/phase3b_v1/plots/`)

Generated with Plotly (no extra packages installed in `venv`; standalone interactive `.html` files):

1. `01_actual_vs_predicted.html`
2. `02_residual_distribution.html`
3. `03_model_performance_comparison.html`
4. `04_error_by_city.html`
5. `05_error_by_price_band.html`
6. `06_feature_importance.html`
7. `07_before_vs_after_leakage.html`

---

## 6. Model Selection Recommendation (Awaiting Your Approval)

- **Recommended Primary Candidate:** **`models/phase3b_v1/lightgbm_tuned_bundle.joblib`**
  - Lowest MAE (`₹37.99L`) and lowest Median AE (`₹8.21L`) on the leak-free test set.
  - Compact deployment footprint: **`7.39 MB`** (5× smaller than old `38.04 MB` bundle).
  - Zero `scikit-learn` version mismatch warning (`sklearn 1.6.1`, `lightgbm 4.6.0`, `joblib 1.5.3`).
- **Strong Lightweight Alternative:** `lightgbm_baseline_bundle.joblib` (`0.50 MB`, `12.3s` train, `1.38s` batch inference, highest `R² = 0.8907`, lowest `RMSE = ₹162.80L`) if sub-second batch speed or ultra-small size matters more than median-buyer error.
- **Note:** The active production model in `models/lightgbm_tuned_bundle.joblib` has **NOT** been replaced yet — awaiting your approval.

---

## 7. Locality Intelligence & Compatibility

- Saved **`locality_intelligence_train_only.json`** (`202,763` dev-only rows, `4,859` localities — zero test leakage for evaluation) separately from **`locality_intelligence_descriptive.json`** (`253,405` full cleaned rows, `5,208` localities — descriptive market browsing).
- Exact environment versions recorded in `results/phase3b_v1/environment_versions.json` (`Python 3.9.13`, `sklearn 1.6.1`, `lightgbm 4.6.0`, `pandas 2.3.3`, `numpy 2.0.2`, `joblib 1.5.3`).
- Existing `venv` was **not** modified. All 3 Phase 3B bundles load with **zero `InconsistentVersionWarning`**.

---

## 8. Regression Test Results (`.\venv\Scripts\python.exe`)

| Suite | Result | Duration |
|---|---|---|
| `scripts/test_phase3b_ml.py` *(leakage proof, zero sklearn warning, locality split honesty, candidate bundle E2E, plots)* | **5 / 5 PASSED** (`OK`) | `0.873s` |
| `scripts/test_complete_system.py` *(original backend suite on untouched active app)* | **10 / 10 PASSED** (`OK`) | `0.732s` |
| `scripts/test_regression_phase3a.py` *(Phase 3A functional + 9-page `AppTest`)* | **10 / 10 PASSED** (`OK`) | `4.829s` |

**Total: 25 / 25 tests passing.**

---

## 9. Files Created / Preserved

- **Checkpoints:** `checkpoints/phase3a/` (9 files + SHA-256 `manifest.json`)
- **Versioned Data:** `data/phase3b_v1/` (`cleaned_dedup_dataset.csv`, `split_indices.npz`, `cleaning_summary.json`, `leakage_proof.json`)
- **Versioned Models:** `models/phase3b_v1/` (`rf_baseline_bundle.joblib`, `lightgbm_baseline_bundle.joblib`, `lightgbm_tuned_bundle.joblib`)
- **Versioned Results & Plots:** `results/phase3b_v1/` (metrics JSONs, comparison CSVs, error CSVs, feature importance, tuning trials, train-only & descriptive locality intelligence, `environment_versions.json`, `plots/*.html`)
- **Scripts:** `scripts/phase3b_prepare_data.py`, `scripts/phase3b_train_and_eval.py`, `scripts/phase3b_run_lgb.py`, `scripts/phase3b_run_rf.py`, `scripts/phase3b_generate_plots.py`, `scripts/test_phase3b_ml.py`
- **Report:** `PHASE_3B_COMPLETION_REPORT.md`

---

## 10. Research Paper Sections & Metrics to Update

1. **Section III-C (Dataset):** Update cleaned unique count (`295,549` → `256,984`), exact duplicate removal (`38,393`), outlier rules, `RE_Combined` coordinate gap (`10,328` rows), and `9 metros / 14 dataset city-labels`.
2. **Section IV-E (Validation):** Document `GroupShuffleSplit` on 14-feature tuple hash (`164,281 / 41,337 / 51,366`) proving `0` exact-row & `0` feature-tuple leakage; explain retained conflicting-price groups.
3. **Section V-C (Table I):** Report **both** original leaky metrics (`MAE ₹33.04L`) and corrected leak-free metrics (`MAE ₹37.99L`, `MedAE ₹8.21L`, `RMSE ₹164.78L`, `R² 0.8880`, raw vs clipped, negative preds `22`).
4. **Section V-D (Segment Analysis):** Replace city/price-band tables and top features with `results/phase3b_v1/` outputs.
5. **Section VI (Limitations):** Mention advertised listing prices, absence of longitudinal dates, `max_features='sqrt'` constraint on RF, and residual `22` negative raw predictions clipped at inference.

---

## 11. Next Step (Awaiting Approval)

Please review `PHASE_3B_COMPLETION_REPORT.md` and confirm:
1. Whether to activate `models/phase3b_v1/lightgbm_tuned_bundle.joblib` (+ `locality_intelligence_descriptive.json`) as the active app model in Phase 3C.
2. Approval to begin **Phase 3C — Feature Restoration & Enhancement** (restoring Batch CSV Evaluator, Model Performance & Metrics page, clean `featured_properties_sample.csv` with `property_id`, comparable listings, and feature-level explanations).
