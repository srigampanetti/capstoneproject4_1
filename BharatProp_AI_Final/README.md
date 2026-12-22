# BharatProp AI — Indian Residential Valuation & Decision-Support Platform

A commercial-style Indian PropTech capstone web application built with **Streamlit**, **LightGBM**, and **Plotly**, combining leak-free residential listing-price estimation, comparable market listings, heuristic risk screening, assumption-based scenario modeling, batch CSV evaluation, and PDF report exports.

> **Important Disclosure:** All valuations represent **advertised listing prices** (not registered transaction prices). Risk scores are **heuristic screening indicators**, and future growth curves are **illustrative assumption-based scenarios** rather than validated forecasts or guaranteed returns.

---

## Key Features (11 Pages)

1. **Home** — Editorial landing page with architectural imagery (labeled *Illustrative Photo*), live dataset summary stats, integrated quick search, featured genuine listings, top city coverage, and workflow overview.
2. **Property Explorer** — Browse genuine sample listings (`featured_properties_sample_v2.csv`) with city/locality/BHK/price/type filters, sorting, pagination, safe alphanumeric IDs, and one-click handoff to valuation.
3. **AI Price Prediction** — Interactive property form backed by the active leak-free **LightGBM (`phase3b_v1`)** model, locality/city median benchmarks, local model driver chart (TreeSHAP with additivity guard & active-model local sensitivity fallback), and comparable advertised listings.
4. **Investment Risk** — Heuristic 0–100 risk score gauge and 5-factor penalty breakdown with explicit methodology disclosure.
5. **Market Insights** — Cross-sectional city rate/sq.ft charts, listing share breakdown, and assumption-based compounding scenario bands.
6. **Property Comparison** — Balanced side-by-side comparison across properties, valuation, rate/sq.ft, risk, and heuristic verdicts.
7. **Investment Decision** — Transparent `BUY` / `HOLD` / `AVOID` decision banner tied directly to backend ratio and risk thresholds.
8. **Location Explorer** — Token-free Plotly interactive map (`scatter_map`) displaying only valid geographic coordinates with honest handling of missing regions.
9. **Batch CSV Evaluator** — Template download, 5 MB upload guard, UTF-8/Latin-1 safe parsing, row-level error isolation (up to 500 rows), progress bar, KPI summary, and formula-injection-safe CSV export.
10. **Model Performance** — Genuine Phase 3B evaluation metrics, zero-leakage proof, historical vs. corrected comparisons, and Random Forest `max_features='sqrt'` fairness disclosure.
11. **Reports** — Branded valuation summary preview and downloadable PDF report containing metrics and limitations.

---

## Architecture & Active ML Model

- **Dataset Coverage:** **256,984** deduplicated & cleaned residential listings spanning **9 distinct Indian metros** (**14 source city labels** — Kolkata is split across 6 labels in the source dataset).
- **Active Model:** `models/phase3b_v1/lightgbm_tuned_bundle.joblib`
  - **Algorithm:** Tuned LightGBM (`regression_l1`, `1,980` trees, `1,265` features, **7.39 MB**)
  - **Split Strategy:** Leak-free `GroupShuffleSplit` (`seed=42`) — **0 exact-row overlap** and **0 feature-tuple overlap** between train and holdout test sets.
  - **Holdout Test Performance (51,366 rows, raw outputs):**

| Model | MAE (₹ Lakh) | MedAE (₹ Lakh) | RMSE (₹ Lakh) | R² | Size |
|---|---:|---:|---:|---:|---:|
| Median Reference | ₹144.92L | — | — | -0.0524 | — |
| Random Forest Baseline (`max_features='sqrt'`) | ₹93.13L | — | — | 0.6821 | 5.40 MB |
| LightGBM Baseline | ₹45.60L | — | ₹162.80L | 0.8907 | 0.50 MB |
| **LightGBM Tuned (`phase3b_v1`, Active)** | **₹37.99L** | **₹8.21L** | **₹164.78L** | **0.8880** | **7.39 MB** |

*(Legacy model rollback is supported via environment variable `BHARATPROP_MODEL_VERSION=legacy`.)*

---

## Local Setup & Run Commands

```bash
# 1. Activate virtual environment (Windows PowerShell)
.\venv\Scripts\Activate.ps1
# (Linux/macOS: source venv/bin/activate)

# 2. Install pinned runtime dependencies
pip install -r requirements.txt

# 3. Launch the Streamlit application
streamlit run app.py
```

The app runs at `http://localhost:8501`.

### Running Tests
```bash
python scripts/test_complete_system.py
python scripts/test_phase3b_ml.py
python scripts/test_regression_phase3a.py
python scripts/test_regression_phase3c.py
python scripts/test_regression_phase3d.py
python scripts/test_phase3e_qa.py
```

### Interactive CLI Demo
```bash
python scripts/quick_test_cli.py
```

---

## Streamlit Community Cloud Deployment

1. Push the repository to GitHub (`.gitignore` already excludes `venv/`, `backup_before_redesign/`, `checkpoints/`, raw CSVs, and legacy >100 MB models).
2. In Streamlit Community Cloud, select:
   - **Main file path:** `app.py`
   - **Python version:** `3.9`–`3.11` (compatible with `requirements.txt` pins)
3. Ensure `models/phase3b_v1/lightgbm_tuned_bundle.joblib`, `data/phase3c_v1/featured_properties_sample_v2.csv`, `results/phase3b_v1/`, and `assets/images/` are committed.
4. Deploy — no external API keys, databases, or map tokens are required.

---

## Known Limitations
- **Listing vs. Transaction Prices:** Training labels reflect advertised online asking prices.
- **Geographic Gaps:** Gurgaon and 5 Kolkata sub-zones lack valid latitude/longitude coordinates in the source data and are honestly disclosed rather than fabricated.
- **L1 TreeSHAP Guard:** Deep `regression_l1` LightGBM trees can trigger numerical corruption in native `pred_contrib=True`; the app guards additivity mathematically and falls back to **Active-Model Local Sensitivity (What-If Deltas)**.
- **Random Forest Comparison Fairness:** Phase 3B RF used `max_features='sqrt'` due to runtime limits on 1,265 sparse one-hot features under `sklearn 1.6.1` on Windows.
- **Illustrative Media:** Property photographs in `assets/images/` are generic architectural illustrations, not actual photos of individual listings.
