# BharatProp AI

**Indian residential valuation and decision-support platform**, built with Streamlit, LightGBM and Plotly.

It estimates residential listing prices with a leak-free model and adds comparable listings, risk screening, scenario modeling, batch CSV evaluation and PDF reports.

> **Disclosure:** Valuations are *advertised listing prices*, not registered transaction prices. Risk scores are heuristic screening indicators. Growth curves are illustrative assumption-based scenarios, not forecasts or guaranteed returns.

## Features

| Page | What it does |
|---|---|
| Home | Dataset summary, quick search, featured listings, city coverage |
| Property Explorer | Filter, sort and browse sample listings, then send one to valuation |
| AI Price Prediction | LightGBM estimate, locality/city benchmarks, driver chart, comparables |
| Investment Risk | Heuristic 0–100 score with a 5-factor breakdown |
| Market Insights | City rate per sq.ft, listing share, scenario bands |
| Property Comparison | Side-by-side valuation, rate, risk and verdict |
| Investment Decision | BUY / HOLD / AVOID based on ratio and risk thresholds |
| Location Explorer | Interactive map of listings with valid coordinates |
| Batch CSV Evaluator | Up to 500 rows (5 MB), row-level error handling, safe CSV export |
| Model Performance | Evaluation metrics, leakage checks, model comparisons |
| Reports | Valuation summary preview and PDF download |

## Dataset

256,984 cleaned and deduplicated residential listings across 9 Indian metros (14 source city labels, as Kolkata is split across 6).

## Model

- **Algorithm:** Tuned LightGBM (`regression_l1`, 1,980 trees, 1,265 features, 7.39 MB)
- **Path:** `models/phase3b_v1/lightgbm_tuned_bundle.joblib`
- **Split:** `GroupShuffleSplit` (seed 42), with no exact-row or feature-tuple overlap between train and test
- **Rollback:** set `BHARATPROP_MODEL_VERSION=legacy`

### Holdout results (51,366 rows)

| Model | MAE (₹ lakh) | MedAE (₹ lakh) | RMSE (₹ lakh) | R² |
|---|---|---|---|---|
| Median reference | 144.92 | — | — | -0.0524 |
| Random Forest baseline | 93.13 | — | — | 0.6821 |
| LightGBM baseline | 45.60 | — | 162.80 | 0.8907 |
| **LightGBM tuned (active)** | **37.99** | **8.21** | **164.78** | **0.8880** |

Tuning lowered MAE, while RMSE and R² are slightly worse than the LightGBM baseline. The Random Forest used `max_features='sqrt'` because of runtime limits, so the comparison with it is not fully like-for-like.

## Getting started

Requires Python 3.9–3.11.

```bash
git clone https://github.com/Sri4803/capstoneproject4_1.git
cd capstoneproject4_1/BharatProp_AI_Final

python -m venv venv
# Windows PowerShell
.\venv\Scripts\Activate.ps1
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

The app runs at <http://localhost:8501>.

## Tests

```bash
python scripts/test_complete_system.py
python scripts/test_phase3b_ml.py
python scripts/test_regression_phase3a.py
python scripts/test_regression_phase3c.py
python scripts/test_regression_phase3d.py
python scripts/test_phase3e_qa.py
```

CLI demo:

```bash
python scripts/quick_test_cli.py
```

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub.
2. Make sure these are committed inside `BharatProp_AI_Final/`:
   - `models/phase3b_v1/lightgbm_tuned_bundle.joblib`
   - `data/phase3c_v1/featured_properties_sample_v2.csv`
   - `results/phase3b_v1/`
   - `assets/images/`
3. Set the main file path to `BharatProp_AI_Final/app.py`.
4. Select Python 3.9–3.11 and deploy. No API keys, database or map token is needed.

## Limitations

- Training labels are online asking prices, not transaction prices.
- Gurgaon and 5 Kolkata sub-zones have no valid coordinates in the source data.
- Native TreeSHAP can be numerically unreliable for deep L1 trees. The app checks additivity and falls back to local what-if sensitivity.
- Property photos are generic illustrations, not the actual listings.
