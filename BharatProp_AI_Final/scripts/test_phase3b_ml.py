"""
test_phase3b_ml.py  -  Phase 3B ML Integrity, Compatibility & Integration Tests

Verifies:
1. Leakage proof JSON confirms 0 exact-row and 0 feature-tuple overlap across all splits.
2. All 3 newly trained bundles load cleanly with ZERO sklearn version mismatch warning.
3. Exact feature schema compatibility with analytics_engines.py (6 numeric, 8 categorical).
4. Candidate LightGBM Tuned bundle runs end-to-end through predict -> risk -> trend -> decision
   -> compare -> PDF generation (via temporary monkeypatch; production model stays untouched!).
5. Train-only vs descriptive locality intelligence JSONs are separated & valid.
"""

import json
import sys
import unittest
import warnings
from pathlib import Path

import joblib
import pandas as pd
import sklearn

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_DIR = PROJECT_ROOT / "data" / "phase3b_v1"
MODEL_DIR = PROJECT_ROOT / "models" / "phase3b_v1"
RES_DIR = PROJECT_ROOT / "results" / "phase3b_v1"

import scripts.analytics_engines as ae
from scripts.pdf_report_generator import generate_property_pdf_bytes


class TestPhase3BMLIntegrity(unittest.TestCase):

    def test_01_zero_leakage_proof(self):
        proof = json.loads((DATA_DIR / "leakage_proof.json").read_text(encoding="utf-8"))
        self.assertEqual(proof["exact_row_overlap_train_test"], 0)
        self.assertEqual(proof["exact_row_overlap_train_val"], 0)
        self.assertEqual(proof["exact_row_overlap_val_test"], 0)
        self.assertEqual(proof["feature_tuple_overlap_train_test"], 0)
        self.assertEqual(proof["feature_tuple_overlap_train_val"], 0)
        self.assertEqual(proof["feature_tuple_overlap_val_test"], 0)
        self.assertEqual(
            proof["train_rows"] + proof["val_rows"] + proof["test_rows"],
            proof["total_cleaned_rows"],
        )

    def test_02_bundles_load_without_sklearn_version_mismatch(self):
        for fname in [
            "rf_baseline_bundle.joblib",
            "lightgbm_baseline_bundle.joblib",
            "lightgbm_tuned_bundle.joblib",
        ]:
            path = MODEL_DIR / fname
            self.assertTrue(path.exists(), f"Missing bundle: {path}")
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                bundle = joblib.load(path)
            version_warns = [w for w in caught if "InconsistentVersionWarning" in str(w.category)]
            self.assertEqual(len(version_warns), 0, f"Version warning on {fname}: {version_warns}")
            self.assertEqual(bundle["sklearn_version"], sklearn.__version__)
            self.assertEqual(len(bundle["numeric_columns"]), 6)
            self.assertEqual(len(bundle["categorical_columns"]), 8)
            self.assertIn("encoder", bundle)
            self.assertIn("location_mapping", bundle)
            self.assertIn("coordinate_medians", bundle)

    def test_03_locality_intelligence_split_honesty(self):
        tr = json.loads((RES_DIR / "locality_intelligence_train_only.json").read_text(encoding="utf-8"))
        desc = json.loads((RES_DIR / "locality_intelligence_descriptive.json").read_text(encoding="utf-8"))
        self.assertEqual(tr["summary"]["scope"], "train_dev_only_no_test_leakage")
        self.assertEqual(desc["summary"]["scope"], "full_cleaned_descriptive_app_view")
        self.assertLess(tr["summary"]["total_records_analyzed"], desc["summary"]["total_records_analyzed"])

    def test_04_candidate_bundle_end_to_end_pipeline(self):
        candidate_bundle = joblib.load(MODEL_DIR / "lightgbm_tuned_bundle.joblib")
        orig_bundle = ae._BUNDLE
        try:
            ae._BUNDLE = candidate_bundle
            prop = {
                "city": "Bangalore",
                "location": "Whitefield",
                "area_sqft": 1350.0,
                "bedrooms": 3,
                "property_type": "Apartment",
                "furnishing": "Semi-Furnished",
                "Property_status": "Ready to move",
                "Property_building_status": "ACTIVE",
                "ready_to_move": "True",
                "rera_registered": "True",
            }
            pred = ae.predict_property_price(prop)
            self.assertGreater(pred["predicted_price"], 100000.0)
            self.assertIsNotNone(pred["locality_median_ppsqft"])
            self.assertIsNotNone(pred["city_median_ppsqft"])

            risk = ae.calculate_risk_score(prop, pred["predicted_price"])
            self.assertTrue(0.0 <= risk["risk_score"] <= 100.0)
            self.assertEqual(len(risk["factor_breakdown"]), 5)

            trend = ae.estimate_future_trends("Bangalore", "Whitefield", pred["predicted_price"])
            self.assertEqual(len(trend["projections"]), 3)

            dec = ae.evaluate_investment_decision(prop, pred["predicted_price"], risk)
            self.assertIn(dec["recommendation"], ["BUY", "HOLD", "AVOID"])
            self.assertIsNotNone(dec["valuation_gap_ratio"])

            cmp_res = ae.compare_properties([prop, {**prop, "city": "Mumbai", "location": "Andheri West"}])
            self.assertEqual(len(cmp_res), 2)

            pdf_bytes = generate_property_pdf_bytes(prop, pred, risk, trend, dec)
            self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        finally:
            ae._BUNDLE = orig_bundle

    def test_05_metrics_and_plots_exist(self):
        comp = pd.read_csv(RES_DIR / "model_comparison_phase3b.csv")
        self.assertEqual(len(comp), 4)
        for mname in ["MAE_Raw_INR", "Median_AE_Raw_INR", "RMSE_Raw_INR", "R2_Raw", "MAE_Clipped_INR"]:
            self.assertIn(mname, comp.columns)
            self.assertFalse(comp[mname].isna().any())
        plot_manifest = json.loads((RES_DIR / "plots" / "plots_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(len(plot_manifest["plots"]), 7)


if __name__ == "__main__":
    unittest.main(verbosity=2)
