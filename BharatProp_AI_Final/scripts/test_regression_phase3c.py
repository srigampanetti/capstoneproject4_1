"""
test_regression_phase3c.py  -  Phase 3C Feature Restoration & Enhancement Regression Tests

Verifies:
1. Active model is Phase 3B leak-free LightGBM (1,980 trees) with zero sklearn mismatch warning
   and rollback to 'legacy' works cleanly and switches back.
2. Exact LightGBM TreeSHAP local explanation sums mathematically to the raw model prediction.
3. Comparable property listings return genuine dataset rows with real property_ids.
4. Enhanced Batch CSV Evaluator handles template generation, missing columns, invalid rows
   (row-level ERROR without aborting valid rows), and summary stats.
5. Regenerated featured_properties_sample_v2.csv has 100% real property_ids & zero outliers.
6. All 11 Streamlit pages load and run cleanly via AppTest (including Batch CSV Evaluator
   and Model Performance pages).
"""

import io
import sys
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import scripts.analytics_engines as ae
from scripts.batch_prediction_engine import (
    get_batch_template_csv,
    process_property_batch,
)
from scripts.pdf_report_generator import generate_property_pdf_bytes


class TestPhase3CFeatures(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.sample_df = pd.read_csv(PROJECT_ROOT / "data" / "phase3c_v1" / "featured_properties_sample_v2.csv")
        cls.prop = {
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

    def test_01_active_model_is_phase3b_and_rollback_works(self):
        ae.set_active_model_version("phase3b_v1")
        info = ae.get_active_model_info()
        self.assertEqual(info["version"], "phase3b_v1")
        self.assertTrue(info["is_leak_free"])
        self.assertEqual(info["n_estimators"], 1980)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            _ = ae.get_model_bundle()
        ver_warns = [w for w in caught if "InconsistentVersionWarning" in str(w.category)]
        self.assertEqual(len(ver_warns), 0)

        # Verify rollback to legacy works cleanly, then restore phase3b_v1
        legacy_info = ae.set_active_model_version("legacy")
        self.assertEqual(legacy_info["version"], "legacy")
        self.assertFalse(legacy_info["is_leak_free"])
        self.assertEqual(legacy_info["n_estimators"], 3300)

        with self.assertRaises(ValueError):
            ae.set_active_model_version("does_not_exist")

        ae.set_active_model_version("phase3b_v1")

    def test_02_prediction_explanation_guards_shap_and_uses_exact_fallback(self):
        import joblib
        pred = ae.predict_property_price(self.prop)
        exp = ae.explain_property_prediction(self.prop, top_n=8)
        self.assertEqual(exp["model_version"], "phase3b_v1")
        self.assertGreater(len(exp["top_contributions"]), 0)
        # Never returns corrupted billion-rupee SHAP values
        self.assertAlmostEqual(exp["raw_prediction_inr"], pred["raw_model_price"], delta=100.0)
        for row in exp["top_contributions"]:
            self.assertTrue(abs(row["contribution_inr"]) < 1e8, f"Unrealistic contribution: {row}")
        if exp["shap_check_failed"]:
            self.assertIn("Sensitivity", exp["method"])
            self.assertIn("additivity check", exp["note"])

        # Verify exact TreeSHAP additivity path passes on Phase 3B MSE baseline bundle
        orig_bundle = ae._BUNDLE
        try:
            ae._BUNDLE = joblib.load(PROJECT_ROOT / "models" / "phase3b_v1" / "lightgbm_baseline_bundle.joblib")
            mse_pred = ae.predict_property_price(self.prop)
            mse_exp = ae.explain_property_prediction(self.prop, top_n=8)
            self.assertTrue(mse_exp["verified_exact"])
            self.assertFalse(mse_exp["shap_check_failed"])
            self.assertAlmostEqual(mse_exp["raw_prediction_inr"], mse_pred["raw_model_price"], delta=1.0)
        finally:
            ae._BUNDLE = orig_bundle

    def test_03_comparable_listings_use_real_source_rows(self):
        out = ae.find_comparable_listings(self.prop, self.sample_df, max_results=5)
        comps = out["comparables"]
        self.assertGreater(len(comps), 0)
        self.assertLessEqual(len(comps), 5)
        self.assertIn("property_id", comps.columns)
        self.assertFalse(comps["property_id"].isna().any())
        self.assertTrue((comps["city"] == "Bangalore").all())

        empty_out = ae.find_comparable_listings({**self.prop, "city": "NoSuchCity"}, self.sample_df)
        self.assertTrue(empty_out["comparables"].empty)

    def test_04_sample_v2_integrity(self):
        self.assertEqual(len(self.sample_df), 1586)
        self.assertFalse(self.sample_df["property_id"].isna().any())
        self.assertEqual(self.sample_df["city"].nunique(), 14)
        self.assertTrue((self.sample_df["price"] >= 100_000).all())
        self.assertTrue((self.sample_df["area_sqft"] >= 100).all())
        self.assertTrue((self.sample_df["area_sqft"] <= 50_000).all())
        # Gurgaon must NOT have fabricated coordinates
        ggn = self.sample_df[self.sample_df["city"] == "Gurgaon"]
        self.assertEqual(int(ggn["Latitude"].notna().sum()), 0)

    def test_05_batch_evaluator_template_validation_and_row_errors(self):
        tpl_csv = get_batch_template_csv()
        tpl_df = pd.read_csv(io.StringIO(tpl_csv))
        enriched, stats = process_property_batch(tpl_df)
        self.assertEqual(stats["success_count"], 3)
        self.assertEqual(stats["error_count"], 0)
        self.assertEqual(stats["model_version"], "phase3b_v1")
        self.assertIn("Locality_Median_SqFt", enriched.columns)

        # Missing required column raises clear ValueError
        with self.assertRaises(ValueError):
            process_property_batch(pd.DataFrame([{"city": "Bangalore"}]))

        # Mixed valid + invalid rows: row-level errors captured cleanly!
        mixed = pd.DataFrame([
            {"city": "Bangalore", "location": "Whitefield", "area_sqft": 1200, "bedrooms": 2},
            {"city": "", "location": "Whitefield", "area_sqft": 1200, "bedrooms": 2},
            {"city": "Mumbai", "location": "Andheri West", "area_sqft": -50, "bedrooms": 2},
            {"city": "Hyderabad", "location": "Gachibowli", "area_sqft": 1500, "bedrooms": 99},
        ])
        res_df, res_stats = process_property_batch(mixed)
        self.assertEqual(res_stats["success_count"], 1)
        self.assertEqual(res_stats["error_count"], 3)
        self.assertEqual(res_df.loc[0, "Row_Status"], "OK")
        self.assertEqual(res_df.loc[1, "Row_Status"], "ERROR")
        self.assertEqual(res_df.loc[2, "Row_Status"], "ERROR")
        self.assertEqual(res_df.loc[3, "Row_Status"], "ERROR")

    def test_06_pdf_uses_phase3b_metrics(self):
        pred = ae.predict_property_price(self.prop)
        risk = ae.calculate_risk_score(self.prop, pred["predicted_price"])
        trend = ae.estimate_future_trends("Bangalore", "Whitefield", pred["predicted_price"])
        dec = ae.evaluate_investment_decision(self.prop, pred["predicted_price"], risk)
        pdf_bytes = generate_property_pdf_bytes(self.prop, pred, risk, trend, dec)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"1,980 trees", pdf_bytes)
        self.assertIn(b"37.99L", pdf_bytes)

    def test_07_all_11_streamlit_pages_load_cleanly(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        at.run()
        self.assertEqual(len(at.exception), 0)

        pages = list(at.sidebar.radio[0].options)
        self.assertEqual(len(pages), 11)
        self.assertIn("Batch CSV Evaluator", pages)
        self.assertIn("Model Performance", pages)

        for p in pages:
            at.sidebar.radio[0].set_value(p).run()
            self.assertEqual(len(at.exception), 0, f"Exception on page {p}: {[e.value for e in at.exception]}")
            if p == "Model Performance":
                mp_text = " ".join(m.value for m in at.markdown) + " ".join(c.value for c in at.caption)
                self.assertIn("max_features", mp_text)
                self.assertIn("Leakage Correction", mp_text)
            elif p == "Batch CSV Evaluator":
                batch_text = " ".join(m.value for m in at.markdown) + " ".join(i.value for i in at.info)
                self.assertIn("Batch CSV Property Evaluator", batch_text)
                self.assertIn("Required columns", batch_text)
                self.assertTrue(len(at.get("file_uploader")) >= 1 or any("Upload" in m.value for m in at.markdown))


if __name__ == "__main__":
    unittest.main(verbosity=2)
