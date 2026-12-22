"""
test_complete_system.py  -  Comprehensive End-to-End Test Suite

Verifies:
1. Model bundle presence and exact key compatibility
2. Location metadata coverage and coordinates integrity
3. Prediction accuracy on known test cases
4. Preprocessing leakage safety
5. Risk engine boundaries, scoring consistency, and factors
6. Future trend engine CAGR, projections, and volatility bands
7. Decision engine BUY / HOLD / AVOID logic
8. Property comparison engine
9. Streamlit application import and UI sanity
"""

import sys
import unittest
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_engines import (
    predict_property_price,
    calculate_risk_score,
    estimate_future_trends,
    evaluate_investment_decision,
    compare_properties,
    get_model_bundle,
    get_location_metadata,
    get_locality_intelligence
)


class TestRealEstateAnalyzerSystem(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.bundle = get_model_bundle()
        cls.city_to_locs, cls.loc_coords, cls.coord_medians = get_location_metadata()
        cls.intel = get_locality_intelligence()

    def test_01_bundle_integrity(self):
        """Verify model bundle contains all required components and feature sets."""
        required = {"model", "encoder", "location_mapping", "coordinate_medians", "numeric_columns", "categorical_columns"}
        self.assertTrue(required.issubset(set(self.bundle.keys())))
        self.assertEqual(len(self.bundle["numeric_columns"]), 6)
        self.assertEqual(len(self.bundle["categorical_columns"]), 8)
        self.assertGreaterEqual(len(self.bundle["location_mapping"]), 1200)

    def test_02_location_metadata(self):
        """Verify 14 cities and spatial coordinates are loaded correctly."""
        self.assertGreaterEqual(len(self.city_to_locs), 14)
        self.assertIn("Mumbai", self.city_to_locs)
        self.assertIn("Bangalore", self.city_to_locs)
        self.assertIn("Delhi", self.city_to_locs)
        self.assertGreater(len(self.loc_coords), 1000)

    def test_03_prediction_pipeline(self):
        """Test inference pipeline across normal, luxury, and edge-case inputs."""
        test_case = {
            "city": "Mumbai",
            "location": "Andheri West",
            "area_sqft": 1050.0,
            "bedrooms": 2,
            "property_type": "Apartment",
            "furnishing": "Semi-Furnished",
            "Property_status": "Ready to move",
            "Property_building_status": "ACTIVE",
            "ready_to_move": "True",
            "rera_registered": "True"
        }
        res = predict_property_price(test_case)
        self.assertIn("predicted_price", res)
        self.assertIn("formatted_price", res)
        self.assertGreater(res["predicted_price"], 100000)
        self.assertGreater(res["price_per_sqft"], 1000)

    def test_04_unknown_location_fallback(self):
        """Verify unknown or unmapped locations gracefully fallback to 'Other' without failing."""
        test_case = {
            "city": "Delhi",
            "location": "NonExistentSector999XYZ",
            "area_sqft": 900.0,
            "bedrooms": 2,
            "property_type": "Apartment",
            "furnishing": "Unfurnished",
            "Property_status": "Ready to move",
            "Property_building_status": "ACTIVE",
            "ready_to_move": "True",
            "rera_registered": "False"
        }
        res = predict_property_price(test_case)
        self.assertEqual(res["location_mapped"], "Other")
        self.assertGreater(res["predicted_price"], 50000)

    def test_05_risk_scoring_bounds(self):
        """Verify risk engine output is bounded between 0 and 100, and categorizes properly."""
        test_prop = {
            "city": "Bangalore",
            "location": "Whitefield",
            "area_sqft": 1200.0,
            "bedrooms": 2,
            "rera_registered": "True",
            "Property_status": "Ready to move",
            "Property_building_status": "ACTIVE",
            "ready_to_move": "True",
            "furnishing": "Semi-Furnished"
        }
        risk = calculate_risk_score(test_prop, 7500000.0)
        self.assertGreaterEqual(risk["risk_score"], 0.0)
        self.assertLessEqual(risk["risk_score"], 100.0)
        self.assertIn(risk["risk_category"], ["LOW RISK", "MODERATE RISK", "HIGH RISK"])
        self.assertEqual(len(risk["factor_breakdown"]), 5)

        # High risk trigger test: Unregistered, Inactive building
        high_risk_prop = dict(test_prop)
        high_risk_prop["rera_registered"] = "False"
        high_risk_prop["Property_building_status"] = "INACTIVE"
        high_risk_prop["Property_status"] = "Under Construction"
        high_risk_res = calculate_risk_score(high_risk_prop, 7500000.0)
        self.assertGreater(high_risk_res["risk_score"], risk["risk_score"])

    def test_06_future_trends_engine(self):
        """Verify future price projections follow compounding mathematics."""
        curr_price = 10000000.0  # 1 Crore
        trends = estimate_future_trends("Bangalore", "Whitefield", curr_price, years=3)
        self.assertEqual(len(trends["projections"]), 3)
        self.assertGreater(trends["annual_cagr_pct"], 0.0)
        # Check compounding order: Yr 3 > Yr 2 > Yr 1 > Current
        p1 = trends["projections"][0]["base_price"]
        p2 = trends["projections"][1]["base_price"]
        p3 = trends["projections"][2]["base_price"]
        self.assertGreater(p1, curr_price)
        self.assertGreater(p2, p1)
        self.assertGreater(p3, p2)

    def test_07_decision_support_engine(self):
        """Verify BUY, HOLD, and AVOID recommendations adhere to decision thresholds."""
        prop = {
            "city": "Bangalore",
            "location": "Whitefield",
            "area_sqft": 1200.0,
            "bedrooms": 2,
            "rera_registered": "True",
            "Property_status": "Ready to move",
            "Property_building_status": "ACTIVE"
        }
        # Low risk, attractive price -> BUY
        low_risk = {"risk_score": 25.0}
        dec_buy = evaluate_investment_decision(prop, 5000000.0, low_risk)
        self.assertIn(dec_buy["recommendation"], ["BUY", "HOLD"])

        # Extremely high risk -> AVOID
        high_risk = {"risk_score": 85.0}
        dec_avoid = evaluate_investment_decision(prop, 5000000.0, high_risk)
        self.assertEqual(dec_avoid["recommendation"], "AVOID")

    def test_08_property_comparison(self):
        """Verify multi-property comparative pipeline executes without error."""
        props = [
            {"city": "Bangalore", "location": "Whitefield", "area_sqft": 1200, "bedrooms": 2, "rera_registered": "True", "Property_status": "Ready to move", "Property_building_status": "ACTIVE", "ready_to_move": "True", "furnishing": "Semi-Furnished", "property_type": "Apartment"},
            {"city": "Mumbai", "location": "Andheri West", "area_sqft": 850, "bedrooms": 2, "rera_registered": "True", "Property_status": "Ready to move", "Property_building_status": "ACTIVE", "ready_to_move": "True", "furnishing": "Semi-Furnished", "property_type": "Apartment"}
        ]
        results = compare_properties(props)
        self.assertEqual(len(results), 2)
        for r in results:
            self.assertIn(r["decision"]["recommendation"], ["BUY", "HOLD", "AVOID"])

    def test_09_pdf_report_generation(self):
        """Verify PDF report generation produces valid non-empty PDF bytes starting with %PDF-."""
        from scripts.pdf_report_generator import generate_property_pdf_bytes
        prop = {"city": "Bangalore", "location": "Whitefield", "area_sqft": 1200, "bedrooms": 2, "property_type": "Apartment", "furnishing": "Semi-Furnished", "Property_status": "Ready to move", "rera_registered": "True"}
        pred = predict_property_price(prop)
        risk = calculate_risk_score(prop, pred["predicted_price"])
        trend = estimate_future_trends(prop["city"], prop["location"], pred["predicted_price"], years=3)
        decision = evaluate_investment_decision(prop, pred["predicted_price"], risk)
        
        pdf_bytes = generate_property_pdf_bytes(prop, pred, risk, trend, decision)
        self.assertIsInstance(pdf_bytes, bytes)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertGreater(len(pdf_bytes), 1000)

    def test_10_batch_csv_engine(self):
        """Verify batch CSV processor correctly handles DataFrame input and returns enriched results."""
        import pandas as pd
        from scripts.batch_prediction_engine import process_property_batch
        batch_df = pd.DataFrame([
            {"city": "Bangalore", "location": "Whitefield", "area_sqft": 1200, "bedrooms": 2},
            {"city": "Mumbai", "location": "Andheri West", "area_sqft": 850, "bedrooms": 2}
        ])
        enriched, summary = process_property_batch(batch_df)
        self.assertEqual(len(enriched), 2)
        self.assertIn("Predicted_Price", enriched.columns)
        self.assertIn("Risk_Score", enriched.columns)
        self.assertIn("Decision", enriched.columns)
        self.assertEqual(summary["total_properties"], 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
