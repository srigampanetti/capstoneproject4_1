"""
test_regression_phase3a.py  -  Phase 3A Functional & Analytical Regression Tests

Verifies OUTPUT CORRECTNESS (not just lack of exceptions) for every bug fixed
in Phase 3A:
1. Actual city & locality benchmark propagation on prediction output
2. Exact valuation_gap_ratio, valuation_vs_locality_pct, rationale wording, & thresholds
3. NaN / None / string Boolean normalization (never treats NaN or 'False' as True)
4. Risk scoring treats Unknown/NaN RERA and completion truthfully
5. Honest coordinate fallback (city median, parent Kolkata median, never fake Gurgaon pin)
6. Invalid input & boundary validation
7. Illustrative scenario metadata & honest dispersion-band labeling
8. PDF generation with Unicode, parentheses, backslashes, long rationale, empty breakdowns
9. End-to-end Streamlit AppTest across all 9 pages including interactive flows
"""

import json
import math
import re
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_engines import (
    DECISION_THRESHOLDS,
    calculate_risk_score,
    compare_properties,
    estimate_future_trends,
    evaluate_investment_decision,
    format_completion_label,
    format_currency,
    format_rera_label,
    get_locality_intelligence,
    get_market_benchmarks,
    normalize_bool_status,
    predict_property_price,
    resolve_coordinates,
)
from scripts.pdf_report_generator import generate_property_pdf_bytes, sanitize_pdf_text


class TestPhase3ARegressions(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.intel = get_locality_intelligence()
        cls.base_prop = {
            "city": "Bangalore",
            "location": "Whitefield",
            "area_sqft": 1250.0,
            "bedrooms": 2,
            "property_type": "Apartment",
            "furnishing": "Semi-Furnished",
            "Property_status": "Ready to move",
            "Property_building_status": "ACTIVE",
            "ready_to_move": "True",
            "rera_registered": "True",
        }

    # --- 1. Normalization & NaN / String Boolean Safety ---
    def test_01_normalize_bool_status_all_cases(self):
        self.assertEqual(normalize_bool_status(True), "True")
        self.assertEqual(normalize_bool_status(np.bool_(True)), "True")
        self.assertEqual(normalize_bool_status("true"), "True")
        self.assertEqual(normalize_bool_status(" YES "), "True")
        self.assertEqual(normalize_bool_status(1), "True")
        self.assertEqual(normalize_bool_status("1"), "True")

        self.assertEqual(normalize_bool_status(False), "False")
        self.assertEqual(normalize_bool_status(np.bool_(False)), "False")
        self.assertEqual(normalize_bool_status("False"), "False")  # was truthy!
        self.assertEqual(normalize_bool_status("false"), "False")
        self.assertEqual(normalize_bool_status("no"), "False")
        self.assertEqual(normalize_bool_status(0), "False")
        self.assertEqual(normalize_bool_status("0"), "False")

        self.assertEqual(normalize_bool_status(None), "Unknown")
        self.assertEqual(normalize_bool_status(float("nan")), "Unknown")  # was truthy!
        self.assertEqual(normalize_bool_status(np.nan), "Unknown")
        self.assertEqual(normalize_bool_status(pd.NA), "Unknown")
        self.assertEqual(normalize_bool_status(""), "Unknown")
        self.assertEqual(normalize_bool_status("nan"), "Unknown")
        self.assertEqual(normalize_bool_status("Unknown"), "Unknown")

        self.assertEqual(format_rera_label(float("nan")), "RERA Unknown")
        self.assertEqual(format_rera_label("False"), "Not RERA Registered")
        self.assertEqual(format_rera_label(True), "RERA Listed")
        self.assertEqual(format_completion_label(float("nan")), "Status Unknown")
        self.assertEqual(format_completion_label("False"), "Under Construction")
        self.assertEqual(format_completion_label("True"), "Ready to Move")

    # --- 2. Real Benchmarks Returned (Not Duplicated Predicted Rate) ---
    def test_02_prediction_returns_real_benchmarks(self):
        pred = predict_property_price(self.base_prop)
        expected_loc = self.intel["locality_stats"]["Bangalore::Whitefield"]["median_price_per_sqft"]
        expected_city = self.intel["city_stats"]["Bangalore"]["median_price_per_sqft"]

        self.assertIsNotNone(pred["locality_median_ppsqft"])
        self.assertIsNotNone(pred["city_median_ppsqft"])
        self.assertAlmostEqual(pred["locality_median_ppsqft"], expected_loc, places=2)
        self.assertAlmostEqual(pred["city_median_ppsqft"], expected_city, places=2)
        self.assertGreater(pred["locality_sample_count"], 0)
        self.assertGreater(pred["city_sample_count"], 0)
        self.assertEqual(pred["benchmark_source"], "locality")
        # Ensure benchmark is genuinely distinct from predicted rate (not echoed back)
        self.assertNotAlmostEqual(pred["price_per_sqft"], pred["locality_median_ppsqft"], places=1)

        missing = get_market_benchmarks("NoSuchCity", "NoSuchLoc")
        self.assertIsNone(missing["locality_median_ppsqft"])
        self.assertIsNone(missing["city_median_ppsqft"])
        self.assertEqual(missing["benchmark_source"], "unavailable")

    # --- 3. Valuation Ratio, Rationale Wording & Thresholds ---
    def test_03_decision_ratio_rationale_and_thresholds(self):
        bench = self.intel["locality_stats"]["Bangalore::Whitefield"]["median_price_per_sqft"]
        # Below benchmark -> BUY with "% below"
        dec_below = evaluate_investment_decision(self.base_prop, bench * 1250.0 * 0.90, {"risk_score": 25.0})
        self.assertEqual(dec_below["recommendation"], "BUY")
        self.assertAlmostEqual(dec_below["valuation_gap_ratio"], 0.90, places=2)
        self.assertAlmostEqual(dec_below["valuation_vs_locality_pct"], -10.0, places=1)
        self.assertIn("% below", dec_below["rationale"])

        # Slightly above benchmark (1.03x) -> BUY with "% above", NOT hardcoded "within 8%"
        dec_slight = evaluate_investment_decision(self.base_prop, bench * 1250.0 * 1.03, {"risk_score": 25.0})
        self.assertEqual(dec_slight["recommendation"], "BUY")
        self.assertAlmostEqual(dec_slight["valuation_gap_ratio"], 1.03, places=2)
        self.assertIn("3.0% above", dec_slight["rationale"])
        self.assertNotIn("within 8%", dec_slight["rationale"])

        # High premium + moderate risk -> AVOID
        dec_avoid = evaluate_investment_decision(self.base_prop, bench * 1250.0 * 1.50, {"risk_score": 55.0})
        self.assertEqual(dec_avoid["recommendation"], "AVOID")
        self.assertAlmostEqual(dec_avoid["valuation_gap_ratio"], 1.50, places=2)

        # Missing benchmark -> HOLD, ratio None (not fake 8000/sqft)
        dec_nobench = evaluate_investment_decision(
            {**self.base_prop, "city": "GhostCity", "location": "GhostLoc"},
            5000000.0,
            {"risk_score": 30.0},
        )
        self.assertEqual(dec_nobench["recommendation"], "HOLD")
        self.assertFalse(dec_nobench["has_benchmark"])
        self.assertIsNone(dec_nobench["valuation_gap_ratio"])

        # Thresholds match module single source of truth
        self.assertEqual(dec_below["decision_thresholds"], DECISION_THRESHOLDS)

    # --- 4. Risk Scoring with NaN / Unknown RERA & Completion ---
    def test_04_risk_scoring_nan_rera_and_completion(self):
        prop_true = dict(self.base_prop, rera_registered=True, ready_to_move=True, Property_status="Ready to move")
        prop_nan = dict(self.base_prop, rera_registered=float("nan"), ready_to_move=float("nan"), Property_status="Unknown")
        prop_false = dict(self.base_prop, rera_registered="False", ready_to_move="False", Property_status="Under Construction")

        r_true = calculate_risk_score(prop_true, 7500000.0)
        r_nan = calculate_risk_score(prop_nan, 7500000.0)
        r_false = calculate_risk_score(prop_false, 7500000.0)

        self.assertEqual(r_nan["rera_status_normalized"], "Unknown")
        self.assertEqual(r_nan["ready_to_move_normalized"], "Unknown")
        # RERA penalty ordering: True (4.0) < Unknown/NaN (12.0) < False (20.0)
        rera_scores = {
            k: next(f["score"] for f in r["factor_breakdown"] if "RERA" in f["factor"])
            for k, r in [("true", r_true), ("nan", r_nan), ("false", r_false)]
        }
        self.assertEqual(rera_scores["true"], 4.0)
        self.assertEqual(rera_scores["nan"], 12.0)
        self.assertEqual(rera_scores["false"], 20.0)
        self.assertIn("Heuristic", r_true["methodology_note"])

    # --- 5. Honest Coordinate Resolution (No Cross-City Fabrication) ---
    def test_05_coordinate_fallback_honesty(self):
        # Lucknow 'Other' must land near Lucknow (~26.8N, 80.9E), NOT Bangalore or Maharashtra!
        lko = resolve_coordinates("Lucknow", "Other")
        self.assertEqual(lko["coordinate_source"], "city_median")
        self.assertTrue(lko["imputed"])
        self.assertTrue(lko["location_available"])
        self.assertTrue(26.0 < lko["display_lat"] < 27.5)
        self.assertTrue(80.0 < lko["display_lon"] < 82.0)

        # Kolkata sub-zone 'Other' must land near Kolkata (~22.5N, 88.4E), NOT Bangalore (13.06, 77.63)!
        kol_s = resolve_coordinates("Kolkata South", "Other")
        self.assertEqual(kol_s["coordinate_source"], "parent_city_median")
        self.assertTrue(22.0 < kol_s["display_lat"] < 23.0)
        self.assertTrue(87.8 < kol_s["display_lon"] < 89.0)

        # Gurgaon has 0 coords in dataset -> MUST flag location_available=False and display_lat=None
        ggn = resolve_coordinates("Gurgaon", "DLF Phase 1")
        self.assertEqual(ggn["coordinate_source"], "global_median_model_only")
        self.assertFalse(ggn["location_available"])
        self.assertIsNone(ggn["display_lat"])
        self.assertIsNone(ggn["display_lon"])

        # Exact locality uses locality_median
        wfd = resolve_coordinates("Bangalore", "Whitefield")
        self.assertEqual(wfd["coordinate_source"], "locality_median")
        self.assertFalse(wfd["imputed"])
        self.assertTrue(wfd["location_available"])

    # --- 6. Invalid Input & Boundary Validation ---
    def test_06_invalid_inputs_rejected(self):
        with self.assertRaises(ValueError):
            predict_property_price({**self.base_prop, "area_sqft": 0})
        with self.assertRaises(ValueError):
            predict_property_price({**self.base_prop, "area_sqft": -500})
        with self.assertRaises(ValueError):
            predict_property_price({**self.base_prop, "bedrooms": -1})
        with self.assertRaises(ValueError):
            predict_property_price({**self.base_prop, "city": ""})
        with self.assertRaises(ValueError):
            calculate_risk_score(self.base_prop, 0)
        with self.assertRaises(ValueError):
            estimate_future_trends("Bangalore", "Whitefield", -100)
        self.assertEqual(format_currency(float("nan")), "N/A")

    # --- 7. Illustrative Scenario Metadata ---
    def test_07_future_scenario_labels(self):
        tr = estimate_future_trends("Bangalore", "Whitefield", 8000000.0, years=3)
        self.assertIn("Illustrative", tr["scenario_label"])
        self.assertIn("CV", tr["band_label"])
        self.assertNotIn("20% Demand", tr["band_label"])
        self.assertEqual(tr["cagr_source"], "rule_based_tier")

        tr_def = estimate_future_trends("UnknownCity", "UnknownLoc", 8000000.0, years=3)
        self.assertEqual(tr_def["cagr_source"], "default_assumption")
        self.assertEqual(tr_def["sample_size"], 0)

    # --- 8. PDF Generation: Unicode, Escaping, Wrapping, Empty Inputs ---
    def test_08_pdf_unicode_escaping_and_empty_sections(self):
        sanitized = sanitize_pdf_text("Dombivli (West) – Phase 2 \\ ₹1.20 Cr “Prime”")
        self.assertIn("\\(West\\)", sanitized)
        self.assertIn("\\\\", sanitized)
        self.assertIn("Rs. ", sanitized)
        sanitized.encode("latin-1")  # must not raise

        weird_prop = {
            **self.base_prop,
            "location": "Dombivli (West) – Sector A\\B “Tower”",
            "rera_registered": "Unknown",
        }
        pred = predict_property_price({**self.base_prop, "location": "Dombivli (West)", "city": "Mumbai"})
        risk = calculate_risk_score(weird_prop, pred["predicted_price"])
        trend = estimate_future_trends("Mumbai", "Dombivli (West)", pred["predicted_price"])
        dec = {
            **evaluate_investment_decision(weird_prop, pred["predicted_price"], risk),
            "rationale": (
                "Very long rationale (with parens & en-dash – and Rs. ₹1.20 Cr) "
                "testing automatic multi-line wrapping without truncation or overlap "
                "across the summary box inside the generated PDF document."
            ),
        }

        pdf_bytes = generate_property_pdf_bytes(weird_prop, pred, risk, trend, dec)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-1.4"))
        self.assertIn(b"BharatProp AI", pdf_bytes)
        self.assertIn(b"LIMITATIONS", pdf_bytes)
        self.assertIn(b"\\(West\\)", pdf_bytes)
        self.assertIn(b"1,980 trees", pdf_bytes)
        self.assertNotIn(b"Autonomous AI Decision Support", pdf_bytes)

        # Also handle empty breakdown & empty projections cleanly
        empty_pdf = generate_property_pdf_bytes(
            weird_prop,
            {"formatted_price": "N/A", "price_per_sqft": None},
            {"risk_score": 50, "risk_category": "MODERATE RISK", "factor_breakdown": []},
            {"annual_cagr_pct": 7.2, "projections": []},
            {"recommendation": "HOLD", "rationale": ""},
        )
        self.assertTrue(empty_pdf.startswith(b"%PDF-1.4"))
        self.assertIn(b"breakdown unavailable", empty_pdf)

    # --- 9. compare_properties() with 3 Properties ---
    def test_09_compare_three_properties(self):
        props = [
            dict(self.base_prop, city="Bangalore", location="Whitefield", property_type="Apartment"),
            dict(self.base_prop, city="Mumbai", location="Andheri West", property_type="Apartment", area_sqft=950.0),
            dict(self.base_prop, city="Hyderabad", location="Gachibowli", property_type="Villa", area_sqft=2400.0, bedrooms=4),
        ]
        res = compare_properties(props)
        self.assertEqual(len(res), 3)
        for item in res:
            self.assertIsNotNone(item["decision"]["valuation_gap_ratio"])

    # --- 10. End-to-End Streamlit AppTest Verification Across All 9 Pages ---
    def test_10_streamlit_apptest_all_pages_and_flows(self):
        from streamlit.testing.v1 import AppTest

        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Home exceptions: {[e.value for e in at.exception]}")

        # Home page must NOT advertise Pune, ISO/IEC, or Real-time claims
        home_html = " ".join(m.value for m in at.markdown)
        self.assertNotIn("Pune", home_html)
        self.assertNotIn("ISO/IEC", home_html)
        self.assertNotIn("Real-time listing", home_html)
        self.assertIn("1,980", home_html)
        self.assertIn("9 Metros", home_html)

        # Quick Search handoff: click "Explore Market →" for Bangalore
        explore_btn = next(b for b in at.button if "Explore Market" in b.label)
        explore_btn.click().run()
        self.assertEqual(len(at.exception), 0)
        self.assertEqual(at.session_state["nav_page"], "Property Explorer")
        self.assertEqual(at.selectbox[0].value, "Bangalore")

        # Note: Streamlit 1.50 AppTest keeps an unmounted widget key ('home_bhk') in its
        # internal tree after st.rerun() inside a button click. Continue page-by-page
        # verification with a clean AppTest instance driven via sidebar radio.
        at2 = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=90)
        at2.run()
        self.assertEqual(len(at2.exception), 0)

        # Filter Property Explorer to Gurgaon -> must show RERA Unknown / Status Unknown (never RERA Approved!)
        at2.sidebar.radio[0].set_value("Property Explorer").run()
        self.assertEqual(len(at2.exception), 0)
        at2.selectbox[0].set_value("Gurgaon").run()
        self.assertEqual(len(at2.exception), 0)
        exp_html = " ".join(m.value for m in at2.markdown)
        self.assertIn("RERA Unknown", exp_html)
        self.assertIn("Status Unknown", exp_html)
        self.assertNotIn("RERA Approved", exp_html)

        # AI Price Prediction: test dynamic City -> Locality refresh
        at2.sidebar.radio[0].set_value("AI Price Prediction").run()
        self.assertEqual(len(at2.exception), 0)
        at2.selectbox[0].set_value("Mumbai").run()
        mumbai_locs = at2.selectbox[1].options
        self.assertIn("Andheri West", mumbai_locs)
        at2.selectbox[1].set_value("Andheri West").run()
        submit_btn = next(b for b in at2.button if "Run LightGBM Valuation" in b.label)
        submit_btn.click().run()
        self.assertEqual(len(at2.exception), 0)
        pred_state = at2.session_state["last_pred"]
        self.assertIsNotNone(pred_state["locality_median_ppsqft"])
        self.assertIsNotNone(pred_state["city_median_ppsqft"])
        self.assertNotAlmostEqual(pred_state["price_per_sqft"], pred_state["locality_median_ppsqft"], places=1)

        # Investment Risk page
        at2.sidebar.radio[0].set_value("Investment Risk").run()
        self.assertEqual(len(at2.exception), 0)
        risk_html = " ".join(m.value for m in at2.markdown)
        self.assertIn("Heuristic", risk_html)

        # Market Insights page
        at2.sidebar.radio[0].set_value("Market Insights").run()
        self.assertEqual(len(at2.exception), 0)
        mi_text = " ".join(m.value for m in at2.markdown) + " ".join(i.value for i in at2.info)
        self.assertIn("Assumption-Based", mi_text)
        self.assertNotIn("+20% Demand", mi_text)

        # Property Comparison page (switch to 3 properties and run!)
        at2.sidebar.radio[0].set_value("Property Comparison").run()
        self.assertEqual(len(at2.exception), 0)
        cmp_count_radio = next(r for r in at2.radio if r.key == "cmp_count")
        cmp_count_radio.set_value(3).run()
        cmp_btn = next(b for b in at2.button if "Comparative Valuation Scorecard" in b.label)
        cmp_btn.click().run()
        self.assertEqual(len(at2.exception), 0)
        self.assertEqual(len(at2.session_state["last_comparison"]), 3)

        # Investment Decision page must display real ratio (not hardcoded 1.00x unless truly 1.00x)
        at2.sidebar.radio[0].set_value("Investment Decision").run()
        self.assertEqual(len(at2.exception), 0)
        dec_state = at2.session_state["last_decision"]
        dec_html = " ".join(m.value for m in at2.markdown)
        expected_ratio_str = f"{dec_state['valuation_gap_ratio']:.2f}x"
        self.assertIn(expected_ratio_str, dec_html)

        # Location Explorer page: Bangalore map + Gurgaon honest warning
        at2.sidebar.radio[0].set_value("Location Explorer").run()
        self.assertEqual(len(at2.exception), 0)
        at2.selectbox[0].set_value("Gurgaon").run()
        self.assertEqual(len(at2.exception), 0)
        self.assertTrue(any("No valid latitude/longitude" in w.value for w in at2.warning))

        # Reports page: verify PDF download widget present and no exceptions
        at2.sidebar.radio[0].set_value("Reports").run()
        self.assertEqual(len(at2.exception), 0)
        self.assertTrue(any("PDF" in m.value for m in at2.markdown))


if __name__ == "__main__":
    unittest.main(verbosity=2)
