"""
Phase 3E QA Test Suite — Security, Edge-Case Reliability, Performance & Deployment Readiness.
"""

import re
import sys
import time
import unittest
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_engines import (
    calculate_risk_score,
    estimate_future_trends,
    evaluate_investment_decision,
    get_active_model_info,
    predict_property_price,
)
from scripts.batch_prediction_engine import (
    MAX_BATCH_ROWS,
    MAX_UPLOAD_BYTES,
    process_property_batch,
    sanitize_csv_cell,
    sanitize_csv_for_export,
)
from scripts.pdf_report_generator import generate_property_pdf_bytes
from scripts.ui_components import (
    ASSETS_DIR,
    get_hero_image_uri,
    get_property_image,
    render_kpi_card,
    render_section_header,
)


class TestPhase3ESecurityReliabilityDeployment(unittest.TestCase):
    def test_01_csv_formula_injection_sanitization(self):
        payloads = ["=1+1", "+cmd|' /C calc'!A0", "-2+3", "@SUM(A1:A2)", "\t=1+1", "\r=1+1"]
        for payload in payloads:
            safe = sanitize_csv_cell(payload)
            self.assertTrue(safe.startswith("'"), f"Payload not neutralized: {payload!r} -> {safe!r}")

        # Normal strings & numbers remain untouched
        self.assertEqual(sanitize_csv_cell("Whitefield"), "Whitefield")
        self.assertEqual(sanitize_csv_cell(1250000), 1250000)

        df = pd.DataFrame({
            "city": ["=HYPERLINK('http://evil')", "Bangalore"],
            "price": [1000000, 2000000],
        })
        sanitized = sanitize_csv_for_export(df)
        self.assertTrue(sanitized.loc[0, "city"].startswith("'="))
        self.assertEqual(sanitized.loc[1, "city"], "Bangalore")
        self.assertEqual(sanitized.loc[0, "price"], 1000000)

    def test_02_html_injection_escaped_in_components(self):
        sec = render_section_header("<script>alert(1)</script>", "<b>Title</b>", "<img src=x onerror=alert(1)>")
        self.assertNotIn("<script>", sec)
        self.assertNotIn("<img src=x", sec)
        self.assertIn("&lt;script&gt;", sec)

        kpi = render_kpi_card("<svg onload=1>", "₹1 Cr", "<iframe src=x>")
        self.assertNotIn("<svg", kpi)
        self.assertNotIn("<iframe", kpi)

    def test_03_no_secrets_or_dangerous_calls(self):
        patterns = [
            r"sk-[A-Za-z0-9]{10,}",
            r"password\s*=",
            r"\beval\(",
            r"\bexec\(",
            r"os\.system\(",
        ]
        runtime_files = [
            PROJECT_ROOT / "app.py",
            PROJECT_ROOT / "scripts" / "analytics_engines.py",
            PROJECT_ROOT / "scripts" / "batch_prediction_engine.py",
            PROJECT_ROOT / "scripts" / "pdf_report_generator.py",
            PROJECT_ROOT / "scripts" / "ui_components.py",
        ]
        for f in runtime_files:
            content = f.read_text(encoding="utf-8")
            for pat in patterns:
                self.assertIsNone(
                    re.search(pat, content),
                    f"Potential security issue matching {pat!r} in {f.name}",
                )

    def test_04_malformed_and_mixed_batch_csv(self):
        # Empty DF rejected
        with self.assertRaises(ValueError):
            process_property_batch(pd.DataFrame())

        # Missing required columns rejected
        with self.assertRaises(ValueError):
            process_property_batch(pd.DataFrame([{"city": "Bangalore"}]))

        # Mixed valid + invalid rows isolate errors without crashing batch
        mixed = pd.DataFrame([
            {"city": "Bangalore", "location": "Whitefield", "area_sqft": 1200, "bedrooms": 2},
            {"city": "Bangalore", "location": "Indiranagar", "area_sqft": -500, "bedrooms": 2},
            {"city": "", "location": "Unknown", "area_sqft": 1000, "bedrooms": 2},
            {"city": "Mumbai", "location": "Andheri West", "area_sqft": 900, "bedrooms": 99},
        ])
        out, summary = process_property_batch(mixed)
        self.assertEqual(summary["total_properties"], 4)
        self.assertEqual(summary["success_count"], 1)
        self.assertEqual(summary["error_count"], 3)
        self.assertEqual(out.loc[0, "Row_Status"], "OK")
        self.assertEqual(out.loc[1, "Row_Status"], "ERROR")
        self.assertEqual(MAX_BATCH_ROWS, 500)
        self.assertEqual(MAX_UPLOAD_BYTES, 5 * 1024 * 1024)

    def test_05_optimized_assets_and_warm_latency(self):
        total_asset_kb = sum(p.stat().st_size for p in ASSETS_DIR.glob("*.jpg")) / 1024
        self.assertLess(total_asset_kb, 600.0, f"Assets not optimized: {total_asset_kb:.1f} KB")

        payload_kb = (
            len(get_hero_image_uri())
            + len(get_property_image("Apartment", 1))
            + len(get_property_image("Villa", 1))
            + len(get_property_image("Independent House", 1))
        ) / 1024
        self.assertLess(payload_kb, 800.0, f"Base64 payload too heavy: {payload_kb:.1f} KB")

        prop = {
            "city": "Bangalore", "location": "Whitefield", "area_sqft": 1400.0,
            "bedrooms": 3, "property_type": "Apartment", "furnishing": "Semi-Furnished",
            "Property_status": "Ready to move", "Property_building_status": "ACTIVE",
            "ready_to_move": "True", "rera_registered": "True",
        }
        # Warm call
        predict_property_price(prop)
        t0 = time.perf_counter()
        pred = predict_property_price(prop)
        pred_ms = (time.perf_counter() - t0) * 1000
        self.assertLess(pred_ms, 500.0, f"Warm prediction too slow: {pred_ms:.1f} ms")

        risk = calculate_risk_score(prop, pred["predicted_price"])
        trend = estimate_future_trends("Bangalore", "Whitefield", pred["predicted_price"])
        dec = evaluate_investment_decision(prop, pred["predicted_price"], risk)

        t0 = time.perf_counter()
        pdf = generate_property_pdf_bytes(prop, pred, risk, trend, dec)
        pdf_ms = (time.perf_counter() - t0) * 1000
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertLess(pdf_ms, 200.0, f"PDF gen too slow: {pdf_ms:.1f} ms")

    def test_06_deployment_readiness_files(self):
        req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
        for pin in ("streamlit==1.50.0", "lightgbm==4.6.0", "scikit-learn==1.6.1", "plotly==7.1.0"):
            self.assertIn(pin, req_text)

        gi_text = (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
        for entry in ("venv/", "backup_before_redesign/", "checkpoints/", "models/rf_baseline_bundle.joblib"):
            self.assertIn(entry, gi_text)

        self.assertTrue((PROJECT_ROOT / "requirements_dev_backup.txt").exists())
        self.assertTrue((PROJECT_ROOT / "README.md").exists())
        self.assertTrue((PROJECT_ROOT / "models" / "phase3b_v1" / "lightgbm_tuned_bundle.joblib").exists())
        self.assertTrue((PROJECT_ROOT / "data" / "phase3c_v1" / "featured_properties_sample_v2.csv").exists())

        info = get_active_model_info()
        self.assertEqual(info["version"], "phase3b_v1")
        self.assertTrue(info["is_leak_free"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
