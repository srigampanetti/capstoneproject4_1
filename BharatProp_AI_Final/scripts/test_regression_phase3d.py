"""
Phase 3D UI & Design System Regression Tests — BharatProp AI.

Verifies:
1. Design tokens & local architectural image assets load as valid base64 URIs
   (with graceful offline SVG fallback when an asset does not exist).
2. Unified Plotly theme helper applies consistent editorial styling.
3. Functional top navigation bar routes cleanly to all 11 pages.
4. Functional footer quick-jump links navigate cleanly.
5. No forbidden fabricated claims on Home page.
6. Honest disclosures appear across key analytical pages.
"""

import sys
import unittest
from pathlib import Path

import plotly.graph_objects as go
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.ui_components import (
    ASSETS_DIR,
    PLOTLY_COLORS,
    TOKENS,
    apply_plotly_theme,
    get_hero_image_uri,
    get_local_image_uri,
    get_property_image,
    render_kpi_card,
    render_section_header,
)

ALL_PAGES = [
    "Home",
    "Property Explorer",
    "AI Price Prediction",
    "Investment Risk",
    "Market Insights",
    "Property Comparison",
    "Investment Decision",
    "Location Explorer",
    "Batch CSV Evaluator",
    "Model Performance",
    "Reports",
]


class TestPhase3DDesignAndUI(unittest.TestCase):
    def test_01_local_assets_and_fallback(self):
        for fname in (
            "hero_architecture.jpg",
            "card_apartment.jpg",
            "card_villa.jpg",
            "card_house.jpg",
        ):
            path = ASSETS_DIR / fname
            self.assertTrue(path.exists(), f"Missing local asset: {path}")
            self.assertGreater(path.stat().st_size, 10_000, f"Asset too small: {path}")

        hero_uri = get_hero_image_uri()
        self.assertTrue(hero_uri.startswith("data:image/jpeg;base64,"))

        for ptype in ("Apartment", "Villa", "Independent House", "Residential Plot"):
            uri = get_property_image(ptype, seed=1)
            self.assertTrue(uri.startswith("data:image/jpeg;base64,"), f"Bad URI for {ptype}")

        # Missing file gracefully returns inline SVG placeholder
        fallback_uri = get_local_image_uri("nonexistent_asset_xyz.jpg", "Fallback Test")
        self.assertTrue(fallback_uri.startswith("data:image/svg+xml;base64,"))

    def test_02_design_tokens_and_components(self):
        for key in ("navy", "slate", "ivory", "surface", "emerald", "gold", "border"):
            self.assertIn(key, TOKENS)
            self.assertTrue(TOKENS[key].startswith("#"))
        self.assertGreaterEqual(len(PLOTLY_COLORS), 4)

        sec_html = render_section_header("Eyebrow", "Section <Title>", "Desc")
        self.assertIn("bp-section-header", sec_html)
        self.assertIn("Section &lt;Title&gt;", sec_html)

        kpi_html = render_kpi_card("Label", "₹1.25 Cr", "Subtitle", accent=True)
        self.assertIn("bp-kpi-accent", kpi_html)
        self.assertIn("₹1.25 Cr", kpi_html)

        fig = go.Figure(data=[go.Bar(x=["A", "B"], y=[1, 2])])
        apply_plotly_theme(fig, height=320, title="Editorial Test Chart")
        self.assertEqual(fig.layout.height, 320)
        self.assertEqual(fig.layout.paper_bgcolor, TOKENS["surface"])
        self.assertEqual(fig.layout.title.text, "Editorial Test Chart")

    def test_03_home_no_forbidden_claims(self):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
        at.run()
        self.assertEqual(len(at.exception), 0, f"Home exceptions: {at.exception}")

        rendered = " ".join(
            [m.value for m in at.markdown] + [c.value for c in at.caption]
        )
        for forbidden in ("Pune", "ISO/IEC", "Real-time", "+20% Demand"):
            self.assertNotIn(forbidden, rendered, f"Forbidden claim found on Home: {forbidden}")
        self.assertIn("BharatProp", rendered)
        self.assertIn("Illustrative", rendered)

    def test_04_topnav_routes_all_11_pages(self):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
        at.run()
        self.assertEqual(len(at.exception), 0)

        for page_name in ALL_PAGES:
            btn = at.button(key=f"topnav_{page_name}")
            self.assertIsNotNone(btn, f"Missing topnav button for {page_name}")
            btn.click()
            at.run()
            self.assertEqual(
                len(at.exception), 0,
                f"Exception on page '{page_name}': {[e.value for e in at.exception]}",
            )
            self.assertEqual(at.session_state["nav_page"], page_name)

    def test_05_footer_navigation_links(self):
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
        at.run()
        for target in ("Property Explorer", "AI Price Prediction", "Model Performance", "Reports", "Home"):
            fbtn = at.button(key=f"footer_nav_{target}")
            self.assertIsNotNone(fbtn, f"Missing footer link for {target}")
            fbtn.click()
            at.run()
            self.assertEqual(len(at.exception), 0, f"Footer nav exception for {target}")
            self.assertEqual(at.session_state["nav_page"], target)

    def test_06_honest_disclosures_on_key_pages(self):
        checks = {
            "Investment Risk": "heuristic",
            "Market Insights": "assumption",
            "Model Performance": "max_features",
        }
        for page_name, expected_token in checks.items():
            at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60)
            at.run()
            at.button(key=f"topnav_{page_name}").click()
            at.run()
            self.assertEqual(len(at.exception), 0, f"Exception on {page_name}")
            text_blob = " ".join(
                [m.value for m in at.markdown]
                + [c.value for c in at.caption]
                + [i.value for i in at.info]
                + [w.value for w in at.warning]
            ).lower()
            self.assertIn(
                expected_token.lower(),
                text_blob,
                f"Missing disclosure '{expected_token}' on {page_name}",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
