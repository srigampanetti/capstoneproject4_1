"""
BharatProp AI — Indian Residential Valuation & Decision-Support Platform
Phase 3D: Premium Editorial Website Transformation

Visual identity: Midnight Navy (#0D1B2A), Warm Ivory (#F9F8F4), Crisp Alabaster (#FFFFFF),
Muted Emerald (#0E6B5E), Champagne Gold (#9A7B45). Editorial serif headings paired with
modern sans-serif typography, locally stored illustrative architectural imagery,
functional website-style top navigation bar, and unified Plotly chart theming.

Preserves 100% of Phase 3A/3B/3C functionality, active Phase 3B LightGBM model (1,980 trees,
leak-free group split, zero sklearn version mismatch), rollback mechanism, all 11 pages,
comparables, local explanations, Batch CSV Evaluator, Model Performance, and PDF export.
"""

import html
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_engines import (
    DECISION_THRESHOLDS,
    calculate_risk_score,
    compare_properties,
    estimate_future_trends,
    evaluate_investment_decision,
    explain_property_prediction,
    find_comparable_listings,
    format_completion_label,
    format_currency,
    format_rera_label,
    get_active_model_info,
    get_locality_intelligence,
    get_location_metadata,
    get_model_bundle,
    normalize_bool_status,
    predict_property_price,
)
from scripts.batch_prediction_engine import (
    MAX_BATCH_ROWS,
    MAX_UPLOAD_BYTES,
    get_batch_template_csv,
    process_property_batch,
    sanitize_csv_for_export,
)
from scripts.pdf_report_generator import generate_property_pdf_bytes
from scripts.ui_components import (
    CUSTOM_CSS,
    PLOTLY_COLORS,
    TOKENS,
    apply_plotly_theme,
    get_hero_image_uri,
    get_property_image,
    render_kpi_card,
    render_section_header,
)

# ============================================================================
# 1. PAGE SETUP & DESIGN INJECTION
# ============================================================================
st.set_page_config(
    page_title="BharatProp AI | Indian Real Estate Valuation & Decision Intelligence",
    page_icon="B",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

PAGES = [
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

NAV_SHORT_LABELS = {
    "Home": "Home",
    "Property Explorer": "Explorer",
    "AI Price Prediction": "Predict",
    "Investment Risk": "Risk",
    "Market Insights": "Insights",
    "Property Comparison": "Compare",
    "Investment Decision": "Decision",
    "Location Explorer": "Map",
    "Batch CSV Evaluator": "Batch",
    "Model Performance": "Models",
    "Reports": "Reports",
}

PROPERTY_TYPES = [
    "Apartment", "Independent Floor", "Independent House",
    "Independent House/Villa", "Independent/Builder Floor",
    "Villa", "Apartment Land", "Residential Plot",
]
FURNISHING_OPTS = ["Semi-Furnished", "Unfurnished", "Furnished", "Unknown"]
PROP_STATUS_OPTS = ["Ready to move", "Under Construction", "Unknown"]
BUILDING_STATUS_OPTS = ["ACTIVE", "INACTIVE", "UNVERIFIED", "Unknown"]
TRI_BOOL_OPTS = ["True", "False", "Unknown"]

DEFAULT_SAMPLE_PROP = {
    "city": "Bangalore",
    "location": "Whitefield",
    "area_sqft": 1400.0,
    "bedrooms": 3,
    "property_type": "Apartment",
    "furnishing": "Semi-Furnished",
    "Property_status": "Ready to move",
    "Property_building_status": "ACTIVE",
    "ready_to_move": "True",
    "rera_registered": "True",
}


# ============================================================================
# 2. SAFE HELPERS
# ============================================================================
def esc(value: Any) -> str:
    return html.escape(str(value) if value is not None else "N/A")


def safe_filename_part(value: Any) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", str(value or "India")).strip("_")
    return cleaned or "India"


def count_distinct_metros(city_names: List[str]) -> int:
    metros = set()
    for name in city_names:
        metros.add("Kolkata" if str(name).startswith("Kolkata ") else str(name))
    return len(metros)


def format_property_id(raw_id: Any, fallback_idx: int) -> tuple:
    """Safely format numeric and alphanumeric property IDs without int() crashes."""
    if raw_id is not None and pd.notna(raw_id) and str(raw_id).strip() != "":
        pid = str(raw_id).strip()
        if pid.endswith(".0") and pid[:-2].isdigit():
            pid = pid[:-2]
        return f"ID #{pid}", sum(ord(ch) for ch in pid), True
    return f"Sample Row #{int(fallback_idx) + 1}", int(fallback_idx), False


def format_opt_currency(value: Any, suffix: str = "") -> str:
    if value is None:
        return "N/A"
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return "N/A"
    if not math.isfinite(fval):
        return "N/A"
    return f"₹{fval:,.0f}{suffix}"


def run_full_analysis(prop_data: Dict[str, Any]) -> Dict[str, Any]:
    pred = predict_property_price(prop_data)
    risk = calculate_risk_score(prop_data, pred["predicted_price"])
    trend = estimate_future_trends(prop_data["city"], prop_data["location"], pred["predicted_price"])
    decision = evaluate_investment_decision(prop_data, pred["predicted_price"], risk)
    return {
        "prop": prop_data,
        "pred": pred,
        "risk": risk,
        "trend": trend,
        "decision": decision,
        "is_demo_sample": False,
    }


def cache_analysis(result: Dict[str, Any], is_demo_sample: bool = False) -> None:
    st.session_state.last_prop = result["prop"]
    st.session_state.last_pred = result["pred"]
    st.session_state.last_risk = result["risk"]
    st.session_state.last_trend = result["trend"]
    st.session_state.last_decision = result["decision"]
    st.session_state.last_is_demo_sample = is_demo_sample


def ensure_sample_analysis_loaded() -> bool:
    if all(k in st.session_state for k in ("last_prop", "last_pred", "last_risk", "last_trend", "last_decision")):
        return True
    try:
        res = run_full_analysis(dict(DEFAULT_SAMPLE_PROP))
        cache_analysis(res, is_demo_sample=True)
        return True
    except Exception as exc:
        st.error(f"Could not compute demo analysis: {exc}")
        return False


def render_property_card_html(row: pd.Series, row_idx: int) -> tuple:
    """Render an editorial property listing card with honest labels and local illustrative photo."""
    id_label, img_seed, _ = format_property_id(row.get("property_id"), row_idx)
    rera_norm = row.get("rera_registered_norm", normalize_bool_status(row.get("rera_registered")))
    rtm_norm = row.get("ready_to_move_norm", normalize_bool_status(row.get("ready_to_move")))
    rera_label = format_rera_label(rera_norm)
    rtm_label = format_completion_label(rtm_norm)
    img_url = get_property_image(str(row.get("property_type", "Apartment")), seed=img_seed)

    bhk_val = int(row["bedrooms"]) if pd.notna(row.get("bedrooms")) else 0
    bhk_title = f"{bhk_val} BHK" if bhk_val > 0 else "Plot / 0 BHK"
    area_str = f"{int(row['area_sqft']):,} sq.ft" if pd.notna(row.get("area_sqft")) else "N/A"
    rate_str = f"₹{int(row['price_per_sqft']):,}/sq.ft" if pd.notna(row.get("price_per_sqft")) else "N/A"
    price_str = format_currency(row["price"]) if pd.notna(row.get("price")) else "N/A"
    rtm_color = TOKENS["emerald"] if rtm_norm == "True" else (TOKENS["amber"] if rtm_norm == "False" else TOKENS["muted"])

    card_html = f"""
    <div class="bp-prop-card" style="margin-bottom: 0.65rem;">
        <div class="bp-prop-img-wrap">
            <img src="{img_url}" class="bp-prop-img" alt="Illustrative architectural image for {esc(row.get('property_type', 'property'))}">
            <span class="bp-prop-tag">{esc(rera_label)}</span>
            <span class="bp-prop-illus">Illustrative Photo</span>
            <span class="bp-prop-price">{esc(price_str)}</span>
        </div>
        <div class="bp-prop-body">
            <div class="bp-prop-loc">{esc(row.get('location', 'Unknown'))}, {esc(row.get('city', 'Unknown'))}</div>
            <div class="bp-prop-title">{esc(bhk_title)} {esc(row.get('property_type', 'Property'))}</div>
            <div class="bp-prop-meta">
                <span>{esc(area_str)}</span>
                <span>•</span>
                <span>{bhk_val} Beds</span>
                <span>•</span>
                <span>{esc(row.get('furnishing', 'Unknown'))}</span>
            </div>
            <div class="bp-prop-footer">
                <span style="font-weight: 600;">{esc(rate_str)}</span>
                <span style="font-size: 0.74rem; font-weight: 600; color: {rtm_color};">{esc(rtm_label)}</span>
            </div>
        </div>
    </div>
    """
    return card_html, id_label, rera_norm, rtm_norm, bhk_val


# ============================================================================
# 3. CACHED RESOURCE & DATA LOADERS
# ============================================================================
@st.cache_resource
def warm_model_bundle():
    return get_model_bundle()


@st.cache_data
def load_app_resources():
    errors: List[str] = []
    city_to_locs: Dict[str, List[str]] = {}
    loc_coords: Dict[str, Any] = {}
    coord_medians: Dict[str, float] = {}
    intel: Dict[str, Any] = {"summary": {}, "city_stats": {}, "city_model_errors": {}, "locality_stats": {}}
    sample_df = pd.DataFrame(columns=[
        "property_id", "city", "location", "bedrooms", "area_sqft",
        "price", "price_per_sqft", "property_type", "furnishing",
        "ready_to_move", "rera_registered", "Latitude", "Longitude",
    ])

    try:
        city_to_locs, loc_coords, coord_medians = get_location_metadata()
    except Exception as exc:
        errors.append(f"Location metadata / model bundle unavailable: {exc}")

    try:
        intel = get_locality_intelligence()
    except Exception as exc:
        errors.append(f"Locality intelligence unavailable: {exc}")

    active_info = get_active_model_info()
    model_metrics = {
        "train_rows": active_info["train_rows"],
        "test_rows": active_info["test_rows"],
        "hyperparameters": {"n_estimators": active_info["n_estimators"]},
        "R2": active_info["r2"],
        "MAE": active_info["mae"],
        "median_absolute_error": active_info["median_ae"],
        "version": active_info["version"],
        "label": active_info["label"],
        "is_leak_free": active_info["is_leak_free"],
    }

    sample_v2_path = PROJECT_ROOT / "data" / "phase3c_v1" / "featured_properties_sample_v2.csv"
    sample_path = sample_v2_path if sample_v2_path.exists() else (PROJECT_ROOT / "data" / "processed" / "featured_properties_sample.csv")
    if sample_path.exists():
        try:
            sample_df = pd.read_csv(sample_path)
            for col in ("ready_to_move", "rera_registered"):
                sample_df[f"{col}_norm"] = sample_df[col].apply(normalize_bool_status) if col in sample_df.columns else "Unknown"
            for col in ("area_sqft", "bedrooms", "price", "price_per_sqft", "Latitude", "Longitude"):
                if col in sample_df.columns:
                    sample_df[col] = pd.to_numeric(sample_df[col], errors="coerce")
        except Exception as exc:
            errors.append(f"Could not read featured listings sample CSV: {exc}")
    else:
        errors.append(f"Featured listings sample CSV not found at {sample_path.name}.")

    return city_to_locs, loc_coords, coord_medians, intel, model_metrics, sample_df, errors


city_to_locs, loc_coords, coord_medians, intel, model_metrics, sample_df, load_errors = load_app_resources()

city_stats_map = intel.get("city_stats", {}) or {}
total_city_labels = len(city_stats_map)
distinct_metro_count = count_distinct_metros(list(city_stats_map.keys()))
total_cleaned_rows = (
    int(model_metrics.get("train_rows", 0)) + int(model_metrics.get("test_rows", 0))
    if model_metrics.get("train_rows") and model_metrics.get("test_rows")
    else int(intel.get("summary", {}).get("total_records_analyzed", 0))
)
total_market_stat_rows = int(intel.get("summary", {}).get("total_records_analyzed", 0))
tuned_n_estimators = int(model_metrics.get("hyperparameters", {}).get("n_estimators", 0))
tuned_r2 = model_metrics.get("R2")
tuned_mae = model_metrics.get("MAE")
tuned_medae = model_metrics.get("median_absolute_error")

r2_display = f"{tuned_r2:.4f}" if isinstance(tuned_r2, (int, float)) else "N/A"
mae_display = f"₹{tuned_mae / 1e5:.2f}L" if isinstance(tuned_mae, (int, float)) else "N/A"
medae_display = f"₹{tuned_medae / 1e5:.2f}L" if isinstance(tuned_medae, (int, float)) else "N/A"
trees_display = f"{tuned_n_estimators:,}" if tuned_n_estimators > 0 else "N/A"

model_ready = True
model_error_msg = ""
try:
    warm_model_bundle()
except Exception as exc:
    model_ready = False
    model_error_msg = str(exc)

if "selected_property_for_pred" not in st.session_state:
    st.session_state.selected_property_for_pred = None
if "nav_page" not in st.session_state or st.session_state.nav_page not in PAGES:
    st.session_state.nav_page = "Home"
if "sidebar_nav_radio" not in st.session_state or st.session_state.sidebar_nav_radio not in PAGES:
    st.session_state.sidebar_nav_radio = st.session_state.nav_page


def navigate_to(page_name: str):
    """Update both top/footer nav state and sidebar radio state atomically."""
    if page_name in PAGES:
        st.session_state.nav_page = page_name
        st.session_state.sidebar_nav_radio = page_name


def _on_sidebar_nav_change():
    st.session_state.nav_page = st.session_state.sidebar_nav_radio


# ============================================================================
# 4. REFINED SIDEBAR (MOBILE DRAWER & TECHNICAL STATUS)
# ============================================================================
with st.sidebar:
    st.markdown("""
    <div style="display:flex;align-items:center;gap:0.7rem;padding-bottom:0.9rem;border-bottom:1px solid #E4DFD4;margin-bottom:0.9rem;">
        <div class="bp-brand-mark">B</div>
        <div>
            <div class="bp-brand-name" style="font-size:1.2rem;">BharatProp <span>AI</span></div>
            <div class="bp-brand-sub">Navigation &amp; Status</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Keep sidebar radio synced whenever nav_page was changed programmatically
    if st.session_state.sidebar_nav_radio != st.session_state.nav_page:
        st.session_state.sidebar_nav_radio = st.session_state.nav_page

    st.radio(
        "Primary Menu",
        PAGES,
        key="sidebar_nav_radio",
        on_change=_on_sidebar_nav_change,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown(f"""
    <div style="background:#F9F8F4;border:1px solid #E4DFD4;border-radius:4px;padding:0.95rem;">
        <div style="font-size:0.68rem;font-weight:700;color:#9A7B45;text-transform:uppercase;letter-spacing:0.14em;margin-bottom:0.45rem;">Active Model</div>
        <div style="font-size:0.80rem;color:#1B263B;line-height:1.65;">
            <div><b>Version:</b> {esc(model_metrics.get('version', 'phase3b_v1'))}</div>
            <div><b>Engine:</b> LightGBM ({esc(trees_display)} trees)</div>
            <div><b>Split:</b> {'Leak-Free Group' if model_metrics.get('is_leak_free') else 'Legacy Split'}</div>
            <div><b>Dataset:</b> {total_cleaned_rows:,} listings</div>
            <div><b>Test R²:</b> {esc(r2_display)} &nbsp;|&nbsp; <b>MedAE:</b> {esc(medae_display)}</div>
        </div>
        <div style="font-size:0.70rem;color:#526071;margin-top:0.5rem;line-height:1.45;">
            Kolkata is represented by 6 labels in the source data ({distinct_metro_count} metros / {total_city_labels} labels).
        </div>
    </div>
    """, unsafe_allow_html=True)


# ============================================================================
# 5. WEBSITE HEADER + FUNCTIONAL HORIZONTAL NAVIGATION BAR
# ============================================================================
status_html = (
    f'<span class="bp-status-pill"><span class="bp-status-dot"></span>LightGBM Active • {esc(model_metrics.get("version", "phase3b_v1"))}</span>'
    if model_ready
    else '<span class="bp-status-pill" style="background:#FBECEC;border-color:#E6BDBD;color:#9F2A2B;">Model Unavailable</span>'
)

st.markdown(f"""
<div class="bp-header">
    <div class="bp-brand">
        <div class="bp-brand-mark">B</div>
        <div>
            <div class="bp-brand-name">BharatProp <span>AI</span></div>
            <div class="bp-brand-sub">Indian Residential Valuation &amp; Decision Support</div>
        </div>
    </div>
    <div class="bp-header-meta">
        {status_html}
        <span class="bp-meta-text">{distinct_metro_count} Metros &nbsp;·&nbsp; {total_cleaned_rows:,} Cleaned Listings</span>
    </div>
</div>
""", unsafe_allow_html=True)

# Functional website-style horizontal top navigation bar (every button navigates via session_state)
st.markdown('<div class="bp-topnav-wrap">', unsafe_allow_html=True)
nav_cols = st.columns(len(PAGES))
for idx, page_name in enumerate(PAGES):
    is_active = st.session_state.nav_page == page_name
    with nav_cols[idx]:
        st.button(
            NAV_SHORT_LABELS[page_name],
            key=f"topnav_{page_name}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
            help=page_name,
            on_click=navigate_to,
            args=(page_name,),
        )
st.markdown('</div>', unsafe_allow_html=True)

for err_msg in load_errors:
    st.warning(f"Data Notice: {err_msg}")
if not model_ready:
    st.error(f"Model bundle could not be loaded: {model_error_msg}. Predictions and comparisons are disabled.")


# ============================================================================
# PAGE 1: HOME
# ============================================================================
if st.session_state.nav_page == "Home":
    hero_uri = get_hero_image_uri()
    st.markdown(f"""
    <div class="bp-hero">
        <img src="{hero_uri}" class="bp-hero-bg" alt="Illustrative contemporary Indian residential architecture at twilight">
        <div class="bp-hero-overlay"></div>
        <div class="bp-hero-content">
            <div class="bp-hero-eyebrow">Editorial PropTech Intelligence · Academic Prototype</div>
            <h1 class="bp-hero-title">Make Smarter Real Estate Investment Decisions.</h1>
            <p class="bp-hero-subtitle">
                Evaluate advertised residential listing prices across {distinct_metro_count} Indian metropolitan markets using a leak-free tuned LightGBM model, transparent heuristic risk screening, and comparable listing analysis.
            </p>
            <div class="bp-hero-stats">
                <div>
                    <div class="bp-hero-stat-val">{total_cleaned_rows:,}</div>
                    <div class="bp-hero-stat-lbl">Cleaned Listings</div>
                </div>
                <div>
                    <div class="bp-hero-stat-val">{distinct_metro_count} Metros</div>
                    <div class="bp-hero-stat-lbl">{total_city_labels} Dataset Labels</div>
                </div>
                <div>
                    <div class="bp-hero-stat-val">{esc(r2_display)}</div>
                    <div class="bp-hero-stat-lbl">Holdout R²</div>
                </div>
                <div>
                    <div class="bp-hero-stat-val">{esc(medae_display)}</div>
                    <div class="bp-hero-stat-lbl">Median Abs. Error</div>
                </div>
            </div>
        </div>
        <div class="bp-hero-caption">Illustrative architectural visual</div>
    </div>
    """, unsafe_allow_html=True)

    # Primary CTA Row
    cta1, cta2, cta3 = st.columns(3)
    with cta1:
        if st.button("Estimate Property Value →", type="primary", use_container_width=True, key="hero_cta_predict"):
            st.session_state.nav_page = "AI Price Prediction"
            st.rerun()
    with cta2:
        if st.button("Browse Listing Explorer →", type="secondary", use_container_width=True, key="hero_cta_explore"):
            st.session_state.nav_page = "Property Explorer"
            st.rerun()
    with cta3:
        if st.button("Compare Properties →", type="secondary", use_container_width=True, key="hero_cta_compare"):
            st.session_state.nav_page = "Property Comparison"
            st.rerun()

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    # Integrated Quick Search Panel
    st.markdown(render_section_header(
        "Property Search",
        "Explore Covered Markets",
        "Filter genuine advertised listings from the cleaned sample by city, locality, and configuration.",
    ), unsafe_allow_html=True)

    available_cities = sorted(list(city_to_locs.keys()))
    if not available_cities:
        st.warning("No city metadata available. Please check results/location_metadata.json.")
    else:
        st.markdown('<div class="bp-panel">', unsafe_allow_html=True)
        s_col1, s_col2, s_col3, s_col4 = st.columns([2, 2, 1.8, 1.4])
        with s_col1:
            default_home_idx = available_cities.index("Bangalore") if "Bangalore" in available_cities else 0
            quick_city = st.selectbox("Metro / City Label", available_cities, index=default_home_idx, key="home_city")
        with s_col2:
            sample_locs_for_city = (
                sorted(sample_df[sample_df["city"] == quick_city]["location"].dropna().unique().tolist())
                if not sample_df.empty
                else []
            )
            quick_loc_opts = ["All Localities"] + (sample_locs_for_city or sorted(city_to_locs.get(quick_city, [])))
            quick_loc = st.selectbox("Locality", quick_loc_opts, index=0, key="home_loc")
        with s_col3:
            bhk_opts = ["All BHK"] + [f"{b} BHK" for b in [0, 1, 2, 3, 4, 5, 6]]
            quick_bhk_label = st.selectbox("Configuration", bhk_opts, index=0, key="home_bhk")
        with s_col4:
            st.markdown("<div style='height: 1.65rem;'></div>", unsafe_allow_html=True)
            if st.button("Explore Market →", use_container_width=True, type="primary"):
                st.session_state.explorer_city_override = quick_city
                st.session_state.explorer_loc_override = quick_loc
                st.session_state.explorer_bhk_override = [] if quick_bhk_label == "All BHK" else [int(quick_bhk_label.split()[0])]
                st.session_state.explorer_page_num = 1
                st.session_state.nav_page = "Property Explorer"
                st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # Featured Listings (Genuine rows from sample v2)
    if not sample_df.empty:
        st.markdown(render_section_header(
            "Curated Sample",
            "Featured Advertised Listings",
            "Genuine records from the cleaned dataset sample. Architectural photographs are illustrative visuals.",
        ), unsafe_allow_html=True)
        feat_parts = []
        for fc in ["Mumbai", "Bangalore", "Hyderabad"]:
            sub = sample_df[(sample_df["city"] == fc) & (sample_df["property_type"].isin(["Apartment", "Villa"]))]
            if not sub.empty:
                feat_parts.append(sub.iloc[[0]])
        if feat_parts:
            feat_df = pd.concat(feat_parts)
            fcols = st.columns(len(feat_df))
            for i, (ridx, row) in enumerate(feat_df.iterrows()):
                card_html, id_lbl, rera_n, rtm_n, bhk_v = render_property_card_html(row, int(ridx))
                with fcols[i]:
                    st.markdown(card_html, unsafe_allow_html=True)
                    if st.button(f"Analyze {id_lbl}", key=f"home_feat_{int(ridx)}", use_container_width=True):
                        st.session_state.selected_property_for_pred = {
                            "city": str(row.get("city", "Bangalore")),
                            "location": str(row.get("location", "Other")),
                            "area_sqft": float(row["area_sqft"]) if pd.notna(row.get("area_sqft")) else 1000.0,
                            "bedrooms": bhk_v,
                            "property_type": str(row.get("property_type", "Apartment")),
                            "furnishing": str(row.get("furnishing", "Unknown")),
                            "ready_to_move": rtm_n,
                            "rera_registered": rera_n,
                            "Property_status": "Ready to move" if rtm_n == "True" else ("Under Construction" if rtm_n == "False" else "Unknown"),
                            "Property_building_status": "Unknown",
                        }
                        st.session_state.nav_page = "AI Price Prediction"
                        st.rerun()

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # Supported Cities Discovery Grid
    st.markdown(render_section_header(
        "Market Coverage",
        "Largest Metropolitan Markets in Dataset",
        "Static listing counts and median advertised rates per sq.ft derived from the cleaned dataset (not live market feeds).",
    ), unsafe_allow_html=True)

    top_cities_data = sorted(
        [(k, v) for k, v in city_stats_map.items() if v.get("count", 0) > 0],
        key=lambda x: -x[1]["count"],
    )[:6]
    if top_cities_data:
        c_cols = st.columns(3)
        for idx, (cname, stats) in enumerate(top_cities_data):
            with c_cols[idx % 3]:
                st.markdown(f"""
                <div class="bp-kpi-card" style="margin-bottom:0.55rem;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
                        <div class="bp-serif" style="font-size:1.25rem;font-weight:600;color:#0D1B2A;">{esc(cname)}</div>
                        <span class="bp-status-pill" style="font-size:0.68rem;">{int(stats.get('count', 0)):,} listings</span>
                    </div>
                    <div style="font-size:0.84rem;color:#526071;margin-bottom:0.75rem;">
                        Median Advertised Price: <strong style="color:#0D1B2A;">₹{float(stats.get('median_price', 0)) / 1e5:,.1f} Lakh</strong>
                    </div>
                    <div style="display:flex;justify-content:space-between;font-size:0.79rem;border-top:1px solid #EFECE4;padding-top:0.55rem;">
                        <span style="color:#526071;">Median Unit Rate</span>
                        <span style="font-weight:700;color:#0E6B5E;">₹{float(stats.get('median_price_per_sqft', 0)):,.0f} / sq.ft</span>
                    </div>
                </div>
                """, unsafe_allow_html=True)
                if st.button(f"View {cname} Listings →", key=f"home_city_btn_{cname}", use_container_width=True):
                    st.session_state.explorer_city_override = cname
                    st.session_state.explorer_loc_override = "All Localities"
                    st.session_state.explorer_bhk_override = []
                    st.session_state.explorer_page_num = 1
                    st.session_state.nav_page = "Property Explorer"
                    st.rerun()

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)

    # AI-Powered Workflow (4 Clean Editorial Steps)
    st.markdown(render_section_header(
        "Methodology",
        "How BharatProp AI Works",
        "A transparent, reproducible workflow linking leak-free valuation modeling with practical buyer decision support.",
    ), unsafe_allow_html=True)

    h_cols = st.columns(4)
    steps = [
        ("01", "Spatial Encoding", "Locality-level median coordinates where available, city-level medians with missingness flags otherwise, and one-hot encoded attributes."),
        ("02", "LightGBM Valuation", f"Leak-free tuned model ({trees_display} trees, L1/MAE loss, 1,265 encoded features) estimating advertised listing prices."),
        ("03", "Heuristic Risk Screen", "5-factor rule-based indicator (0–100) evaluating model error ratio, listing dispersion (CV), RERA flag, construction, and liquidity."),
        ("04", "Decision Support", "Transparent BUY, HOLD, or AVOID guidance with local sensitivity drivers, comparable listings, and exportable PDF summaries."),
    ]
    for col, (num, title, desc) in zip(h_cols, steps):
        with col:
            st.markdown(f"""
            <div class="bp-step-card">
                <div class="bp-step-num">{num}</div>
                <div class="bp-step-title">{esc(title)}</div>
                <div class="bp-step-desc">{esc(desc)}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
    st.info(
        "Transparency Notice: Dataset figures reflect **advertised listing prices** (not registered sale prices). "
        "Risk scores are **heuristic screening indicators**, and multi-year projections are **illustrative assumption-based scenarios**."
    )


# ============================================================================
# PAGE 2: PROPERTY EXPLORER
# ============================================================================
elif st.session_state.nav_page == "Property Explorer":
    st.markdown(render_section_header(
        "Property Directory",
        "Listing Explorer",
        "Browse genuine cleaned advertised listings across covered Indian cities. Missing RERA or completion fields are reported honestly as Unknown.",
    ), unsafe_allow_html=True)

    if sample_df.empty:
        st.error("Featured listings sample dataset is unavailable or empty.")
    else:
        if "explorer_city_override" in st.session_state:
            st.session_state.exp_city = st.session_state.pop("explorer_city_override")
            st.session_state.exp_loc = st.session_state.pop("explorer_loc_override", "All Localities")
            st.session_state.exp_bhk = st.session_state.pop("explorer_bhk_override", [])

        all_cities = ["All Cities"] + sorted(sample_df["city"].dropna().unique().tolist())
        if st.session_state.get("exp_city") not in all_cities:
            st.session_state.exp_city = "All Cities"

        all_bhks = sorted([int(b) for b in sample_df["bedrooms"].dropna().unique().tolist()])
        if "exp_bhk" not in st.session_state:
            st.session_state.exp_bhk = []

        price_min_val = float(sample_df["price"].min()) if sample_df["price"].notna().any() else 0.0
        price_max_val = float(sample_df["price"].max()) if sample_df["price"].notna().any() else 1e8
        area_min_val = float(sample_df["area_sqft"].min()) if sample_df["area_sqft"].notna().any() else 0.0
        area_max_val = float(sample_df["area_sqft"].max()) if sample_df["area_sqft"].notna().any() else 10000.0

        with st.expander("Filter & Sort Listings", expanded=True):
            f_c1, f_c2, f_c3, f_c4, f_c5 = st.columns(5)
            with f_c1:
                chosen_city = st.selectbox("Metro / City Label", all_cities, key="exp_city")
            with f_c2:
                loc_list = (
                    ["All Localities"] + sorted(sample_df[sample_df["city"] == chosen_city]["location"].dropna().unique().tolist())
                    if chosen_city != "All Cities" else ["All Localities"]
                )
                if st.session_state.get("exp_loc") not in loc_list:
                    st.session_state.exp_loc = "All Localities"
                chosen_loc = st.selectbox("Locality", loc_list, key="exp_loc")
            with f_c3:
                chosen_bhk = st.multiselect("BHK (empty = all)", all_bhks, key="exp_bhk")
            with f_c4:
                ptype_opts = ["All Types"] + sorted(sample_df["property_type"].dropna().unique().tolist())
                chosen_ptype = st.selectbox("Property Type", ptype_opts, key="exp_ptype")
            with f_c5:
                sort_by = st.selectbox(
                    "Sort By",
                    ["Price: Low to High", "Price: High to Low", "Area: High to Low", "Rate/Sqft: Low to High"],
                    key="exp_sort",
                )

            f_r1, f_r2, f_r3, f_r4 = st.columns(4)
            with f_r1:
                min_lakh = max(int(math.floor(price_min_val / 1e5)), 0)
                max_lakh = max(int(math.ceil(price_max_val / 1e5)), min_lakh + 10)
                price_range_lakh = st.slider("Price Range (₹ Lakh)", min_lakh, max_lakh, (min_lakh, max_lakh), key="exp_price_range")
            with f_r2:
                min_a = int(math.floor(area_min_val))
                max_a = max(int(math.ceil(area_max_val)), min_a + 100)
                area_range = st.slider("Area Range (sq.ft)", min_a, max_a, (min_a, max_a), key="exp_area_range")
            with f_r3:
                rera_filter = st.selectbox("RERA Status", ["All", "RERA Listed", "Not RERA Registered", "RERA Unknown"], key="exp_rera")
            with f_r4:
                rtm_filter = st.selectbox("Completion Status", ["All", "Ready to Move", "Under Construction", "Status Unknown"], key="exp_rtm")

        filtered = sample_df.copy()
        if chosen_city != "All Cities":
            filtered = filtered[filtered["city"] == chosen_city]
        if chosen_loc != "All Localities":
            filtered = filtered[filtered["location"] == chosen_loc]
        if chosen_bhk:
            filtered = filtered[filtered["bedrooms"].isin(chosen_bhk)]
        if chosen_ptype != "All Types":
            filtered = filtered[filtered["property_type"] == chosen_ptype]

        filtered = filtered[
            (filtered["price"] >= price_range_lakh[0] * 1e5)
            & (filtered["price"] <= price_range_lakh[1] * 1e5)
            & (filtered["area_sqft"] >= area_range[0])
            & (filtered["area_sqft"] <= area_range[1])
        ]

        rera_map = {"RERA Listed": "True", "Not RERA Registered": "False", "RERA Unknown": "Unknown"}
        if rera_filter in rera_map:
            filtered = filtered[filtered["rera_registered_norm"] == rera_map[rera_filter]]

        rtm_map = {"Ready to Move": "True", "Under Construction": "False", "Status Unknown": "Unknown"}
        if rtm_filter in rtm_map:
            filtered = filtered[filtered["ready_to_move_norm"] == rtm_map[rtm_filter]]

        sort_col, sort_asc = {
            "Price: Low to High": ("price", True),
            "Price: High to Low": ("price", False),
            "Area: High to Low": ("area_sqft", False),
            "Rate/Sqft: Low to High": ("price_per_sqft", True),
        }[sort_by]
        filtered = filtered.sort_values(sort_col, ascending=sort_asc, na_position="last")

        per_page = 12
        total_matches = len(filtered)
        total_pages = max(1, math.ceil(total_matches / per_page))
        pg_c1, pg_c2 = st.columns([3.5, 1])
        with pg_c1:
            st.caption(
                f"Showing **{total_matches}** matching advertised listings (photographs are locally stored illustrative images, "
                "not photographs of specific listings)."
            )
        with pg_c2:
            default_pg = min(int(st.session_state.get("explorer_page_num", 1)), total_pages)
            page_num = st.number_input("Page", min_value=1, max_value=total_pages, value=default_pg, step=1, key="exp_page_num_input")
            st.session_state.explorer_page_num = int(page_num)

        if filtered.empty:
            st.warning("No sample listings match these criteria. Broaden your filters to see results.")
        else:
            start_i = (int(page_num) - 1) * per_page
            display_items = filtered.iloc[start_i:start_i + per_page]
            cols = st.columns(3)
            for i, (row_idx, row) in enumerate(display_items.iterrows()):
                card_html, display_id_label, rera_norm, rtm_norm, bhk_val = render_property_card_html(row, int(row_idx))
                with cols[i % 3]:
                    st.markdown(card_html, unsafe_allow_html=True)
                    if st.button(f"Analyze Valuation ({display_id_label})", key=f"btn_eval_{int(row_idx)}", use_container_width=True):
                        st.session_state.selected_property_for_pred = {
                            "city": str(row.get("city", "Bangalore")),
                            "location": str(row.get("location", "Other")),
                            "area_sqft": float(row["area_sqft"]) if pd.notna(row.get("area_sqft")) else 1000.0,
                            "bedrooms": bhk_val,
                            "property_type": str(row.get("property_type", "Apartment")),
                            "furnishing": str(row.get("furnishing", "Unknown")),
                            "ready_to_move": rtm_norm,
                            "rera_registered": rera_norm,
                            "Property_status": "Ready to move" if rtm_norm == "True" else ("Under Construction" if rtm_norm == "False" else "Unknown"),
                            "Property_building_status": "Unknown",
                        }
                        st.session_state.nav_page = "AI Price Prediction"
                        st.rerun()

            st.caption(f"Page {int(page_num)} of {total_pages} · {total_matches} matching listings")


# ============================================================================
# PAGE 3: AI PRICE PREDICTION
# ============================================================================
elif st.session_state.nav_page == "AI Price Prediction":
    st.markdown(render_section_header(
        "Predictive Valuation",
        "AI Listing Price Prediction",
        "Generate dynamic LightGBM estimates of advertised listing prices alongside genuine city/locality benchmarks, local model drivers, and comparable listings.",
    ), unsafe_allow_html=True)

    if not model_ready:
        st.error("Prediction engine is currently unavailable because the model bundle failed to load.")
    elif not city_to_locs:
        st.error("City and locality metadata could not be loaded.")
    else:
        prefill = st.session_state.selected_property_for_pred or {}
        cities = sorted(list(city_to_locs.keys()))

        prefill_sig = json.dumps(prefill, sort_keys=True, default=str) if prefill else ""
        if st.session_state.get("_last_applied_prefill_sig") != prefill_sig and prefill:
            pf_city = str(prefill.get("city", "Bangalore"))
            st.session_state.pred_city = pf_city if pf_city in cities else cities[0]
            pf_locs = sorted(city_to_locs.get(st.session_state.pred_city, ["Other"]))
            pf_loc = str(prefill.get("location", pf_locs[0]))
            st.session_state.pred_loc = pf_loc if pf_loc in pf_locs else pf_locs[0]
            st.session_state._last_applied_prefill_sig = prefill_sig

        st.markdown('<div class="bp-panel">', unsafe_allow_html=True)
        st.markdown("##### 1. Location (dynamic selection)")
        loc_c1, loc_c2 = st.columns(2)
        if st.session_state.get("pred_city") not in cities:
            st.session_state.pred_city = "Bangalore" if "Bangalore" in cities else cities[0]
        with loc_c1:
            in_city = st.selectbox("Metro / City Label", cities, key="pred_city")
        city_locs = sorted(city_to_locs.get(in_city, ["Other"]))
        if st.session_state.get("pred_loc") not in city_locs:
            st.session_state.pred_loc = city_locs[0]
        with loc_c2:
            in_loc = st.selectbox("Locality / Micro-Market", city_locs, key="pred_loc")
        st.markdown('</div>', unsafe_allow_html=True)

        with st.form("ai_prediction_form"):
            st.markdown("##### 2. Property Specifications")
            p_c1, p_c2, p_c3, p_c4 = st.columns(4)
            with p_c1:
                raw_area = float(prefill.get("area_sqft", 1350.0)) if prefill else 1350.0
                safe_area = min(max(raw_area, 150.0), 50000.0)
                in_area = st.number_input("Area (sq.ft)", min_value=150.0, max_value=50000.0, value=safe_area, step=50.0)
            with p_c2:
                bhk_choices = [0, 1, 2, 3, 4, 5, 6, 7, 8]
                pf_bhk = int(prefill.get("bedrooms", 3)) if prefill else 3
                in_bhk = st.selectbox("Bedrooms (0 = Plot)", bhk_choices, index=bhk_choices.index(pf_bhk) if pf_bhk in bhk_choices else 3)
            with p_c3:
                default_ptype = prefill.get("property_type", "Apartment")
                in_ptype = st.selectbox("Property Type", PROPERTY_TYPES, index=PROPERTY_TYPES.index(default_ptype) if default_ptype in PROPERTY_TYPES else 0)
            with p_c4:
                default_furn = prefill.get("furnishing", "Semi-Furnished")
                in_furn = st.selectbox("Furnishing", FURNISHING_OPTS, index=FURNISHING_OPTS.index(default_furn) if default_furn in FURNISHING_OPTS else 0)

            p_c5, p_c6, p_c7, p_c8 = st.columns(4)
            with p_c5:
                pf_pstatus = prefill.get("Property_status", "Ready to move")
                in_pstatus = st.selectbox("Construction Status", PROP_STATUS_OPTS, index=PROP_STATUS_OPTS.index(pf_pstatus) if pf_pstatus in PROP_STATUS_OPTS else 2)
            with p_c6:
                pf_bstatus = prefill.get("Property_building_status", "ACTIVE")
                in_bstatus = st.selectbox("Building Status", BUILDING_STATUS_OPTS, index=BUILDING_STATUS_OPTS.index(pf_bstatus) if pf_bstatus in BUILDING_STATUS_OPTS else 3)
            with p_c7:
                pf_rtm = normalize_bool_status(prefill.get("ready_to_move", "True")) if prefill else "True"
                in_rtm = st.selectbox("Ready to Move?", TRI_BOOL_OPTS, index=TRI_BOOL_OPTS.index(pf_rtm))
            with p_c8:
                pf_rera = normalize_bool_status(prefill.get("rera_registered", "True")) if prefill else "True"
                in_rera = st.selectbox("RERA Registered?", TRI_BOOL_OPTS, index=TRI_BOOL_OPTS.index(pf_rera))

            predict_btn = st.form_submit_button("Run LightGBM Valuation", use_container_width=True, type="primary")

        if predict_btn:
            prop_data = {
                "city": in_city, "location": in_loc, "area_sqft": in_area,
                "bedrooms": in_bhk, "property_type": in_ptype, "furnishing": in_furn,
                "Property_status": in_pstatus, "Property_building_status": in_bstatus,
                "ready_to_move": in_rtm, "rera_registered": in_rera,
            }
            try:
                with st.spinner("Running preprocessing and LightGBM inference..."):
                    cache_analysis(run_full_analysis(prop_data), is_demo_sample=False)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

        if "last_pred" in st.session_state and "last_prop" in st.session_state:
            res = st.session_state.last_pred
            prop = st.session_state.last_prop

            st.markdown("<div style='height: 1.1rem;'></div>", unsafe_allow_html=True)
            if st.session_state.get("last_is_demo_sample"):
                st.info("Showing a pre-computed demo sample (Bangalore / Whitefield). Submit the form above to evaluate your own property.")
            if res.get("was_clamped_to_min"):
                st.warning(
                    f"Raw model output ({format_currency(res.get('raw_model_price', 0))}) fell below ₹1.00 Lakh "
                    "and was clamped to the minimum display bound."
                )

            loc_rate = res.get("locality_median_ppsqft")
            loc_cnt = int(res.get("locality_sample_count", 0))
            city_rate = res.get("city_median_ppsqft")
            city_cnt = int(res.get("city_sample_count", 0))

            k1, k2, k3, k4 = st.columns(4)
            with k1:
                st.markdown(render_kpi_card("Estimated Listing Price", res["formatted_price"], f"LightGBM ({model_metrics.get('version', 'phase3b_v1')})", accent=True), unsafe_allow_html=True)
            with k2:
                st.markdown(render_kpi_card("Predicted Rate / sq.ft", f"₹{res['price_per_sqft']:,.0f}", "Model estimate ÷ area"), unsafe_allow_html=True)
            with k3:
                loc_sub = f"{prop['location']} (n={loc_cnt:,})" if loc_rate is not None else "No locality benchmark"
                st.markdown(render_kpi_card("Locality Median / sq.ft", format_opt_currency(loc_rate), loc_sub), unsafe_allow_html=True)
            with k4:
                city_sub = f"{prop['city']} (n={city_cnt:,})" if city_rate is not None else "No city benchmark"
                st.markdown(render_kpi_card("City Median / sq.ft", format_opt_currency(city_rate), city_sub), unsafe_allow_html=True)

            coords = res.get("coordinates_used", {})
            if coords.get("coordinate_note"):
                if coords.get("location_available"):
                    coord_txt = (
                        coords["coordinate_note"]
                        if coords.get("imputed")
                        else f"Coordinates used: `{coords.get('display_latitude'):.4f}, {coords.get('display_longitude'):.4f}` ({coords['coordinate_note']})"
                    )
                    st.caption(coord_txt)
                else:
                    st.warning(f"Coordinates unavailable: {coords['coordinate_note']}")

            # Market benchmark chart vs Local explanation side-by-side on desktop
            ch_l, ch_r = st.columns(2)
            with ch_l:
                bench_rows = [{"Entity": "Predicted Property", "Rate (₹/sq.ft)": round(res["price_per_sqft"], 1)}]
                if loc_rate is not None:
                    bench_rows.append({"Entity": f"Locality ({prop['location']})", "Rate (₹/sq.ft)": round(loc_rate, 1)})
                if city_rate is not None:
                    bench_rows.append({"Entity": f"City ({prop['city']})", "Rate (₹/sq.ft)": round(city_rate, 1)})
                fig_bench = px.bar(
                    pd.DataFrame(bench_rows), x="Entity", y="Rate (₹/sq.ft)", color="Entity",
                    color_discrete_sequence=[TOKENS["emerald"], TOKENS["navy"], TOKENS["gold"]],
                    text_auto=",.0f",
                )
                apply_plotly_theme(fig_bench, height=345, title="Market Benchmark Comparison (₹ / sq.ft)")
                fig_bench.update_layout(showlegend=False)
                st.plotly_chart(fig_bench, use_container_width=True)

            with ch_r:
                try:
                    shap_res = explain_property_prediction(prop, top_n=7)
                    top_c = shap_res.get("top_contributions", [])
                    if top_c:
                        shap_df = pd.DataFrame(top_c).iloc[::-1]
                        fig_shap = px.bar(
                            shap_df, x="contribution_lakh", y="feature", color="direction",
                            orientation="h", text_auto=".2f",
                            color_discrete_map={"Increases Estimate": TOKENS["emerald"], "Decreases Estimate": TOKENS["crimson"]},
                            labels={"contribution_lakh": "Impact (₹ Lakh)", "feature": ""},
                        )
                        apply_plotly_theme(fig_shap, height=345, title="Local Model Drivers (₹ Lakh)")
                        fig_shap.update_layout(legend=dict(orientation="h", yanchor="bottom", y=-0.28, x=0))
                        st.plotly_chart(fig_shap, use_container_width=True)
                        st.caption(f"Method: `{shap_res['method']}` — {shap_res.get('note', '')}")
                except Exception as exc:
                    st.warning(f"Local explanation unavailable: {exc}")

            st.caption(f"Uncertainty context: Estimates represent advertised listing prices. Phase 3B leak-free test MAE is **{mae_display}** and Median AE is **{medae_display}**.")

            # Comparable listings
            st.markdown("<div style='height: 0.7rem;'></div>", unsafe_allow_html=True)
            st.markdown(render_section_header(
                "Market Evidence",
                "Comparable Advertised Listings",
                "Genuine records matched from the cleaned dataset sample (distinct from the model explanation chart above).",
            ), unsafe_allow_html=True)
            comp_out = find_comparable_listings(prop, sample_df, max_results=6)
            comp_tbl = comp_out["comparables"]
            st.caption(comp_out["match_note"])
            if comp_tbl.empty:
                st.info("No comparable listings available in the sample for this selection.")
            else:
                dc = comp_tbl.copy()
                if "ready_to_move" in dc.columns:
                    dc["ready_to_move"] = dc["ready_to_move"].apply(format_completion_label)
                if "rera_registered" in dc.columns:
                    dc["rera_registered"] = dc["rera_registered"].apply(format_rera_label)
                if "price" in dc.columns:
                    dc["price_formatted"] = dc["price"].apply(format_currency)
                show_cols = [c for c in ["property_id", "location", "property_type", "bedrooms", "area_sqft", "price_formatted", "price_per_sqft", "furnishing", "ready_to_move", "rera_registered"] if c in dc.columns]
                st.dataframe(dc[show_cols], use_container_width=True, hide_index=True)

            act1, act2, act3 = st.columns(3)
            with act1:
                if st.button("View Risk Screening →", use_container_width=True):
                    st.session_state.nav_page = "Investment Risk"
                    st.rerun()
            with act2:
                if st.button("View BUY / HOLD / AVOID →", use_container_width=True):
                    st.session_state.nav_page = "Investment Decision"
                    st.rerun()
            with act3:
                if st.button("Export PDF Report →", use_container_width=True):
                    st.session_state.nav_page = "Reports"
                    st.rerun()


# ============================================================================
# PAGE 4: INVESTMENT RISK
# ============================================================================
elif st.session_state.nav_page == "Investment Risk":
    st.markdown(render_section_header(
        "Risk Screening",
        "Heuristic Investment Risk Profile",
        "Rule-based 0–100 screening indicator across five weighted dimensions. Not a calibrated probability of loss, legal clearance, or RERA verification.",
    ), unsafe_allow_html=True)

    had_user_eval = "last_risk" in st.session_state and "last_prop" in st.session_state
    if ensure_sample_analysis_loaded():
        if not had_user_eval or st.session_state.get("last_is_demo_sample"):
            st.info("Showing a demo sample property (3 BHK, Whitefield, Bangalore). Run AI Price Prediction to screen your own property.")

        risk = st.session_state.last_risk
        prop = st.session_state.last_prop
        score = float(risk.get("risk_score", 0.0))
        category = str(risk.get("risk_category", "UNKNOWN"))

        r_col1, r_col2 = st.columns([1.15, 1.85])
        with r_col1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=score,
                number={"font": {"size": 40, "family": "Playfair Display, Georgia, serif", "color": TOKENS["navy"]}},
                title={"text": f"Heuristic Score · {category}", "font": {"size": 14, "family": "Plus Jakarta Sans, sans-serif", "color": TOKENS["slate"]}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": TOKENS["muted"]},
                    "bar": {"color": TOKENS["navy"]},
                    "steps": [
                        {"range": [0, 35], "color": "#DCECE7"},
                        {"range": [35, 65], "color": "#F7EBD0"},
                        {"range": [65, 100], "color": "#F4D6D6"},
                    ],
                    "threshold": {"line": {"color": TOKENS["crimson"], "width": 3}, "thickness": 0.75, "value": score},
                },
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=42, b=16), paper_bgcolor=TOKENS["surface"])
            st.plotly_chart(fig_gauge, use_container_width=True)

        with r_col2:
            cv_val = risk.get("locality_cv")
            cv_text = f"{float(cv_val) * 100.0:.1f}% ({risk.get('volatility_source', 'dataset')})" if cv_val is not None else "Unavailable"
            med_ae_val = risk.get("city_median_ae")
            med_ae_text = format_currency(med_ae_val) if med_ae_val is not None else "Unavailable"
            st.markdown(f"""
            <div class="bp-kpi-card" style="display:flex;flex-direction:column;justify-content:center;min-height:280px;">
                <div class="bp-eyebrow">Evaluated Asset</div>
                <div class="bp-serif" style="font-size:1.55rem;color:#0D1B2A;margin-bottom:0.65rem;">
                    {esc(prop.get('bedrooms', 'N/A'))} BHK in {esc(prop.get('location', 'N/A'))}, {esc(prop.get('city', 'N/A'))}
                </div>
                <div style="font-size:0.90rem;color:#1B263B;line-height:1.85;">
                    <div><strong>Screening Tier:</strong> <span class="bp-status-pill">{esc(category)}</span></div>
                    <div><strong>City Median Abs. Error:</strong> {esc(med_ae_text)}</div>
                    <div><strong>Price-per-sq.ft Dispersion (CV):</strong> {esc(cv_text)}</div>
                    <div><strong>RERA Field:</strong> {esc(format_rera_label(prop.get('rera_registered')))} &nbsp;|&nbsp; <strong>Completion:</strong> {esc(format_completion_label(prop.get('ready_to_move')))}</div>
                </div>
                <div style="font-size:0.80rem;color:#526071;margin-top:0.8rem;border-top:1px solid #EFECE4;padding-top:0.65rem;">
                    {esc(risk.get('risk_summary', ''))}
                </div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
        raw_breakdown = risk.get("factor_breakdown", [])
        factor_records = []
        if isinstance(raw_breakdown, list):
            for item in raw_breakdown:
                if isinstance(item, dict):
                    factor_records.append({
                        "Risk Factor": str(item.get("factor", "Unknown Factor")),
                        "Assigned Points": float(item.get("score", 0.0)),
                        "Max Points": float(item.get("max", 25.0)),
                        "Impact": str(item.get("impact", "Unknown")),
                    })
        elif isinstance(raw_breakdown, dict):
            for k, v in raw_breakdown.items():
                factor_records.append({"Risk Factor": str(k), "Assigned Points": float(v) if isinstance(v, (int, float)) else 0.0, "Max Points": 25.0, "Impact": "Calculated"})

        if factor_records:
            bdf = pd.DataFrame(factor_records)
            fig_f = px.bar(
                bdf, x="Risk Factor", y="Assigned Points", text_auto=".1f",
                color="Impact",
                color_discrete_map={"Low": TOKENS["emerald"], "Moderate": TOKENS["gold"], "High": TOKENS["crimson"], "Calculated": TOKENS["navy"]},
                hover_data=["Max Points"],
            )
            apply_plotly_theme(fig_f, height=340, title="5-Factor Heuristic Breakdown (Lower Points = Lower Screening Risk)")
            st.plotly_chart(fig_f, use_container_width=True)
            st.dataframe(bdf, use_container_width=True, hide_index=True)

        st.caption(f"Methodology: {risk.get('methodology_note', 'Heuristic rule-based screening indicator (0-100).')}")


# ============================================================================
# PAGE 5: MARKET INSIGHTS
# ============================================================================
elif st.session_state.nav_page == "Market Insights":
    st.markdown(render_section_header(
        "Cross-Sectional Analytics",
        "Market Insights & Assumption-Based Scenarios",
        "Advertised listing distributions across dataset city labels paired with illustrative assumption-based compounding scenarios (not validated historical forecasts).",
    ), unsafe_allow_html=True)

    city_df = pd.DataFrame([
        {"City": k, "Median Rate / Sq.Ft (₹)": v["median_price_per_sqft"], "Listings": v["count"]}
        for k, v in city_stats_map.items() if v.get("count", 0) > 100
    ])
    if city_df.empty:
        st.warning("City benchmark statistics are unavailable.")
    else:
        city_df = city_df.sort_values("Median Rate / Sq.Ft (₹)", ascending=False)
        m1, m2 = st.columns(2)
        with m1:
            fig_c1 = px.bar(
                city_df, x="City", y="Median Rate / Sq.Ft (₹)", text_auto=",.0f",
                color_discrete_sequence=[TOKENS["navy"]],
            )
            apply_plotly_theme(fig_c1, height=390, title="Median Advertised Rate / sq.ft (n > 100)")
            st.plotly_chart(fig_c1, use_container_width=True)
        with m2:
            fig_c2 = px.pie(
                city_df.head(8), names="City", values="Listings", hole=0.52,
                color_discrete_sequence=PLOTLY_COLORS + ["#6F8FA6", "#A49988"],
            )
            apply_plotly_theme(fig_c2, height=390, title="Listing Share (Top 8 Dataset City Labels)")
            st.plotly_chart(fig_c2, use_container_width=True)

        st.caption(
            f"Source: {total_market_stat_rows:,} cleaned listing rows filtered to ₹500–₹200,000/sq.ft. "
            "Kolkata is split across 6 labels in the source dataset (`Kolkata Central` has <100 rows and is omitted from the >100 chart)."
        )

    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    if "last_trend" in st.session_state and isinstance(st.session_state.last_trend, dict):
        trend = st.session_state.last_trend
        projections = trend.get("projections", [])
        if projections and isinstance(projections, list):
            p_df = pd.DataFrame([
                {
                    "Horizon": p.get("period", f"Year {p.get('year', i + 1)}"),
                    "Lower Band": p.get("bear_price", 0.0),
                    "Base Scenario": p.get("base_price", 0.0),
                    "Upper Band": p.get("bull_price", 0.0),
                }
                for i, p in enumerate(projections) if isinstance(p, dict)
            ])
            if not p_df.empty:
                band_lbl = trend.get("band_label", "CV Dispersion Band")
                fig_proj = go.Figure()
                fig_proj.add_trace(go.Scatter(x=p_df["Horizon"], y=p_df["Upper Band"], mode="lines+markers", name=f"Upper {band_lbl}", line=dict(color=TOKENS["emerald"], width=2, dash="dot")))
                fig_proj.add_trace(go.Scatter(x=p_df["Horizon"], y=p_df["Base Scenario"], mode="lines+markers", name=f"Assumed Base ({trend.get('annual_cagr_pct', 'N/A')}% p.a.)", line=dict(color=TOKENS["navy"], width=3.5)))
                fig_proj.add_trace(go.Scatter(x=p_df["Horizon"], y=p_df["Lower Band"], mode="lines+markers", name=f"Lower {band_lbl}", line=dict(color=TOKENS["gold"], width=2, dash="dash")))
                apply_plotly_theme(fig_proj, height=390, title=f"Illustrative Assumption-Based Scenario — {trend.get('location', '')}, {trend.get('city', '')}")
                fig_proj.update_layout(yaxis_title="Illustrative Value (₹)", legend=dict(orientation="h", yanchor="bottom", y=-0.26, x=0))
                st.plotly_chart(fig_proj, use_container_width=True)
                st.info(
                    f"Growth tier: **{trend.get('trend_profile', 'N/A')}** (`{trend.get('cagr_source', 'unknown')}`, "
                    f"n={trend.get('sample_size', 0):,}). {trend.get('methodology', '')}"
                )
    else:
        st.info("Run AI Price Prediction first to generate illustrative 1–3 year scenarios for a specific property.")


# ============================================================================
# PAGE 6: PROPERTY COMPARISON
# ============================================================================
elif st.session_state.nav_page == "Property Comparison":
    st.markdown(render_section_header(
        "Side-by-Side Analysis",
        "Property Comparison & Scorecard",
        "Compare 2 or 3 candidate properties across estimated listing price, unit rate, heuristic risk, and decision guidance using compare_properties().",
    ), unsafe_allow_html=True)

    if not model_ready or not city_to_locs:
        st.error("Comparison requires the loaded LightGBM model and location metadata.")
    else:
        cities = sorted(list(city_to_locs.keys()))
        num_props = st.radio("Properties to compare", [2, 3], horizontal=True, key="cmp_count")
        cmp_cols = st.columns(num_props)
        defaults = [
            {"city": "Bangalore", "area": 1250.0, "bhk": 2},
            {"city": "Mumbai", "area": 1000.0, "bhk": 2},
            {"city": "Hyderabad", "area": 1500.0, "bhk": 3},
        ]
        candidate_props: List[Dict[str, Any]] = []
        for idx, col in enumerate(cmp_cols):
            letter = chr(65 + idx)
            d = defaults[idx]
            with col:
                st.markdown(f'<div class="bp-panel"><strong>Property {letter}</strong>', unsafe_allow_html=True)
                city_key = f"cmp_city_{letter}"
                if st.session_state.get(city_key) not in cities:
                    st.session_state[city_key] = d["city"] if d["city"] in cities else cities[0]
                c_city = st.selectbox(f"Metro ({letter})", cities, key=city_key)
                c_locs = sorted(city_to_locs.get(c_city, ["Other"]))
                loc_key = f"cmp_loc_{letter}"
                if st.session_state.get(loc_key) not in c_locs:
                    st.session_state[loc_key] = c_locs[0]
                c_loc = st.selectbox(f"Locality ({letter})", c_locs, key=loc_key)
                c_area = st.number_input(f"Area sq.ft ({letter})", 150.0, 50000.0, d["area"], 50.0, key=f"cmp_area_{letter}")
                c_bhk = st.selectbox(f"BHK ({letter})", [0, 1, 2, 3, 4, 5, 6], index=d["bhk"], key=f"cmp_bhk_{letter}")
                c_ptype = st.selectbox(f"Type ({letter})", PROPERTY_TYPES, index=0, key=f"cmp_ptype_{letter}")
                c_furn = st.selectbox(f"Furnishing ({letter})", FURNISHING_OPTS, index=0, key=f"cmp_furn_{letter}")
                c_status = st.selectbox(f"Construction ({letter})", PROP_STATUS_OPTS, index=0, key=f"cmp_status_{letter}")
                c_bldg = st.selectbox(f"Building Status ({letter})", BUILDING_STATUS_OPTS, index=0, key=f"cmp_bldg_{letter}")
                c_rtm = st.selectbox(f"Ready to Move ({letter})", TRI_BOOL_OPTS, index=0, key=f"cmp_rtm_{letter}")
                c_rera = st.selectbox(f"RERA Listed ({letter})", TRI_BOOL_OPTS, index=0, key=f"cmp_rera_{letter}")
                st.markdown('</div>', unsafe_allow_html=True)
                candidate_props.append({
                    "city": c_city, "location": c_loc, "area_sqft": c_area, "bedrooms": c_bhk,
                    "property_type": c_ptype, "furnishing": c_furn, "Property_status": c_status,
                    "Property_building_status": c_bldg, "ready_to_move": c_rtm, "rera_registered": c_rera,
                })

        if st.button("Run Comparative Valuation Scorecard", type="primary", use_container_width=True):
            try:
                with st.spinner("Comparing properties..."):
                    st.session_state.last_comparison = compare_properties(candidate_props)
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")

        results = st.session_state.get("last_comparison")
        if results:
            st.markdown("<div style='height:0.8rem;'></div>", unsafe_allow_html=True)
            res_cols = st.columns(len(results))
            table_rows = []
            for item, col in zip(results, res_cols):
                p, pred, risk, trend, dec = item["property"], item["prediction"], item["risk"], item["trend"], item["decision"]
                rec = dec["recommendation"]
                pill_bg = TOKENS["emerald_soft"] if rec == "BUY" else (TOKENS["amber_soft"] if rec == "HOLD" else TOKENS["crimson_soft"])
                pill_fg = TOKENS["emerald_dark"] if rec == "BUY" else (TOKENS["amber"] if rec == "HOLD" else TOKENS["crimson"])
                ratio = dec.get("valuation_gap_ratio")
                ratio_txt = f"{ratio:.2f}x ({dec['valuation_vs_locality_pct']:+.1f}%)" if ratio is not None else "N/A"
                with col:
                    st.markdown(f"""
                    <div class="bp-kpi-card">
                        <div class="bp-eyebrow">{esc(item['id'])}</div>
                        <div class="bp-serif" style="font-size:1.65rem;color:#0D1B2A;margin-bottom:0.45rem;">{esc(pred['formatted_price'])}</div>
                        <span class="bp-decision-pill" style="background:{pill_bg};color:{pill_fg};margin-bottom:0.75rem;">VERDICT: {esc(rec)}</span>
                        <div style="font-size:0.84rem;color:#1B263B;line-height:1.8;">
                            <div><b>Rate / sq.ft:</b> ₹{pred['price_per_sqft']:,.0f}</div>
                            <div><b>vs Benchmark:</b> {esc(ratio_txt)}</div>
                            <div><b>Heuristic Risk:</b> {esc(risk['risk_score'])}/100 ({esc(risk['risk_category'])})</div>
                            <div><b>Assumed Growth:</b> {esc(trend['annual_cagr_pct'])}% p.a.</div>
                            <div><b>Specs:</b> {esc(p['bedrooms'])} BHK {esc(p['property_type'])}, {p['area_sqft']:,.0f} sq.ft</div>
                            <div><b>Location:</b> {esc(p['location'])}, {esc(p['city'])}</div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                table_rows.append({
                    "Property": item["id"], "Location": f"{p['location']}, {p['city']}",
                    "Type": p["property_type"], "Area (sq.ft)": p["area_sqft"],
                    "Est. Price": pred["formatted_price"], "Rate/sq.ft (₹)": round(pred["price_per_sqft"], 0),
                    "Risk (/100)": risk["risk_score"], "Ratio vs Bench": ratio_txt,
                    "RERA": format_rera_label(p["rera_registered"]), "Verdict": rec,
                })

            comp_df = pd.DataFrame(table_rows)
            st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
            st.dataframe(comp_df, use_container_width=True, hide_index=True)
            fig_cmp = px.bar(comp_df, x="Property", y="Rate/sq.ft (₹)", text_auto=",.0f", color_discrete_sequence=[TOKENS["emerald"]])
            apply_plotly_theme(fig_cmp, height=300, title="Estimated Unit Rate Comparison (₹ / sq.ft)")
            st.plotly_chart(fig_cmp, use_container_width=True)


# ============================================================================
# PAGE 7: INVESTMENT DECISION
# ============================================================================
elif st.session_state.nav_page == "Investment Decision":
    st.markdown(render_section_header(
        "Decision Guidance",
        "BUY / HOLD / AVOID Assessment",
        "Transparent rule-based comparison of the modeled listing rate against actual locality/city medians and the heuristic risk screening score.",
    ), unsafe_allow_html=True)

    had_user_eval = "last_decision" in st.session_state
    if ensure_sample_analysis_loaded():
        if not had_user_eval or st.session_state.get("last_is_demo_sample"):
            st.info("Showing a demo sample property (3 BHK, Whitefield, Bangalore). Run AI Price Prediction to evaluate your own property.")

        decision = st.session_state.last_decision
        rec = str(decision.get("recommendation", "HOLD"))
        rationale = str(decision.get("rationale", "No rationale available."))
        ratio = decision.get("valuation_gap_ratio")
        pct_vs = decision.get("valuation_vs_locality_pct")
        bench_src = decision.get("benchmark_source", "unavailable")
        thresholds = decision.get("decision_thresholds", DECISION_THRESHOLDS)
        badge_class = "bp-decision-buy" if rec == "BUY" else ("bp-decision-hold" if rec == "HOLD" else "bp-decision-avoid")
        ratio_display = f"{float(ratio):.2f}x {bench_src.title()} Median" if ratio is not None else "Benchmark N/A"
        pct_display = f"({float(pct_vs):+.1f}% vs median)" if pct_vs is not None else "Insufficient comparable data"

        st.markdown(f"""
        <div class="bp-decision-banner {badge_class}">
            <div>
                <div style="font-size:0.70rem;font-weight:700;text-transform:uppercase;letter-spacing:0.14em;opacity:0.85;">Heuristic Recommendation</div>
                <div class="bp-serif" style="font-size:2.1rem;font-weight:700;line-height:1.15;">{esc(rec)}</div>
            </div>
            <div style="text-align:right;">
                <div style="font-size:0.70rem;font-weight:700;text-transform:uppercase;letter-spacing:0.10em;opacity:0.85;">Valuation Ratio</div>
                <div class="bp-serif" style="font-size:1.55rem;font-weight:700;">{esc(ratio_display)}</div>
                <div style="font-size:0.80rem;">{esc(pct_display)}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="bp-kpi-card" style="margin-bottom:1.1rem;">
            <div class="bp-eyebrow">Transparent Rationale</div>
            <p style="font-size:0.96rem;color:#1B263B;line-height:1.65;margin:0.35rem 0 1rem 0;">{esc(rationale)}</p>
            <div style="font-size:0.84rem;color:#526071;border-top:1px solid #EFECE4;padding-top:0.85rem;line-height:1.8;">
                <strong style="color:#0D1B2A;">Exact Backend Rule Thresholds (DECISION_THRESHOLDS)</strong><br>
                • <b>AVOID:</b> Risk score &gt; {thresholds['avoid_risk_gt']:.0f}/100, or valuation ratio &gt; {thresholds['avoid_ratio_gt']:.2f}x with risk &gt; {thresholds['avoid_ratio_risk_gt']:.0f}/100.<br>
                • <b>BUY:</b> Valuation ratio ≤ {thresholds['buy_ratio_lte']:.2f}x with risk ≤ {thresholds['buy_risk_lte']:.0f}/100, or low risk ≤ {thresholds['buy_low_risk_lte']:.0f}/100 with ratio ≤ {thresholds['buy_low_risk_ratio_lte']:.2f}x.<br>
                • <b>HOLD:</b> All remaining cases, or whenever benchmark data is unavailable.
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.info("Disclaimer: This is an academic decision-support prototype based on advertised listing prices. It does not guarantee investment returns, verify legal title, or replace certified appraisal.")


# ============================================================================
# PAGE 8: LOCATION EXPLORER
# ============================================================================
elif st.session_state.nav_page == "Location Explorer":
    st.markdown(render_section_header(
        "Geospatial View",
        "Interactive Location Explorer",
        "Explore sample listings with verified dataset coordinates on OpenStreetMap. Missing coordinates are reported transparently without fabricating pins.",
    ), unsafe_allow_html=True)

    map_cities = sorted(list(city_to_locs.keys())) if city_to_locs else sorted(sample_df["city"].dropna().unique().tolist())
    if not map_cities:
        st.error("No cities available to display.")
    else:
        mc1, mc2 = st.columns([1, 2.5])
        with mc1:
            default_map_idx = map_cities.index("Bangalore") if "Bangalore" in map_cities else 0
            map_city = st.selectbox("Select Metro / City Label", map_cities, index=default_map_idx)
            city_all = sample_df[sample_df["city"] == map_city]
            city_points = city_all[
                city_all["Latitude"].notna() & city_all["Longitude"].notna()
                & city_all["Latitude"].between(6.0, 38.0) & city_all["Longitude"].between(68.0, 98.0)
            ].copy()
            cstats = city_stats_map.get(map_city, {})
            st.markdown(render_kpi_card("Coordinate Coverage", f"{len(city_points)} / {len(city_all)}", f"Valid pins in {map_city}", accent=True), unsafe_allow_html=True)
            st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)
            if cstats:
                st.markdown(render_kpi_card("Dataset Median / sq.ft", f"₹{float(cstats.get('median_price_per_sqft', 0)):,.0f}", f"From {int(cstats.get('count', 0)):,} listings"), unsafe_allow_html=True)

        with mc2:
            if not city_points.empty:
                fig_map = px.scatter_map(
                    city_points, lat="Latitude", lon="Longitude", color="price", size="area_sqft",
                    hover_name="location", hover_data={"bedrooms": True, "price": ":,.0f", "price_per_sqft": ":,.0f"},
                    color_continuous_scale=[[0, TOKENS["emerald"]], [0.5, TOKENS["gold"]], [1, TOKENS["navy"]]],
                    size_max=15, zoom=10, map_style="open-street-map",
                    title=f"Advertised Listing Sample Map: {map_city} ({len(city_points)} mapped points)",
                )
                fig_map.update_layout(height=470, margin=dict(l=0, r=0, t=38, b=0), paper_bgcolor=TOKENS["surface"])
                st.plotly_chart(fig_map, use_container_width=True)
            else:
                st.warning(
                    f"No valid latitude/longitude coordinates are recorded in the dataset sample for **{map_city}** "
                    f"(0 of {len(city_all)} listings). No fabricated pins or cross-city fallbacks are displayed."
                )


# ============================================================================
# PAGE 9: BATCH CSV EVALUATOR
# ============================================================================
elif st.session_state.nav_page == "Batch CSV Evaluator":
    st.markdown(render_section_header(
        "Bulk Valuation",
        "Batch CSV Property Evaluator",
        "Score multiple listings in one upload using the active LightGBM model, with schema validation, row-level error handling, and downloadable enriched outputs.",
    ), unsafe_allow_html=True)

    b1, b2 = st.columns([2.2, 1])
    with b1:
        st.info(
            f"**Required columns:** `city`, `location`, `area_sqft`, `bedrooms`  \n"
            f"**Optional columns:** `property_type`, `furnishing`, `Property_status`, `Property_building_status`, `ready_to_move`, `rera_registered`  \n"
            f"**Limits:** Max **25 MB** file size · up to **{MAX_BATCH_ROWS} rows** per batch."
        )
    with b2:
        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        st.download_button(
            label="Download Sample CSV Template",
            data=get_batch_template_csv().encode("utf-8"),
            file_name="bharatprop_batch_template.csv",
            mime="text/csv",
            use_container_width=True,
        )

    uploaded = st.file_uploader("Upload Property CSV", type=["csv"], key="batch_csv_uploader")
    if uploaded is not None:
        if not model_ready:
            st.error("Batch evaluation requires the active LightGBM model bundle.")
        elif getattr(uploaded, "size", 0) > MAX_UPLOAD_BYTES:
            st.error(
                f"Uploaded file ({uploaded.size / (1024 * 1024):.2f} MB) exceeds the "
                f"{MAX_UPLOAD_BYTES / (1024 * 1024):.0f} MB safety limit."
            )
        else:
            try:
                try:
                    raw_df = pd.read_csv(uploaded, encoding="utf-8")
                except UnicodeDecodeError:
                    uploaded.seek(0)
                    raw_df = pd.read_csv(uploaded, encoding="latin-1")
                st.caption(f"Loaded **{len(raw_df):,}** rows × **{len(raw_df.columns)}** columns from `{esc(uploaded.name)}`.")
                with st.expander("Preview Uploaded Data (first 10 rows)", expanded=False):
                    st.dataframe(raw_df.head(10), use_container_width=True, hide_index=True)

                if st.button("Run Batch Evaluation", type="primary", use_container_width=True):
                    pbar = st.progress(0, text="Scoring properties...")
                    enriched_df, summary = process_property_batch(
                        raw_df,
                        progress_callback=lambda done, total: pbar.progress(int(done / max(total, 1) * 100), text=f"Scored {done} / {total}..."),
                    )
                    pbar.empty()
                    st.session_state.last_batch_df = enriched_df
                    st.session_state.last_batch_summary = summary
            except Exception as exc:
                st.error(f"Batch CSV error: {exc}")

    if "last_batch_df" in st.session_state and "last_batch_summary" in st.session_state:
        bdf = st.session_state.last_batch_df
        bsum = st.session_state.last_batch_summary
        if bsum.get("truncated_to_limit"):
            st.warning(f"Input exceeded {bsum['max_rows_limit']} rows and was truncated.")

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(render_kpi_card("Succeeded / Total", f"{bsum['success_count']} / {bsum['total_properties']}", f"Errors: {bsum['error_count']}", accent=True), unsafe_allow_html=True)
        with k2:
            st.markdown(render_kpi_card("Total Est. Value", bsum["formatted_valuation_sum"], "Sum of valid estimates"), unsafe_allow_html=True)
        with k3:
            st.markdown(render_kpi_card("BUY / HOLD / AVOID", f"{bsum['buy_count']} / {bsum['hold_count']} / {bsum['avoid_count']}", "Heuristic verdicts"), unsafe_allow_html=True)
        with k4:
            st.markdown(render_kpi_card("Mean Risk Score", f"{bsum.get('mean_risk_score', 'N/A')} / 100", f"Model: {bsum.get('model_version', 'phase3b_v1')}"), unsafe_allow_html=True)

        st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
        st.dataframe(bdf, use_container_width=True, hide_index=True)
        safe_export_df = sanitize_csv_for_export(bdf)
        st.download_button(
            label="Download Enriched Predictions CSV",
            data=safe_export_df.to_csv(index=False).encode("utf-8"),
            file_name=f"bharatprop_batch_results_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
            mime="text/csv",
            type="primary",
            use_container_width=True,
        )


# ============================================================================
# PAGE 10: MODEL PERFORMANCE
# ============================================================================
elif st.session_state.nav_page == "Model Performance":
    st.markdown(render_section_header(
        "Research & Evaluation",
        "Model Performance & Leakage Correction",
        "Verified Phase 3B leak-free evaluation comparing Median Reference, Random Forest, LightGBM Baseline, and Tuned LightGBM against historical pre-audit results.",
    ), unsafe_allow_html=True)

    p3b_dir = PROJECT_ROOT / "results" / "phase3b_v1"
    comp_path = p3b_dir / "model_comparison_phase3b.csv"
    leak_path = PROJECT_ROOT / "data" / "phase3b_v1" / "leakage_proof.json"
    ba_path = p3b_dir / "before_vs_after_leakage_comparison.csv"
    city_err_path = p3b_dir / "lightgbm_error_by_city.csv"
    band_err_path = p3b_dir / "lightgbm_error_by_price_band.csv"
    fi_path = p3b_dir / "lightgbm_tuned_feature_importance.csv"
    preds_path = p3b_dir / "lightgbm_tuned_test_predictions.csv"

    if not comp_path.exists():
        st.warning("Phase 3B evaluation artifacts not found in results/phase3b_v1/.")
    else:
        comp_df = pd.read_csv(comp_path)
        display_comp = comp_df.copy()
        display_comp["MAE (₹L)"] = (display_comp["MAE_Raw_INR"] / 1e5).round(2)
        display_comp["MedAE (₹L)"] = (display_comp["Median_AE_Raw_INR"] / 1e5).round(2)
        display_comp["RMSE (₹L)"] = (display_comp["RMSE_Raw_INR"] / 1e5).round(2)
        st.dataframe(
            display_comp[["Model", "MAE (₹L)", "MedAE (₹L)", "RMSE (₹L)", "R2_Raw", "Negative_Preds", "Train_Time_s", "Inference_Time_s", "Model_Size_MB"]],
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "Random Forest fairness disclosure: On `sklearn 1.6.1` Windows, RF `max_features=1.0` over 1,265 sparse one-hot "
            "features stalled (>18 min; 4 trees took 96.9s). Phase 3B RF therefore used `max_features='sqrt'` (35 features/split), "
            "explaining its lower `R² = 0.6821`."
        )

        if leak_path.exists():
            proof = json.loads(leak_path.read_text(encoding="utf-8"))
            st.markdown("<div style='height:0.5rem;'></div>", unsafe_allow_html=True)
            l1, l2, l3, l4 = st.columns(4)
            with l1:
                st.markdown(render_kpi_card("Exact Overlap (Test∈Train)", str(proof["exact_row_overlap_train_test"]), "Down from 10,395", accent=True), unsafe_allow_html=True)
            with l2:
                st.markdown(render_kpi_card("Feature Overlap", str(proof["feature_tuple_overlap_train_test"]), "Down from 24,565", accent=True), unsafe_allow_html=True)
            with l3:
                st.markdown(render_kpi_card("Clean Unique Rows", f"{proof['total_cleaned_rows']:,}", "After outlier & dedup clean"), unsafe_allow_html=True)
            with l4:
                st.markdown(render_kpi_card("Train / Val / Test", f"{proof['train_rows'] // 1000}k / {proof['val_rows'] // 1000}k / {proof['test_rows'] // 1000}k", "GroupShuffleSplit (seed=42)"), unsafe_allow_html=True)

        if ba_path.exists():
            ba_df = pd.read_csv(ba_path)
            fig_ba = px.bar(ba_df, x="Model", y="MAE (₹L)", color="Split", barmode="group", text_auto=".2f", color_discrete_sequence=[TOKENS["crimson"], TOKENS["emerald"]])
            apply_plotly_theme(fig_ba, height=360, title="Historical (Leaky) vs Phase 3B (Leak-Free) — Holdout MAE (₹ Lakh)")
            st.plotly_chart(fig_ba, use_container_width=True)

        e1, e2 = st.columns(2)
        with e1:
            if city_err_path.exists():
                ce_df = pd.read_csv(city_err_path).sort_values("MAE", ascending=False)
                ce_df["MAE (₹L)"] = (ce_df["MAE"] / 1e5).round(2)
                fig_ce = px.bar(ce_df, x="city", y="MAE (₹L)", text_auto=".1f", color_discrete_sequence=[TOKENS["navy"]])
                apply_plotly_theme(fig_ce, height=360, title="Tuned LightGBM MAE by City Label (₹ Lakh)")
                st.plotly_chart(fig_ce, use_container_width=True)
        with e2:
            if band_err_path.exists():
                order = ["<25L", "25-50L", "50L-1Cr", "1-2Cr", "2-5Cr", ">5Cr"]
                be_df = pd.read_csv(band_err_path)
                be_df["price_band"] = pd.Categorical(be_df["price_band"], categories=order, ordered=True)
                be_df = be_df.sort_values("price_band")
                be_df["MAE (₹L)"] = (be_df["MAE"] / 1e5).round(2)
                be_df["MedAE (₹L)"] = (be_df["Median_AE"] / 1e5).round(2)
                fig_be = px.bar(be_df, x="price_band", y=["MAE (₹L)", "MedAE (₹L)"], barmode="group", text_auto=".1f", color_discrete_sequence=[TOKENS["navy"], TOKENS["emerald"]])
                apply_plotly_theme(fig_be, height=360, title="Error by Price Segment (₹ Lakh)")
                st.plotly_chart(fig_be, use_container_width=True)

        if fi_path.exists():
            fi_df = pd.read_csv(fi_path).head(15).iloc[::-1]
            fig_fi = px.bar(fi_df, x="importance", y="feature", orientation="h", color_discrete_sequence=[TOKENS["emerald"]])
            apply_plotly_theme(fig_fi, height=430, title="Top 15 Feature Importances (Split Count)")
            st.plotly_chart(fig_fi, use_container_width=True)

        if preds_path.exists():
            @st.cache_data
            def _load_eval_sample(p_str: str):
                full = pd.read_csv(p_str, usecols=["city", "actual_price", "predicted_price", "residual"])
                return full.sample(min(3000, len(full)), random_state=42)

            es = _load_eval_sample(str(preds_path))
            es["actual_lakh"] = es["actual_price"] / 1e5
            es["pred_lakh"] = es["predicted_price"] / 1e5
            es["res_lakh"] = es["residual"] / 1e5
            cap = float(es["actual_lakh"].quantile(0.98))
            lo, hi = float(es["res_lakh"].quantile(0.02)), float(es["res_lakh"].quantile(0.98))

            av1, av2 = st.columns(2)
            with av1:
                fig_av = px.scatter(es[es["actual_lakh"] <= cap], x="actual_lakh", y="pred_lakh", color="city", opacity=0.45, color_discrete_sequence=PLOTLY_COLORS)
                fig_av.add_trace(go.Scatter(x=[0, cap], y=[0, cap], mode="lines", name="Ideal y=x", line=dict(color=TOKENS["navy"], dash="dash")))
                apply_plotly_theme(fig_av, height=360, title="Actual vs Predicted (n=3,000, ≤ p98)")
                st.plotly_chart(fig_av, use_container_width=True)
            with av2:
                fig_res = px.histogram(es[(es["res_lakh"] >= lo) & (es["res_lakh"] <= hi)], x="res_lakh", nbins=60, color_discrete_sequence=[TOKENS["emerald"]])
                fig_res.add_vline(x=0, line_dash="dash", line_color=TOKENS["crimson"])
                apply_plotly_theme(fig_res, height=360, title="Residual Distribution (p2–p98, ₹ Lakh)")
                fig_res.update_layout(showlegend=False)
                st.plotly_chart(fig_res, use_container_width=True)


# ============================================================================
# PAGE 11: REPORTS
# ============================================================================
elif st.session_state.nav_page == "Reports":
    st.markdown(render_section_header(
        "Exportable Brief",
        "Downloadable PDF Valuation Report",
        "Generate a clean 1-page printable PDF summarizing the active estimate, market benchmarks, heuristic risk breakdown, illustrative scenarios, and limitations.",
    ), unsafe_allow_html=True)

    had_user_eval = "last_prop" in st.session_state and "last_pred" in st.session_state
    if ensure_sample_analysis_loaded():
        if not had_user_eval or st.session_state.get("last_is_demo_sample"):
            st.info("Previewing a demo sample property (3 BHK, Whitefield, Bangalore). Run AI Price Prediction to export a report for your own property.")

        prop, pred, risk, trend, dec = (
            st.session_state.last_prop, st.session_state.last_pred,
            st.session_state.last_risk, st.session_state.last_trend,
            st.session_state.last_decision,
        )
        st.markdown(f"""
        <div class="bp-kpi-card" style="margin-bottom:1.25rem;">
            <div class="bp-eyebrow">Report Preview</div>
            <div class="bp-serif" style="font-size:1.55rem;color:#0D1B2A;margin-bottom:0.65rem;">
                {esc(prop.get('bedrooms', 'N/A'))} BHK in {esc(prop.get('location', 'N/A'))}, {esc(prop.get('city', 'N/A'))}
            </div>
            <div style="font-size:0.90rem;color:#1B263B;line-height:1.85;">
                <div>• <b>Estimated Listing Price:</b> {esc(pred.get('formatted_price', 'N/A'))} (₹{float(pred.get('price_per_sqft', 0)):,.0f} / sq.ft)</div>
                <div>• <b>Actual Benchmarks:</b> Locality {esc(format_opt_currency(pred.get('locality_median_ppsqft'), '/sq.ft'))} &nbsp;|&nbsp; City {esc(format_opt_currency(pred.get('city_median_ppsqft'), '/sq.ft'))}</div>
                <div>• <b>Heuristic Risk Score:</b> {esc(risk.get('risk_score', 'N/A'))}/100 [{esc(risk.get('risk_category', 'N/A'))}]</div>
                <div>• <b>Assumed Growth Tier:</b> {esc(trend.get('annual_cagr_pct', 'N/A'))}% p.a. (illustrative scenario)</div>
                <div>• <b>Recommendation:</b> <strong style="color:#0E6B5E;">{esc(dec.get('recommendation', 'HOLD'))}</strong></div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        try:
            pdf_bytes = generate_property_pdf_bytes(prop, pred, risk, trend, dec)
            filename = f"BharatProp_Report_{safe_filename_part(prop.get('city'))}_{safe_filename_part(prop.get('location'))}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf"
            st.download_button(
                label="Download PDF Valuation Report",
                data=pdf_bytes, file_name=filename, mime="application/pdf",
                type="primary", use_container_width=True,
            )
            st.caption(f"PDF ready ({len(pdf_bytes):,} bytes) · Includes Phase 3B holdout metrics and limitations.")
        except Exception as exc:
            st.error(f"Could not generate PDF report: {exc}")


# ============================================================================
# 6. EDITORIAL FOOTER WITH FUNCTIONAL NAVIGATION LINKS
# ============================================================================
st.markdown(f"""
<div class="bp-footer">
    <div class="bp-footer-grid">
        <div>
            <div class="bp-brand-name" style="font-size:1.25rem;margin-bottom:0.5rem;">BharatProp <span>AI</span></div>
            <div class="bp-footer-text">
                Academic capstone decision-support prototype combining leak-free LightGBM listing-price estimation, heuristic risk screening, comparable listings, and illustrative scenario modeling.
            </div>
        </div>
        <div>
            <div class="bp-footer-heading">Platform</div>
            <div class="bp-footer-text">Listing Explorer<br>AI Price Prediction<br>Property Comparison<br>Batch CSV Evaluator</div>
        </div>
        <div>
            <div class="bp-footer-heading">Covered Metros</div>
            <div class="bp-footer-text">Mumbai · Chennai<br>Bangalore · Delhi<br>Hyderabad · Kolkata*<br>Lucknow · Ahmedabad · Gurgaon</div>
        </div>
        <div>
            <div class="bp-footer-heading">Transparency</div>
            <div class="bp-footer-text">Advertised listing prices<br>Heuristic risk screening<br>Assumption-based scenarios<br>No guaranteed returns</div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Functional footer quick-jump links
ft_cols = st.columns(5)
for col, (lbl, target) in zip(ft_cols, [
    ("Home", "Home"),
    ("Explorer", "Property Explorer"),
    ("Price Prediction", "AI Price Prediction"),
    ("Model Performance", "Model Performance"),
    ("PDF Reports", "Reports"),
]):
    with col:
        st.button(
            lbl,
            key=f"footer_nav_{target}",
            use_container_width=True,
            on_click=navigate_to,
            args=(target,),
        )

st.markdown(f"""
<div class="bp-footer-bottom">
    <div>BharatProp AI · Final-Year Engineering Capstone (*Kolkata split into 6 dataset labels)</div>
    <div>Active Model: {esc(model_metrics.get('version', 'phase3b_v1'))} ({esc(trees_display)} trees) · Random Forest Baseline</div>
</div>
""", unsafe_allow_html=True)
