"""
ui_components.py  -  BharatProp AI Design System & Reusable UI Library (Phase 3D)

Visual Identity: Editorial Indian PropTech ("Architectural Digest x Institutional Precision")
Palette:
  - Midnight Navy   : #0D1B2A  (Primary brand, editorial headings, hero overlay)
  - Charcoal Slate  : #1B263B  (Primary body text, strong anchors)
  - Warm Ivory      : #F9F8F4  (Page canvas background)
  - Crisp Alabaster : #FFFFFF  (Card & surface backgrounds)
  - Muted Emerald   : #0E6B5E  (Primary interactive accent, positive indicators)
  - Champagne Gold  : #B08D57  (Restrained luxury hairline/label accent)
  - Soft Stone      : #E6E2D8  (Refined borders & dividers)

Zero external runtime dependencies. Prefers locally stored optimized architectural
images in assets/images/ with graceful SVG architectural placeholders if missing.
"""

import base64
import html
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PROJECT_ROOT / "assets" / "images"

# Design Tokens (Single Source of Truth)
TOKENS = {
    "navy": "#0D1B2A",
    "navy_soft": "#162A40",
    "slate": "#1B263B",
    "muted": "#526071",
    "subtle": "#64748B",
    "ivory": "#F9F8F4",
    "surface": "#FFFFFF",
    "surface_alt": "#F3F1EB",
    "border": "#E4DFD4",
    "border_strong": "#CFC8B8",
    "emerald": "#0E6B5E",
    "emerald_soft": "#E8F3F0",
    "emerald_dark": "#0A5248",
    "gold": "#9A7B45",
    "gold_soft": "#F6F0E4",
    "amber": "#9A6700",
    "amber_soft": "#FDF6E3",
    "crimson": "#9F2A2B",
    "crimson_soft": "#FBECEC",
}

# Unified Plotly Layout Palette
PLOTLY_COLORS = [
    TOKENS["emerald"],
    TOKENS["navy"],
    TOKENS["gold"],
    "#4A6B82",
    "#7A9A8B",
    "#8E7C68",
]

# Cache base64 image URIs in-memory
_IMAGE_URI_CACHE: Dict[str, str] = {}


def _svg_fallback_uri(title: str = "Architectural Residence") -> str:
    """Offline-safe minimalist architectural SVG fallback (zero broken images)."""
    safe_title = html.escape(title)
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="640" height="420" viewBox="0 0 640 420">
      <rect width="640" height="420" fill="#ECE8DF"/>
      <rect x="110" y="130" width="160" height="210" fill="#1B263B" opacity="0.88"/>
      <rect x="290" y="95" width="210" height="245" fill="#0D1B2A" opacity="0.92"/>
      <rect x="315" y="125" width="38" height="32" fill="#E4DFD4" opacity="0.65"/>
      <rect x="372" y="125" width="38" height="32" fill="#E4DFD4" opacity="0.65"/>
      <rect x="429" y="125" width="38" height="32" fill="#E4DFD4" opacity="0.65"/>
      <rect x="315" y="176" width="38" height="32" fill="#B08D57" opacity="0.55"/>
      <rect x="372" y="176" width="38" height="32" fill="#E4DFD4" opacity="0.65"/>
      <rect x="429" y="176" width="38" height="32" fill="#E4DFD4" opacity="0.65"/>
      <rect x="135" y="160" width="32" height="28" fill="#E4DFD4" opacity="0.55"/>
      <rect x="185" y="160" width="32" height="28" fill="#E4DFD4" opacity="0.55"/>
      <rect x="135" y="206" width="32" height="28" fill="#E4DFD4" opacity="0.55"/>
      <rect x="185" y="206" width="32" height="28" fill="#B08D57" opacity="0.55"/>
      <rect x="60" y="340" width="520" height="3" fill="#0E6B5E"/>
      <text x="320" y="378" text-anchor="middle" font-family="Georgia, serif" font-size="14" fill="#526071" letter-spacing="1.2">{safe_title}</text>
    </svg>"""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def get_local_image_uri(filename: str, fallback_title: str = "BharatProp Residence") -> str:
    """Load an optimized local asset from assets/images/ as a base64 data URI."""
    if filename in _IMAGE_URI_CACHE:
        return _IMAGE_URI_CACHE[filename]

    path = ASSETS_DIR / filename
    if path.exists() and path.stat().st_size > 0:
        ext = path.suffix.lower().lstrip(".")
        mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
        data = base64.b64encode(path.read_bytes()).decode("ascii")
        uri = f"data:{mime};base64,{data}"
    else:
        uri = _svg_fallback_uri(fallback_title)

    _IMAGE_URI_CACHE[filename] = uri
    return uri


def get_hero_image_uri() -> str:
    """Return the locally stored editorial hero architectural photograph."""
    return get_local_image_uri("hero_architecture.jpg", "BharatProp AI Architectural Residence")


def get_property_image(ptype: str, seed: int = 0) -> str:
    """Return a legally reusable, locally stored illustrative architectural image URI."""
    low = str(ptype or "").lower()
    if "villa" in low:
        return get_local_image_uri("card_villa.jpg", "Contemporary Villa (Illustrative)")
    if "house" in low or "floor" in low:
        return get_local_image_uri("card_house.jpg", "Independent Residence (Illustrative)")
    if "plot" in low or "land" in low:
        return get_local_image_uri("card_house.jpg", "Residential Land (Illustrative)")
    # Rotate calmly across apartment / house / villa for visual variety
    if seed % 5 == 0 and (ASSETS_DIR / "card_house.jpg").exists():
        return get_local_image_uri("card_house.jpg", "Residential Building (Illustrative)")
    if seed % 7 == 0:
        return get_local_image_uri("card_villa.jpg", "Premium Residence (Illustrative)")
    return get_local_image_uri("card_apartment.jpg", "Modern Apartment (Illustrative)")


def apply_plotly_theme(fig, height: int = 380, title: Optional[str] = None):
    """Apply consistent BharatProp editorial styling to every Plotly chart."""
    layout_kwargs: Dict[str, Any] = dict(
        height=height,
        template="plotly_white",
        paper_bgcolor=TOKENS["surface"],
        plot_bgcolor=TOKENS["surface"],
        font=dict(
            family="Plus Jakarta Sans, Inter, -apple-system, BlinkMacSystemFont, sans-serif",
            color=TOKENS["slate"],
            size=12,
        ),
        margin=dict(l=36, r=24, t=54 if title else 34, b=42),
        xaxis=dict(gridcolor="#EFECE4", zerolinecolor="#E4DFD4", linecolor="#E4DFD4"),
        yaxis=dict(gridcolor="#EFECE4", zerolinecolor="#E4DFD4", linecolor="#E4DFD4"),
        hoverlabel=dict(bgcolor=TOKENS["navy"], font_color="#FFFFFF", font_size=12),
    )
    if title is not None:
        layout_kwargs["title"] = dict(
            text=title,
            font=dict(family="Playfair Display, Georgia, serif", size=16, color=TOKENS["navy"]),
            x=0.01,
            xanchor="left",
        )
    fig.update_layout(**layout_kwargs)
    return fig


def render_section_header(eyebrow: str, title: str, description: str = "") -> str:
    """Return refined editorial section heading HTML."""
    desc_html = f'<p class="bp-section-desc">{html.escape(description)}</p>' if description else ""
    return f"""
    <div class="bp-section-header">
        <div class="bp-eyebrow">{html.escape(eyebrow)}</div>
        <h2 class="bp-section-title">{html.escape(title)}</h2>
        {desc_html}
    </div>
    """


def render_kpi_card(label: str, value: str, subtext: str = "", accent: bool = False) -> str:
    """Return a clean, restrained architectural KPI card."""
    val_cls = "bp-kpi-value bp-kpi-accent" if accent else "bp-kpi-value"
    sub_html = f'<div class="bp-kpi-sub">{html.escape(subtext)}</div>' if subtext else ""
    return f"""
    <div class="bp-kpi-card">
        <div class="bp-kpi-label">{html.escape(label)}</div>
        <div class="{val_cls}">{html.escape(value)}</div>
        {sub_html}
    </div>
    """


# ============================================================================
# REFINED EDITORIAL CSS (Desktop, Laptop, Tablet, Mobile)
# ============================================================================
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@500;600;700&family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

    :root {
        --bp-navy: #0D1B2A;
        --bp-navy-soft: #162A40;
        --bp-slate: #1B263B;
        --bp-muted: #526071;
        --bp-ivory: #F9F8F4;
        --bp-surface: #FFFFFF;
        --bp-surface-alt: #F3F1EB;
        --bp-border: #E4DFD4;
        --bp-border-strong: #CFC8B8;
        --bp-emerald: #0E6B5E;
        --bp-emerald-soft: #E8F3F0;
        --bp-emerald-dark: #0A5248;
        --bp-gold: #9A7B45;
        --bp-gold-soft: #F6F0E4;
        --bp-amber: #9A6700;
        --bp-amber-soft: #FDF6E3;
        --bp-crimson: #9F2A2B;
        --bp-crimson-soft: #FBECEC;
        --bp-shadow-sm: 0 1px 3px rgba(13, 27, 42, 0.05);
        --bp-shadow-md: 0 8px 24px rgba(13, 27, 42, 0.07);
        --bp-shadow-lg: 0 18px 40px rgba(13, 27, 42, 0.10);
    }

    /* Hide default Streamlit chrome while preserving accessibility */
    #MainMenu, footer { visibility: hidden; }
    header[data-testid="stHeader"] {
        background: rgba(249, 248, 244, 0.85) !important;
        backdrop-filter: blur(8px);
        height: 2.2rem !important;
    }

    /* Global Ivory Canvas */
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background-color: var(--bp-ivory) !important;
        color: var(--bp-slate) !important;
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
    }

    .block-container {
        max-width: 1280px !important;
        padding-top: 1.4rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 2rem !important;
        padding-right: 2rem !important;
    }

    /* Editorial Headings */
    h1, h2, h3, .bp-serif {
        font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
        color: var(--bp-navy) !important;
        letter-spacing: -0.015em;
    }
    h4, h5, h6 {
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif !important;
        font-weight: 600 !important;
        color: var(--bp-navy) !important;
    }

    /* Subtle Refined Sidebar (Secondary Navigation + Model Switch / Status) */
    [data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid var(--bp-border) !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] label {
        color: var(--bp-slate) !important;
    }

    /* Hide ugly radio dots in sidebar navigation & style as clean vertical website menu */
    [data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 0.2rem !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        background: transparent;
        border-radius: 6px;
        padding: 0.45rem 0.7rem !important;
        margin: 0 !important;
        transition: background 0.18s ease, color 0.18s ease;
        border-left: 2px solid transparent;
        font-size: 0.88rem !important;
        font-weight: 500 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: var(--bp-surface-alt);
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label[data-checked="true"],
    [data-testid="stSidebar"] [data-testid="stRadio"] div[role="radiogroup"] > label:has(input:checked) {
        background: var(--bp-emerald-soft) !important;
        border-left: 2px solid var(--bp-emerald) !important;
        color: var(--bp-navy) !important;
        font-weight: 600 !important;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] input[type="radio"] {
        display: none;
    }
    [data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
        display: none !important;
    }

    /* Top Website Header Bar */
    .bp-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding: 0.85rem 0 0.75rem 0;
        border-bottom: 1px solid var(--bp-border);
        margin-bottom: 0.85rem;
        flex-wrap: wrap;
    }
    .bp-brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .bp-brand-mark {
        width: 34px;
        height: 34px;
        border: 1.5px solid var(--bp-navy);
        background: var(--bp-navy);
        color: #F9F8F4;
        display: flex;
        align-items: center;
        justify-content: center;
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.1rem;
        font-weight: 700;
        letter-spacing: -0.02em;
    }
    .bp-brand-name {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.38rem;
        font-weight: 700;
        color: var(--bp-navy);
        line-height: 1.05;
        letter-spacing: -0.02em;
    }
    .bp-brand-name span {
        color: var(--bp-emerald);
    }
    .bp-brand-sub {
        font-size: 0.67rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: var(--bp-gold);
        margin-top: 2px;
    }
    .bp-header-meta {
        display: flex;
        align-items: center;
        gap: 0.9rem;
        flex-wrap: wrap;
    }
    .bp-status-pill {
        display: inline-flex;
        align-items: center;
        gap: 0.4rem;
        font-size: 0.74rem;
        font-weight: 600;
        color: var(--bp-emerald-dark);
        background: var(--bp-emerald-soft);
        border: 1px solid #C5DDD7;
        padding: 0.28rem 0.75rem;
        border-radius: 2px;
        letter-spacing: 0.02em;
    }
    .bp-status-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: var(--bp-emerald);
    }
    .bp-meta-text {
        font-size: 0.78rem;
        font-weight: 500;
        color: var(--bp-muted);
    }

    /* Streamlit Horizontal Top Nav Buttons (Website-Style Bar) */
    .bp-topnav-wrap .stButton > button {
        background: transparent !important;
        color: var(--bp-slate) !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        padding: 0.42rem 0.35rem !important;
        font-size: 0.80rem !important;
        font-weight: 500 !important;
        box-shadow: none !important;
        white-space: nowrap !important;
        transition: all 0.16s ease !important;
    }
    .bp-topnav-wrap .stButton > button:hover {
        color: var(--bp-emerald) !important;
        border-bottom-color: var(--bp-border-strong) !important;
        background: transparent !important;
    }
    .bp-topnav-wrap .stButton > button[kind="primary"] {
        background: transparent !important;
        color: var(--bp-navy) !important;
        font-weight: 700 !important;
        border-bottom: 2px solid var(--bp-emerald) !important;
    }

    /* Primary & Secondary Action Buttons */
    .stButton > button[kind="primary"],
    .stFormSubmitButton > button[kind="primary"],
    .stDownloadButton > button[kind="primary"] {
        background-color: var(--bp-navy) !important;
        color: #FFFFFF !important;
        border: 1px solid var(--bp-navy) !important;
        border-radius: 4px !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em !important;
        transition: all 0.18s ease !important;
        box-shadow: var(--bp-shadow-sm) !important;
    }
    .stButton > button[kind="primary"]:hover,
    .stFormSubmitButton > button[kind="primary"]:hover,
    .stDownloadButton > button[kind="primary"]:hover {
        background-color: var(--bp-emerald) !important;
        border-color: var(--bp-emerald) !important;
        color: #FFFFFF !important;
    }
    .stButton > button[kind="secondary"],
    .stDownloadButton > button[kind="secondary"] {
        background-color: var(--bp-surface) !important;
        color: var(--bp-navy) !important;
        border: 1px solid var(--bp-border-strong) !important;
        border-radius: 4px !important;
        font-weight: 500 !important;
        transition: all 0.18s ease !important;
    }
    .stButton > button[kind="secondary"]:hover,
    .stDownloadButton > button[kind="secondary"]:hover {
        border-color: var(--bp-navy) !important;
        background-color: var(--bp-surface-alt) !important;
    }

    /* Hero Section with Local Architectural Photography */
    .bp-hero {
        position: relative;
        min-height: 410px;
        border-radius: 4px;
        overflow: hidden;
        background-color: var(--bp-navy);
        margin-top: 0.75rem;
        margin-bottom: 2.2rem;
        box-shadow: var(--bp-shadow-lg);
        display: flex;
        align-items: flex-end;
    }
    .bp-hero-bg {
        position: absolute;
        inset: 0;
        width: 100%;
        height: 100%;
        object-fit: cover;
        object-position: center;
    }
    .bp-hero-overlay {
        position: absolute;
        inset: 0;
        background: linear-gradient(
            90deg,
            rgba(13, 27, 42, 0.90) 0%,
            rgba(13, 27, 42, 0.72) 48%,
            rgba(13, 27, 42, 0.22) 100%
        );
    }
    .bp-hero-content {
        position: relative;
        z-index: 2;
        padding: 3rem 3.2rem;
        max-width: 720px;
        color: #FFFFFF;
    }
    .bp-hero-eyebrow {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.18em;
        color: #E3CFA8;
        margin-bottom: 0.9rem;
    }
    .bp-hero-title {
        font-family: 'Playfair Display', Georgia, serif !important;
        font-size: 2.95rem !important;
        font-weight: 600 !important;
        line-height: 1.12 !important;
        color: #FFFFFF !important;
        margin: 0 0 1rem 0 !important;
    }
    .bp-hero-subtitle {
        font-size: 1.02rem;
        line-height: 1.65;
        color: rgba(249, 248, 244, 0.88);
        margin: 0 0 1.8rem 0;
        max-width: 580px;
    }
    .bp-hero-stats {
        display: flex;
        flex-wrap: wrap;
        gap: 2.4rem;
        padding-top: 1.25rem;
        border-top: 1px solid rgba(255, 255, 255, 0.20);
    }
    .bp-hero-stat-val {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.55rem;
        font-weight: 600;
        color: #FFFFFF;
        line-height: 1.1;
    }
    .bp-hero-stat-lbl {
        font-size: 0.72rem;
        color: rgba(249, 248, 244, 0.74);
        text-transform: uppercase;
        letter-spacing: 0.08em;
        margin-top: 0.25rem;
    }
    .bp-hero-caption {
        position: absolute;
        bottom: 12px;
        right: 16px;
        z-index: 2;
        font-size: 0.68rem;
        color: rgba(249, 248, 244, 0.72);
        letter-spacing: 0.03em;
    }

    /* Section Headings */
    .bp-section-header {
        margin-top: 0.75rem;
        margin-bottom: 1.35rem;
        padding-bottom: 0.65rem;
        border-bottom: 1px solid var(--bp-border);
    }
    .bp-eyebrow {
        font-size: 0.71rem;
        font-weight: 700;
        color: var(--bp-gold);
        text-transform: uppercase;
        letter-spacing: 0.16em;
        margin-bottom: 0.3rem;
    }
    .bp-section-title {
        font-family: 'Playfair Display', Georgia, serif !important;
        font-size: 1.95rem !important;
        font-weight: 600 !important;
        color: var(--bp-navy) !important;
        margin: 0 0 0.35rem 0 !important;
        line-height: 1.2 !important;
    }
    .bp-section-desc {
        font-size: 0.92rem;
        color: var(--bp-muted);
        max-width: 780px;
        line-height: 1.6;
        margin: 0;
    }

    /* Refined KPI & Content Cards */
    .bp-kpi-card {
        background: var(--bp-surface);
        border: 1px solid var(--bp-border);
        border-radius: 4px;
        padding: 1.25rem 1.35rem;
        box-shadow: var(--bp-shadow-sm);
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
        height: 100%;
    }
    .bp-kpi-card:hover {
        border-color: var(--bp-border-strong);
        box-shadow: var(--bp-shadow-md);
    }
    .bp-kpi-label {
        font-size: 0.72rem;
        font-weight: 700;
        color: var(--bp-muted);
        text-transform: uppercase;
        letter-spacing: 0.09em;
        margin-bottom: 0.45rem;
    }
    .bp-kpi-value {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.72rem;
        font-weight: 600;
        color: var(--bp-navy);
        line-height: 1.2;
    }
    .bp-kpi-accent {
        color: var(--bp-emerald);
    }
    .bp-kpi-sub {
        font-size: 0.78rem;
        color: var(--bp-muted);
        margin-top: 0.35rem;
        line-height: 1.4;
    }

    /* Property Listing Cards */
    .bp-prop-card {
        background: var(--bp-surface);
        border: 1px solid var(--bp-border);
        border-radius: 4px;
        overflow: hidden;
        transition: transform 0.22s ease, box-shadow 0.22s ease, border-color 0.22s ease;
        box-shadow: var(--bp-shadow-sm);
        display: flex;
        flex-direction: column;
        height: 100%;
    }
    .bp-prop-card:hover {
        transform: translateY(-2px);
        box-shadow: var(--bp-shadow-md);
        border-color: var(--bp-border-strong);
    }
    .bp-prop-img-wrap {
        position: relative;
        height: 185px;
        overflow: hidden;
        background: var(--bp-surface-alt);
    }
    .bp-prop-img {
        width: 100%;
        height: 100%;
        object-fit: cover;
        display: block;
    }
    .bp-prop-tag {
        position: absolute;
        top: 10px;
        left: 10px;
        background: rgba(13, 27, 42, 0.86);
        color: #FFFFFF;
        font-size: 0.68rem;
        font-weight: 600;
        padding: 0.24rem 0.55rem;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        border-radius: 2px;
    }
    .bp-prop-illus {
        position: absolute;
        top: 10px;
        right: 10px;
        background: rgba(255, 255, 255, 0.88);
        color: var(--bp-slate);
        font-size: 0.62rem;
        font-weight: 600;
        padding: 0.18rem 0.45rem;
        border-radius: 2px;
        letter-spacing: 0.04em;
    }
    .bp-prop-price {
        position: absolute;
        bottom: 10px;
        left: 10px;
        background: #FFFFFF;
        color: var(--bp-navy);
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.05rem;
        font-weight: 700;
        padding: 0.25rem 0.65rem;
        border-radius: 2px;
        box-shadow: var(--bp-shadow-sm);
    }
    .bp-prop-body {
        padding: 1.1rem 1.15rem;
        display: flex;
        flex-direction: column;
        flex-grow: 1;
    }
    .bp-prop-loc {
        font-size: 0.71rem;
        font-weight: 700;
        color: var(--bp-emerald);
        text-transform: uppercase;
        letter-spacing: 0.07em;
        margin-bottom: 0.25rem;
    }
    .bp-prop-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.1rem;
        font-weight: 600;
        color: var(--bp-navy);
        line-height: 1.3;
        margin-bottom: 0.65rem;
    }
    .bp-prop-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.85rem;
        font-size: 0.79rem;
        color: var(--bp-muted);
        padding: 0.55rem 0;
        border-top: 1px solid #EFECE4;
        border-bottom: 1px solid #EFECE4;
        margin-bottom: 0.75rem;
    }
    .bp-prop-footer {
        display: flex;
        justify-content: space-between;
        align-items: center;
        font-size: 0.78rem;
        color: var(--bp-slate);
        margin-top: auto;
    }

    /* Feature / Workflow Steps */
    .bp-step-card {
        background: var(--bp-surface);
        border: 1px solid var(--bp-border);
        border-top: 2px solid var(--bp-navy);
        border-radius: 2px;
        padding: 1.4rem 1.3rem;
        height: 100%;
    }
    .bp-step-num {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.4rem;
        font-weight: 600;
        color: var(--bp-gold);
        margin-bottom: 0.55rem;
    }
    .bp-step-title {
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 1.08rem;
        font-weight: 600;
        color: var(--bp-navy);
        margin-bottom: 0.45rem;
    }
    .bp-step-desc {
        font-size: 0.85rem;
        color: var(--bp-muted);
        line-height: 1.58;
    }

    /* Decision Banners */
    .bp-decision-banner {
        padding: 1.35rem 1.7rem;
        border-radius: 4px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 1.25rem;
        flex-wrap: wrap;
        margin-bottom: 1.4rem;
    }
    .bp-decision-buy {
        background: var(--bp-emerald-soft);
        border: 1px solid #B7D6CE;
        border-left: 4px solid var(--bp-emerald);
        color: #0B4A41;
    }
    .bp-decision-hold {
        background: var(--bp-amber-soft);
        border: 1px solid #EBD7A0;
        border-left: 4px solid var(--bp-amber);
        color: #6B4700;
    }
    .bp-decision-avoid {
        background: var(--bp-crimson-soft);
        border: 1px solid #E6BDBD;
        border-left: 4px solid var(--bp-crimson);
        color: #7A1F20;
    }
    .bp-decision-pill {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 2px;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.06em;
    }

    /* Editorial Search Panel */
    .bp-panel {
        background: var(--bp-surface);
        border: 1px solid var(--bp-border);
        border-radius: 4px;
        padding: 1.4rem 1.5rem 0.9rem 1.5rem;
        box-shadow: var(--bp-shadow-sm);
        margin-bottom: 1.5rem;
    }

    /* Footer */
    .bp-footer {
        margin-top: 3.5rem;
        padding: 2.25rem 0 1.2rem 0;
        border-top: 1px solid var(--bp-border-strong);
    }
    .bp-footer-grid {
        display: grid;
        grid-template-columns: 2fr 1fr 1fr 1fr;
        gap: 2rem;
        margin-bottom: 1.75rem;
    }
    .bp-footer-heading {
        font-size: 0.72rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.14em;
        color: var(--bp-navy);
        margin-bottom: 0.75rem;
    }
    .bp-footer-text {
        font-size: 0.83rem;
        color: var(--bp-muted);
        line-height: 1.65;
    }
    .bp-footer-bottom {
        border-top: 1px solid var(--bp-border);
        padding-top: 1rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        font-size: 0.77rem;
        color: #475569;
    }

    /* Responsive Breakpoints (Laptop, Tablet, Mobile) */
    @media (max-width: 1024px) {
        .block-container { padding-left: 1.25rem !important; padding-right: 1.25rem !important; }
        .bp-hero-content { padding: 2.2rem 2rem; }
        .bp-hero-title { font-size: 2.35rem !important; }
        .bp-footer-grid { grid-template-columns: 1fr 1fr; }
    }
    @media (max-width: 768px) {
        .block-container { padding-left: 0.85rem !important; padding-right: 0.85rem !important; }
        .bp-hero { min-height: 320px; }
        .bp-hero-content { padding: 1.65rem 1.35rem; }
        .bp-hero-title { font-size: 1.85rem !important; }
        .bp-hero-subtitle { font-size: 0.92rem; }
        .bp-hero-stats { gap: 1.25rem; }
        .bp-hero-stat-val { font-size: 1.25rem; }
        .bp-section-title { font-size: 1.5rem !important; }
        .bp-footer-grid { grid-template-columns: 1fr; gap: 1.25rem; }
        .bp-decision-banner { padding: 1rem 1.1rem; }
    }
</style>
"""
