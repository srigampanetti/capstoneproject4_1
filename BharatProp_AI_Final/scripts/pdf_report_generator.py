"""
pdf_report_generator.py  -  Robust PDF Property Valuation & Decision Support Report Generator

Generates a formal, printable 1-page PDF document with zero external binary dependencies.
Handles Unicode sanitization, PDF literal string escaping, dynamic text wrapping,
missing/empty sections, and honest model/limitation disclosures.
"""

import io
import textwrap
from datetime import datetime
from typing import Dict, Any, List


_UNICODE_REPLACEMENTS = {
    "\u20b9": "Rs. ",
    "\u2013": "-",
    "\u2014": "-",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2022": "*",
    "\u2026": "...",
    "\u00b1": "+/-",
    "\u2264": "<=",
    "\u2265": ">=",
    "\u2192": "->",
    "\u221a": "sqrt",
    "\u00d7": "x",
    "\u00b2": "^2",
    "\u00a0": " ",
}


def sanitize_pdf_text(value: Any) -> str:
    """
    Convert any value to a safe ASCII/latin-1 string for PDF Type-1 Helvetica fonts,
    replacing unsupported Unicode characters and escaping PDF string delimiters.
    """
    if value is None:
        text = "N/A"
    else:
        text = str(value)

    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)

    # Collapse control chars / newlines to single spaces
    text = " ".join(text.replace("\r", " ").replace("\n", " ").replace("\t", " ").split())

    # Guarantee latin-1 encodability (replace any remaining unsupported glyphs with '?')
    text = text.encode("latin-1", errors="replace").decode("latin-1")

    # Escape PDF literal string special characters (order matters: backslash first!)
    text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    return text


def _wrap_raw_text(value: Any, width: int = 92) -> List[str]:
    """Wrap raw text cleanly BEFORE PDF escaping so line widths match visual text."""
    if value is None:
        return ["N/A"]
    text = str(value)
    for src, dst in _UNICODE_REPLACEMENTS.items():
        text = text.replace(src, dst)
    text = " ".join(text.replace("\r", " ").replace("\n", " ").replace("\t", " ").split())
    if not text:
        return ["N/A"]
    return textwrap.wrap(text, width=width, break_long_words=True, break_on_hyphens=True) or ["N/A"]


def _format_num(value: Any, fmt: str = ",.0f", fallback: str = "N/A") -> str:
    try:
        return format(float(value), fmt)
    except (TypeError, ValueError):
        return fallback


def generate_property_pdf_bytes(
    property_dict: Dict[str, Any],
    prediction_dict: Dict[str, Any],
    risk_dict: Dict[str, Any],
    trend_dict: Dict[str, Any],
    decision_dict: Dict[str, Any],
) -> bytes:
    """
    Generate a well-formatted, printable PDF report as bytes for download in Streamlit.
    Constructs a standard PDF 1.4 stream with dynamic vertical layout so wrapped lines
    never overlap or truncate.
    """
    property_dict = property_dict or {}
    prediction_dict = prediction_dict or {}
    risk_dict = risk_dict or {}
    trend_dict = trend_dict or {}
    decision_dict = decision_dict or {}

    now_str = datetime.now().strftime("%d-%b-%Y %H:%M")

    city = sanitize_pdf_text(property_dict.get("city", "N/A"))
    location = sanitize_pdf_text(property_dict.get("location", "N/A"))
    area = _format_num(property_dict.get("area_sqft"), ",.0f")
    bhk = sanitize_pdf_text(property_dict.get("bedrooms", "N/A"))
    ptype = sanitize_pdf_text(property_dict.get("property_type", "N/A"))
    furnish = sanitize_pdf_text(property_dict.get("furnishing", "Unknown"))
    rera = sanitize_pdf_text(property_dict.get("rera_registered", "Unknown"))
    pstatus = sanitize_pdf_text(property_dict.get("Property_status", "Unknown"))
    bstatus = sanitize_pdf_text(property_dict.get("Property_building_status", "Unknown"))
    rtm = sanitize_pdf_text(property_dict.get("ready_to_move", "Unknown"))

    pred_price = sanitize_pdf_text(prediction_dict.get("formatted_price", "N/A"))
    ppsqft_str = _format_num(prediction_dict.get("price_per_sqft"), ",.0f")
    loc_bench = prediction_dict.get("locality_median_ppsqft")
    city_bench = prediction_dict.get("city_median_ppsqft")
    loc_bench_str = f"Rs. {_format_num(loc_bench, ',.0f')}/sq.ft" if loc_bench is not None else "N/A"
    city_bench_str = f"Rs. {_format_num(city_bench, ',.0f')}/sq.ft" if city_bench is not None else "N/A"

    risk_score = sanitize_pdf_text(risk_dict.get("risk_score", "N/A"))
    risk_cat = sanitize_pdf_text(risk_dict.get("risk_category", "N/A"))

    rec = str(decision_dict.get("recommendation", "HOLD")).upper()
    rec_safe = sanitize_pdf_text(rec)
    ratio = decision_dict.get("valuation_gap_ratio")
    pct_vs = decision_dict.get("valuation_vs_locality_pct")
    if ratio is not None and pct_vs is not None:
        ratio_str = f"{float(ratio):.2f}x ({float(pct_vs):+.1f}% vs benchmark)"
    else:
        ratio_str = "Benchmark unavailable"
    ratio_safe = sanitize_pdf_text(ratio_str)

    rationale_lines = _wrap_raw_text(
        f"Rationale: {decision_dict.get('rationale', 'No rationale provided.')}",
        width=92,
    )[:4]

    cagr = sanitize_pdf_text(trend_dict.get("annual_cagr_pct", "N/A"))
    trend_prof = sanitize_pdf_text(trend_dict.get("trend_profile", "Illustrative Assumption"))
    projections = trend_dict.get("projections", [])
    if not isinstance(projections, list):
        projections = []

    coord_info = prediction_dict.get("coordinates_used", {}) or {}
    coord_note_lines = _wrap_raw_text(coord_info.get("coordinate_note", ""), width=98)[:2] if coord_info.get("coordinate_note") else []

    ops: List[str] = []

    # Header Banner (Deep Navy #0F2942)
    ops.append("0.059 0.161 0.259 rg")
    ops.append("36 720 540 48 re f")

    # Title Text (White)
    ops.append("1 1 1 rg")
    ops.append("BT /F2 17 Tf 50 744 Td (BharatProp AI - Valuation & Decision Support Report) Tj ET")
    ops.append("BT /F1 9 Tf 50 730 Td (Advertised Listing-Price Estimate | Heuristic Risk Screening | Illustrative Scenarios) Tj ET")

    # Date line
    ops.append("0.35 0.35 0.35 rg")
    ops.append(f"BT /F1 8.5 Tf 415 706 Td (Generated: {sanitize_pdf_text(now_str)}) Tj ET")

    y = 696

    # Section 1: Executive Summary
    ops.append("0.059 0.161 0.259 rg")
    ops.append(f"BT /F2 12 Tf 36 {y} Td (1. EXECUTIVE VALUATION & DECISION SUMMARY) Tj ET")
    y -= 6
    ops.append(f"0.82 0.85 0.88 RG 1 w 36 {y} m 576 {y} l S")
    y -= 10

    box_height = 54 + (len(rationale_lines) * 12)
    box_bottom = y - box_height
    if rec == "BUY":
        ops.append("0.92 0.99 0.96 rg")
        ops.append(f"36 {box_bottom} 540 {box_height} re f")
        ops.append("0.02 0.37 0.27 rg")
    elif rec == "AVOID":
        ops.append("0.99 0.93 0.93 rg")
        ops.append(f"36 {box_bottom} 540 {box_height} re f")
        ops.append("0.60 0.11 0.11 rg")
    else:
        ops.append("1.00 0.98 0.91 rg")
        ops.append(f"36 {box_bottom} 540 {box_height} re f")
        ops.append("0.57 0.25 0.05 rg")

    ops.append(f"BT /F2 13 Tf 50 {y - 20} Td (RECOMMENDATION: {rec_safe}) Tj ET")
    ops.append(f"BT /F2 13 Tf 285 {y - 20} Td (EST. PRICE: {pred_price}) Tj ET")
    ops.append(f"BT /F1 9 Tf 50 {y - 36} Td (Unit Rate: Rs. {ppsqft_str}/sq.ft  |  Risk Score: {risk_score}/100 [{risk_cat}]  |  {ratio_safe}) Tj ET")

    ry = y - 52
    for rline in rationale_lines:
        ops.append(f"BT /F1 8.5 Tf 50 {ry} Td ({sanitize_pdf_text(rline)}) Tj ET")
        ry -= 12

    y = box_bottom - 20

    # Section 2: Property Specifications & Market Benchmarks
    ops.append("0.059 0.161 0.259 rg")
    ops.append(f"BT /F2 12 Tf 36 {y} Td (2. PROPERTY SPECIFICATIONS & BENCHMARKS) Tj ET")
    y -= 6
    ops.append(f"0.82 0.85 0.88 RG 1 w 36 {y} m 576 {y} l S")
    y -= 16

    ops.append("0.1 0.1 0.1 rg")
    specs_col1 = [
        f"City: {city}",
        f"Locality: {location}",
        f"Property Type: {ptype}",
        f"Area: {area} sq.ft",
        f"Locality Median: {sanitize_pdf_text(loc_bench_str)}",
    ]
    specs_col2 = [
        f"Bedrooms (BHK): {bhk}",
        f"Furnishing: {furnish}",
        f"RERA Status: {rera}",
        f"Completion / Building: {pstatus} / {bstatus}",
        f"City Median: {sanitize_pdf_text(city_bench_str)}  |  RTM: {rtm}",
    ]

    sy = y
    for item in specs_col1:
        ops.append(f"BT /F1 9 Tf 50 {sy} Td ({item}) Tj ET")
        sy -= 14
    sy = y
    for item in specs_col2:
        ops.append(f"BT /F1 9 Tf 295 {sy} Td ({item}) Tj ET")
        sy -= 14
    y -= (max(len(specs_col1), len(specs_col2)) * 14) + 12

    if coord_note_lines:
        ops.append("0.35 0.35 0.35 rg")
        for cl in coord_note_lines:
            ops.append(f"BT /F1 8 Tf 50 {y} Td (Location Note: {sanitize_pdf_text(cl)}) Tj ET")
            y -= 11
        y -= 8

    # Section 3: Heuristic Risk Screening Breakdown
    ops.append("0.059 0.161 0.259 rg")
    ops.append(f"BT /F2 12 Tf 36 {y} Td (3. HEURISTIC RISK SCREENING BREAKDOWN) Tj ET")
    y -= 6
    ops.append(f"0.82 0.85 0.88 RG 1 w 36 {y} m 576 {y} l S")
    y -= 15

    ops.append("0.2 0.2 0.2 rg")
    ops.append(f"BT /F2 8.5 Tf 50 {y} Td (Evaluation Dimension) Tj ET")
    ops.append(f"BT /F2 8.5 Tf 315 {y} Td (Score / Max) Tj ET")
    ops.append(f"BT /F2 8.5 Tf 430 {y} Td (Impact Tier) Tj ET")
    y -= 4
    ops.append(f"0.86 0.86 0.86 RG 0.5 w 50 {y} m 550 {y} l S")
    y -= 13

    raw_factors = risk_dict.get("factor_breakdown", [])
    rendered_factors = 0
    if isinstance(raw_factors, list):
        for f in raw_factors:
            if isinstance(f, dict):
                fname = sanitize_pdf_text(f.get("factor", "Unknown Factor"))
                fscore = sanitize_pdf_text(f.get("score", "N/A"))
                fmax = sanitize_pdf_text(f.get("max", "N/A"))
                fimp = sanitize_pdf_text(f.get("impact", "N/A"))
                ops.append(f"BT /F1 8.5 Tf 50 {y} Td ({fname}) Tj ET")
                ops.append(f"BT /F1 8.5 Tf 315 {y} Td ({fscore} / {fmax} pts) Tj ET")
                ops.append(f"BT /F1 8.5 Tf 430 {y} Td ({fimp}) Tj ET")
                y -= 13
                rendered_factors += 1
    if rendered_factors == 0:
        ops.append(f"BT /F1 8.5 Tf 50 {y} Td (Risk factor breakdown unavailable for this input.) Tj ET")
        y -= 13

    y -= 10

    # Section 4: Illustrative Future Value Scenarios
    ops.append("0.059 0.161 0.259 rg")
    ops.append(f"BT /F2 12 Tf 36 {y} Td (4. ILLUSTRATIVE ASSUMPTION-BASED SCENARIOS) Tj ET")
    y -= 6
    ops.append(f"0.82 0.85 0.88 RG 1 w 36 {y} m 576 {y} l S")
    y -= 15

    ops.append("0.1 0.1 0.1 rg")
    ops.append(f"BT /F1 9 Tf 50 {y} Td (Growth Tier: {trend_prof}  |  Assumed Annual Rate: {cagr}% \\(Rule-based tier, not forecast\\)) Tj ET")
    y -= 14

    if projections:
        for p in projections[:3]:
            if not isinstance(p, dict):
                continue
            period = sanitize_pdf_text(p.get("period", f"Year {p.get('year', '?')}"))
            base_s = sanitize_pdf_text(p.get("formatted_base", "N/A"))
            range_s = sanitize_pdf_text(p.get("formatted_range", "N/A"))
            ops.append(f"BT /F1 8.5 Tf 50 {y} Td ({period}: Base {base_s}  |  Dispersion Band: {range_s}) Tj ET")
            y -= 13
    else:
        ops.append(f"BT /F1 8.5 Tf 50 {y} Td (Scenario projections unavailable.) Tj ET")
        y -= 13

    y -= 10

    # Section 5: Methodology & Limitations
    ops.append(f"0.82 0.85 0.88 RG 1 w 36 {y} m 576 {y} l S")
    y -= 13
    ops.append("0.32 0.35 0.39 rg")
    ops.append(f"BT /F2 8 Tf 50 {y} Td (METHODOLOGY, DATA COVERAGE & LIMITATIONS) Tj ET")
    y -= 11

    limitations = [
        "1. Model: Phase 3B LightGBM Tuned (1,980 trees, L1/MAE objective, 1,265 encoded features) trained on",
        "   205,618 deduplicated dev rows (256,984 total cleaned rows across 9 metros / 14 dataset city-labels).",
        "2. Honest leak-free holdout metrics (51,366 untouched test rows, 0 exact/feature overlap):",
        "   MAE Rs. 37.99L | Median AE Rs. 8.21L | RMSE Rs. 164.78L | R^2 0.8880 (raw predictions).",
        "3. Prices are advertised listing estimates, NOT registered or completed transaction prices. Independent",
        "   valuation, legal title search, and physical inspection are required before any purchase.",
        "4. Risk scores (0-100) are heuristic screening indicators, not probabilities of loss or RERA verification.",
        "5. Future scenarios apply assumed annual growth tiers bounded by cross-sectional CV, not forecasts.",
    ]
    for lim in limitations:
        if y < 62:
            break
        ops.append(f"BT /F1 7.2 Tf 50 {y} Td ({sanitize_pdf_text(lim)}) Tj ET")
        y -= 10

    # Footer
    ops.append("0.85 0.85 0.85 RG 0.5 w 36 48 m 576 48 l S")
    ops.append("0.42 0.45 0.49 rg")
    ops.append("BT /F1 7.5 Tf 50 36 Td (BharatProp AI  |  Academic Capstone Decision-Support Prototype  |  No Guaranteed Returns) Tj ET")
    ops.append("BT /F1 7.5 Tf 515 36 Td (Page 1 of 1) Tj ET")

    content_stream = "\n".join(ops).encode("latin-1", errors="replace")
    stream_len = len(content_stream)

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>",
        f"<< /Length {stream_len} >>\nstream\n".encode("latin-1") + content_stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>",
    ]

    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")

    xref_offsets = []
    for i, obj in enumerate(objects, 1):
        xref_offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode("latin-1"))
        out.write(obj)
        out.write(b"\nendobj\n")

    startxref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin-1"))
    for offset in xref_offsets:
        out.write(f"{offset:010d} 00000 n \n".encode("latin-1"))

    out.write(
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{startxref}\n%%EOF".encode("latin-1")
    )
    return out.getvalue()
