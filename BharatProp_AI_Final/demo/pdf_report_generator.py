"""
pdf_report_generator.py  -  Clean PDF Property Valuation & Investment Report Generator

Generates a formal, printable PDF document without external C/binary dependencies
using pure Python standard library / pypdf primitives.
"""

import io
from datetime import datetime
from typing import Dict, Any


def generate_property_pdf_bytes(
    property_dict: Dict[str, Any],
    prediction_dict: Dict[str, Any],
    risk_dict: Dict[str, Any],
    trend_dict: Dict[str, Any],
    decision_dict: Dict[str, Any]
) -> bytes:
    """
    Generate a well-formatted PDF report as bytes for download in Streamlit.
    Constructs a standard PDF stream (cross-platform, zero network/binary dependencies).
    """
    now_str = datetime.now().strftime("%d-%b-%Y %H:%M")
    
    city = property_dict.get("city", "N/A")
    location = property_dict.get("location", "N/A")
    area = property_dict.get("area_sqft", 0)
    bhk = property_dict.get("bedrooms", 0)
    ptype = property_dict.get("property_type", "Apartment")
    furnish = property_dict.get("furnishing", "N/A")
    rera = property_dict.get("rera_registered", "N/A")
    pstatus = property_dict.get("Property_status", "N/A")
    
    pred_price = prediction_dict.get("formatted_price", "N/A").replace("₹", "Rs.")
    ppsqft = prediction_dict.get("price_per_sqft", 0)
    
    risk_score = risk_dict.get("risk_score", 0)
    risk_cat = risk_dict.get("risk_category", "N/A")
    
    rec = decision_dict.get("recommendation", "HOLD")
    rationale = decision_dict.get("rationale", "").replace("₹", "Rs.")
    
    cagr = trend_dict.get("annual_cagr_pct", 0)
    trend_prof = trend_dict.get("trend_profile", "Moderate Urban Growth")
    
    projections = trend_dict.get("projections", [])
    p1_str = projections[0]["formatted_base"].replace("₹", "Rs.") if len(projections) > 0 else "N/A"
    p2_str = projections[1]["formatted_base"].replace("₹", "Rs.") if len(projections) > 1 else "N/A"
    p3_str = projections[2]["formatted_base"].replace("₹", "Rs.") if len(projections) > 2 else "N/A"

    # PDF Stream Builder
    # Standard PostScript Type 1 font (Helvetica, Helvetica-Bold)
    text_lines = []
    
    # We build PostScript operations for a single portrait letter page (612 x 792 pt)
    ops = []
    
    # Header Banner (Navy blue rectangle)
    ops.append("0.12 0.23 0.54 rg")  # Fill color RGB (1E, 3A, 8A)
    ops.append("36 720 540 45 re f")
    
    # Title Text (White)
    ops.append("1 1 1 rg")
    ops.append("BT /F2 18 Tf 50 735 Td (REAL ESTATE DECISION ANALYZER REPORT) Tj ET")
    ops.append("BT /F1 9 Tf 50 725 Td (Predictive Valuation & Investment Risk Assessment) Tj ET")
    
    # Metadata line
    ops.append("0.3 0.3 0.3 rg")
    ops.append(f"BT /F1 9 Tf 400 700 Td (Report Date: {now_str}) Tj ET")
    
    # Section 1: Executive Summary
    ops.append("0.12 0.23 0.54 rg")
    ops.append("BT /F2 13 Tf 36 695 Td (1. EXECUTIVE VALUATION & DECISION) Tj ET")
    ops.append("0.8 0.8 0.8 RG 1 w 36 690 m 576 690 l S") # Divider
    
    # Box for Decision
    if rec == "BUY":
        ops.append("0.87 0.97 0.93 rg") # Soft Green
        ops.append("36 620 540 60 re f")
        ops.append("0.01 0.33 0.25 rg")
    elif rec == "AVOID":
        ops.append("0.99 0.91 0.91 rg") # Soft Red
        ops.append("36 620 540 60 re f")
        ops.append("0.61 0.11 0.11 rg")
    else:
        ops.append("0.99 0.94 0.54 rg") # Soft Yellow
        ops.append("36 620 540 60 re f")
        ops.append("0.44 0.25 0.07 rg")
        
    ops.append(f"BT /F2 14 Tf 50 660 Td (RECOMMENDATION: {rec}) Tj ET")
    ops.append(f"BT /F2 14 Tf 270 660 Td (PREDICTED PRICE: {pred_price}) Tj ET")
    ops.append(f"BT /F1 10 Tf 50 642 Td (Rate: Rs {ppsqft:,.0f} / sq.ft   |   Risk Score: {risk_score}/100 [{risk_cat}]) Tj ET")
    ops.append(f"BT /F1 9 Tf 50 628 Td (Strategic Rationale: {rationale[:80]}) Tj ET")
    
    # Section 2: Property Specifications
    ops.append("0.12 0.23 0.54 rg")
    ops.append("BT /F2 13 Tf 36 595 Td (2. PROPERTY SPECIFICATIONS) Tj ET")
    ops.append("0.8 0.8 0.8 RG 1 w 36 590 m 576 590 l S")
    
    ops.append("0 0 0 rg")
    specs_col1 = [
        f"City: {city}",
        f"Locality: {location}",
        f"Property Type: {ptype}",
        f"Built-up Area: {area:,.0f} Sq.Ft"
    ]
    specs_col2 = [
        f"Bedrooms (BHK): {bhk}",
        f"Furnishing: {furnish}",
        f"RERA Registered: {rera}",
        f"Status: {pstatus}"
    ]
    
    y = 572
    for item in specs_col1:
        ops.append(f"BT /F1 10 Tf 50 {y} Td ({item}) Tj ET")
        y -= 16
        
    y = 572
    for item in specs_col2:
        ops.append(f"BT /F1 10 Tf 320 {y} Td ({item}) Tj ET")
        y -= 16
        
    # Section 3: Risk Governance Breakdown
    ops.append("0.12 0.23 0.54 rg")
    ops.append("BT /F2 13 Tf 36 490 Td (3. INVESTMENT RISK GOVERNANCE BREAKDOWN) Tj ET")
    ops.append("0.8 0.8 0.8 RG 1 w 36 485 m 576 485 l S")
    
    factors = risk_dict.get("factor_breakdown", [])
    y = 465
    ops.append("0.2 0.2 0.2 rg")
    ops.append("BT /F2 9 Tf 50 472 Td (Evaluation Dimension) Tj ET")
    ops.append("BT /F2 9 Tf 320 472 Td (Assigned Points) Tj ET")
    ops.append("BT /F2 9 Tf 440 472 Td (Risk Impact Tier) Tj ET")
    ops.append("0.85 0.85 0.85 RG 0.5 w 50 467 m 550 467 l S")
    
    for f in factors:
        ops.append(f"BT /F1 9 Tf 50 {y} Td ({f['factor']}) Tj ET")
        ops.append(f"BT /F1 9 Tf 320 {y} Td ({f['score']} / {f['max']} pts) Tj ET")
        ops.append(f"BT /F1 9 Tf 440 {y} Td ({f['impact']}) Tj ET")
        y -= 15
        
    # Section 4: 3-Year Appreciation Trajectory
    ops.append("0.12 0.23 0.54 rg")
    ops.append("BT /F2 13 Tf 36 370 Td (4. MULTI-HORIZON APPRECIATION FORECAST) Tj ET")
    ops.append("0.8 0.8 0.8 RG 1 w 36 365 m 576 365 l S")
    
    ops.append("0 0 0 rg")
    ops.append(f"BT /F1 10 Tf 50 348 Td (Micro-Market Profile: {trend_prof}   |   Annual CAGR: {cagr}%) Tj ET")
    ops.append(f"BT /F1 9 Tf 50 330 Td (Year 1 Expected Valuation: {p1_str}) Tj ET")
    ops.append(f"BT /F1 9 Tf 50 315 Td (Year 2 Expected Valuation: {p2_str}) Tj ET")
    ops.append(f"BT /F1 9 Tf 50 300 Td (Year 3 Expected Valuation: {p3_str}) Tj ET")
    
    # Section 5: Governance Disclaimer & Methodology
    ops.append("0.8 0.8 0.8 RG 1 w 36 270 m 576 270 l S")
    ops.append("0.4 0.4 0.4 rg")
    ops.append("BT /F2 8 Tf 50 255 Td (METHODOLOGY & GOVERNANCE DISCLAIMER:) Tj ET")
    ops.append("BT /F1 7.5 Tf 50 242 Td (1. Valuations are generated via trained LightGBM gradient boosting model using 295,549 verified listings.) Tj ET")
    ops.append("BT /F1 7.5 Tf 50 232 Td (2. Future projections are statistical estimations based on locality demand benchmarks, not guaranteed financial returns.) Tj ET")
    ops.append("BT /F1 7.5 Tf 50 222 Td (3. Risk assessments consider empirical variance and statutory RERA verification; independent title search is advised.) Tj ET")
    
    # Footer
    ops.append("0.85 0.85 0.85 RG 0.5 w 36 50 m 576 50 l S")
    ops.append("0.5 0.5 0.5 rg")
    ops.append("BT /F1 8 Tf 50 38 Td (Real Estate Decision Analyzer | LightGBM Predictive Analytics | Autonomous AI Decision Support) Tj ET")
    ops.append("BT /F1 8 Tf 500 38 Td (Page 1 of 1) Tj ET")
    
    content_stream = "\n".join(ops).encode("latin1")
    stream_len = len(content_stream)
    
    # Assemble standard PDF Structure
    objects = []
    
    # Obj 1: Catalog
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    # Obj 2: Pages
    objects.append(b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>")
    # Obj 3: Page
    objects.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R /F2 6 0 R >> >> >>")
    # Obj 4: Contents Stream
    objects.append(f"<< /Length {stream_len} >>\nstream\n".encode("latin1") + content_stream + b"\nendstream")
    # Obj 5: Font F1 (Helvetica)
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    # Obj 6: Font F2 (Helvetica-Bold)
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold >>")
    
    # Write PDF
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    
    xref_offsets = []
    for i, obj in enumerate(objects, 1):
        xref_offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode("latin1"))
        out.write(obj)
        out.write(b"\nendobj\n")
        
    startxref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("latin1"))
    for offset in xref_offsets:
        out.write(f"{offset:010d} 00000 n \n".encode("latin1"))
        
    out.write(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{startxref}\n%%EOF".encode("latin1"))
    
    return out.getvalue()
