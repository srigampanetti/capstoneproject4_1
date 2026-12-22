"""
Real Estate Decision Analyzer - Streamlit Web Application
A comprehensive, end-to-end AI decision support platform powered by LightGBM regression,
transparent investment risk scoring, locality trend forecasting, comparative decision analytics,
batch CSV processing, interactive geospatial mapping, and downloadable PDF reports.
"""

import sys
import io
import json
from pathlib import Path

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

# Add root directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_engines import (
    predict_property_price,
    calculate_risk_score,
    estimate_future_trends,
    evaluate_investment_decision,
    compare_properties,
    get_location_metadata,
    get_locality_intelligence,
    format_currency
)
from scripts.pdf_report_generator import generate_property_pdf_bytes
from scripts.batch_prediction_engine import process_property_batch

# ============================================================================
# PAGE CONFIGURATION & STYLING
# ============================================================================
st.set_page_config(
    page_title="Real Estate Decision Analyzer | LightGBM & Analytics",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8FAFC;
        border-radius: 10px;
        padding: 1.2rem;
        border: 1px solid #E2E8F0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
    .badge-buy {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.1rem;
    }
    .badge-hold {
        background-color: #FEF08A;
        color: #713F12;
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.1rem;
    }
    .badge-avoid {
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 4px 12px;
        border-radius: 6px;
        font-weight: 700;
        font-size: 1.1rem;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================================
# DATA CACHING & LOADERS
# ============================================================================
@st.cache_data
def load_meta_and_intel():
    city_to_locs, loc_coords, coord_medians = get_location_metadata()
    intel = get_locality_intelligence()
    return city_to_locs, loc_coords, coord_medians, intel

city_to_locs, loc_coords, coord_medians, intel = load_meta_and_intel()

# Pre-defined choices matching trained model
PROPERTY_TYPES = [
    "Apartment", "Independent Floor", "Independent House", 
    "Independent House/Villa", "Independent/Builder Floor", "Villa", "Apartment Land", "Residential Plot"
]
FURNISHING_OPTS = ["Semi-Furnished", "Unfurnished", "Furnished", "Unknown"]
PROP_STATUS_OPTS = ["Ready to move", "Under Construction", "Unknown"]
BUILDING_STATUS_OPTS = ["ACTIVE", "INACTIVE", "UNVERIFIED", "Unknown"]


# ============================================================================
# SIDEBAR NAVIGATION
# ============================================================================
st.sidebar.image("https://img.icons8.com/isometric/100/apartment.png", width=70)
st.sidebar.title("Decision Analyzer")
st.sidebar.caption("LightGBM Predictive & Decision Platform")

nav_choice = st.sidebar.radio(
    "Navigation Menu",
    [
        "🏠 Executive Overview",
        "🔮 Property Price Predictor",
        "🛡️ Investment Risk Assessment",
        "📈 Price Trends & Growth Forecast",
        "⚖️ Property Comparison & Decision",
        "🗺️ Geospatial Locality Explorer",
        "📁 Batch CSV Property Evaluator",
        "📊 Market Analytics & Insights",
        "🎯 Model Performance & Metrics"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("""
**System Status:**
- **Model:** LightGBM Tuned (3,000 trees)
- **Dataset:** 295,549 properties
- **Locations:** 1,294 active clusters
- **Pipeline:** Leakage-free OneHotEncoding
""")


# ============================================================================
# 1. EXECUTIVE OVERVIEW
# ============================================================================
if nav_choice == "🏠 Executive Overview":
    st.markdown('<div class="main-header">Real Estate Decision Analyzer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Valuation, Risk Governance & Multi-Horizon Decision Support System</div>', unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Cleaned Listings", "295,549", "+100% Validated")
    with col2:
        st.metric("Coverage Metros", f"{len(intel['city_stats'])} Cities", "Pan-India")
    with col3:
        st.metric("Primary Model R²", "0.8855", "LightGBM Tuned")
    with col4:
        st.metric("Mean Absolute Error", "₹ 33.04 Lakh", "-19.45% vs Baseline")
        
    st.markdown("---")
    
    st.subheader("Architectural Flow & Module Ecosystem")
    st.markdown("""
    This platform implements the complete architectural pipeline designed to bridge the gap between raw real-estate listings 
    and actionable investment decisions:
    """)
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.info("### 1. Predictive Valuation\n- LightGBM Gradient Boosting\n- Exact training-pipeline encodings\n- Spatial coordinate interpolation\n- Non-linear feature interactions")
    with c2:
        st.warning("### 2. Risk Governance\n- Prediction uncertainty bounds\n- Locality price volatility (CV)\n- Statutory RERA compliance tracking\n- Construction execution factor")
    with c3:
        st.success("### 3. Decision Support\n- Automated **BUY / HOLD / AVOID**\n- Locality CAGR & 3-year forecasting\n- Micro-market benchmark comparison\n- Side-by-side asset evaluation")
        
    st.markdown("---")
    st.subheader("Top Metros Distribution & Benchmarks")
    city_df = pd.DataFrame([
        {"City": k, "Listings": v["count"], "Median Price (₹ Lakh)": round(v["median_price"] / 100000, 1), "Median Price/SqFt (₹)": round(v["median_price_per_sqft"], 1)}
        for k, v in intel["city_stats"].items() if v["count"] > 100
    ]).sort_values("Listings", ascending=False)
    
    fig = px.bar(
        city_df, x="City", y="Listings", 
        color="Median Price/SqFt (₹)", 
        title="Listing Density & Median Rate per Sqft across Major Metros",
        text_auto=True,
        color_continuous_scale="Viridis"
    )
    fig.update_layout(height=420)
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# 2. PROPERTY PRICE PREDICTOR
# ============================================================================
elif nav_choice == "🔮 Property Price Predictor":
    st.markdown('<div class="main-header">Property Price Predictor</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Estimate market valuation using tuned LightGBM regression with verified spatial features.</div>', unsafe_allow_html=True)
    
    with st.form("prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            cities = sorted(list(city_to_locs.keys()))
            selected_city = st.selectbox("Select City", cities, index=cities.index("Bangalore") if "Bangalore" in cities else 0)
            
            locs_for_city = sorted(city_to_locs.get(selected_city, ["Other"]))
            selected_loc = st.selectbox("Select Locality", locs_for_city, index=0)
            
            area_sqft = st.number_input("Super Built-up Area (Sq.Ft)", min_value=100.0, max_value=25000.0, value=1250.0, step=50.0)
            
        with col2:
            bedrooms = st.selectbox("Bedrooms (BHK)", [1, 2, 3, 4, 5, 6], index=1)
            property_type = st.selectbox("Property Type", PROPERTY_TYPES, index=0)
            furnishing = st.selectbox("Furnishing Status", FURNISHING_OPTS, index=0)
            
        with col3:
            prop_status = st.selectbox("Property Status", PROP_STATUS_OPTS, index=0)
            bldg_status = st.selectbox("Building Status", BUILDING_STATUS_OPTS, index=0)
            c_rtm, c_rera = st.columns(2)
            with c_rtm:
                ready_to_move = st.selectbox("Ready to Move?", ["True", "False"], index=0)
            with c_rera:
                rera_registered = st.selectbox("RERA Registered?", ["True", "False"], index=0)
                
        submit_btn = st.form_submit_button("🚀 Calculate Estimated Value", use_container_width=True)
        
    if submit_btn:
        prop_input = {
            "city": selected_city,
            "location": selected_loc,
            "area_sqft": area_sqft,
            "bedrooms": bedrooms,
            "property_type": property_type,
            "furnishing": furnishing,
            "Property_status": prop_status,
            "Property_building_status": bldg_status,
            "ready_to_move": ready_to_move,
            "rera_registered": rera_registered
        }
        
        with st.spinner("Executing LightGBM inference pipeline..."):
            pred = predict_property_price(prop_input)
            risk = calculate_risk_score(prop_input, pred["predicted_price"])
            trend = estimate_future_trends(selected_city, selected_loc, pred["predicted_price"])
            decision = evaluate_investment_decision(prop_input, pred["predicted_price"], risk)
            
        st.session_state["last_eval"] = {
            "prop": prop_input,
            "pred": pred,
            "risk": risk,
            "trend": trend,
            "decision": decision
        }
        
    if "last_eval" in st.session_state:
        eval_data = st.session_state["last_eval"]
        pred = eval_data["pred"]
        risk = eval_data["risk"]
        trend = eval_data["trend"]
        decision = eval_data["decision"]
        prop_input = eval_data["prop"]
        
        st.markdown("---")
        st.subheader("Valuation Summary")
        
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Predicted Valuation", pred["formatted_price"])
        with c2:
            st.metric("Rate per Sq.Ft", f"₹ {pred['price_per_sqft']:,.0f} / sqft")
        with c3:
            st.metric("Risk Score", f"{risk['risk_score']} / 100", risk["risk_category"])
        with c4:
            rec_tag = decision["recommendation"]
            if rec_tag == "BUY":
                st.markdown(f"**Recommendation**<br><span class='badge-buy'>BUY</span>", unsafe_allow_html=True)
            elif rec_tag == "HOLD":
                st.markdown(f"**Recommendation**<br><span class='badge-hold'>HOLD</span>", unsafe_allow_html=True)
            else:
                st.markdown(f"**Recommendation**<br><span class='badge-avoid'>AVOID</span>", unsafe_allow_html=True)
                
        st.info(f"💡 **Decision Intelligence:** {decision['rationale']}")
        
        # Download PDF Report Button
        pdf_bytes = generate_property_pdf_bytes(prop_input, pred, risk, trend, decision)
        st.download_button(
            label="📄 Download Official Valuation & Risk PDF Report",
            data=pdf_bytes,
            file_name=f"Property_Report_{prop_input['city']}_{prop_input['location']}.pdf",
            mime="application/pdf",
            use_container_width=True
        )
        
        col_l, col_r = st.columns([1, 1])
        with col_l:
            st.markdown("#### 3-Year Appreciation Trajectory")
            trend_df = pd.DataFrame(trend["projections"])
            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(
                x=[2026] + [2026 + p["year"] for p in trend["projections"]],
                y=[pred["predicted_price"]] + [p["base_price"] for p in trend["projections"]],
                mode="lines+markers",
                name="Projected Base",
                line=dict(color="#2563EB", width=3)
            ))
            fig_t.add_trace(go.Scatter(
                x=[2026 + p["year"] for p in trend["projections"]] + [2026 + p["year"] for p in reversed(trend["projections"])],
                y=[p["bull_price"] for p in trend["projections"]] + [p["bear_price"] for p in reversed(trend["projections"])],
                fill="toself",
                fillcolor="rgba(37, 99, 235, 0.15)",
                line=dict(color="rgba(255,255,255,0)"),
                name="Expected Range"
            ))
            fig_t.update_layout(title=f"Expected Appreciation in {prop_input['location']} (CAGR: {trend['annual_cagr_pct']}%)", height=320, margin=dict(l=20, r=20, t=40, b=20))
            st.plotly_chart(fig_t, use_container_width=True)
            
        with col_r:
            st.markdown("#### Risk Factor Breakdown")
            risk_df = pd.DataFrame(risk["factor_breakdown"])
            fig_r = px.bar(
                risk_df, x="score", y="factor", orientation="h",
                text="score", title="Points Contribution to Composite Risk",
                color="score", color_continuous_scale="Reds"
            )
            fig_r.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20), xaxis_title="Risk Points (Lower is Better)")
            st.plotly_chart(fig_r, use_container_width=True)


# ============================================================================
# 3. INVESTMENT RISK ASSESSMENT (Phase 6)
# ============================================================================
elif nav_choice == "🛡️ Investment Risk Assessment":
    st.markdown('<div class="main-header">Investment Risk Scoring Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Multi-dimensional assessment evaluating legal compliance, completion risk, and market volatility.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns([1, 1])
    with col1:
        st.subheader("Configure Asset Parameters")
        c_city = st.selectbox("City", sorted(list(city_to_locs.keys())), index=1)
        c_loc = st.selectbox("Locality", sorted(city_to_locs.get(c_city, ["Other"])))
        c_price = st.number_input("Estimated Property Value (₹)", min_value=500000.0, value=7500000.0, step=500000.0)
        c_rera = st.radio("RERA Registration Status", ["True (Registered)", "False (Not Registered)", "Unknown"], index=0)
        c_status = st.selectbox("Construction Status", ["Ready to move", "Under Construction", "Unknown"])
        c_bldg = st.selectbox("Developer / Building Status", ["ACTIVE", "UNVERIFIED", "INACTIVE"])
        
    rera_norm = "True" if "True" in c_rera else ("False" if "False" in c_rera else "Unknown")
    
    test_prop = {
        "city": c_city,
        "location": c_loc,
        "area_sqft": 1000.0,
        "bedrooms": 2,
        "rera_registered": rera_norm,
        "Property_status": c_status,
        "Property_building_status": c_bldg,
        "ready_to_move": "True" if c_status == "Ready to move" else "False",
        "furnishing": "Semi-Furnished"
    }
    
    risk_res = calculate_risk_score(test_prop, c_price)
    
    with col2:
        st.subheader("Risk Score Gauge")
        fig_gauge = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = risk_res["risk_score"],
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': f"{risk_res['risk_category']}", 'font': {'size': 24, 'color': risk_res['risk_color']}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                'bar': {'color': risk_res['risk_color']},
                'steps': [
                    {'range': [0, 35], 'color': "rgba(40, 167, 69, 0.25)"},
                    {'range': [35, 65], 'color': "rgba(255, 193, 7, 0.25)"},
                    {'range': [65, 100], 'color': "rgba(220, 53, 69, 0.25)"}
                ],
                'threshold': {
                    'line': {'color': "black", 'width': 4},
                    'thickness': 0.75,
                    'value': risk_res["risk_score"]
                }
            }
        ))
        fig_gauge.update_layout(height=350, margin=dict(l=30, r=30, t=40, b=20))
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.info(f"📋 **Risk Governance Analysis:** {risk_res['risk_summary']}")
        
    st.markdown("---")
    st.subheader("Risk Weighting Methodology")
    st.markdown("""
    | Evaluation Dimension | Max Points | Measurement Method |
    |---|---|---|
    | **Prediction Residual Uncertainty** | 25 Pts | Ratio of city-level LightGBM Median Absolute Error to asset value scale |
    | **Locality Price Volatility** | 25 Pts | Coefficient of Variation (CV = std / mean) of empirical listing rates in the micro-market |
    | **RERA & Legal Compliance** | 20 Pts | Statutory registration status (Unregistered projects penalized up to 20 pts) |
    | **Construction & Delivery Risk** | 20 Pts | Completion status, ready-to-move indicators, and active builder registry status |
    | **Liquidity & Spatial Profile** | 10 Pts | Furnishing status, extreme bedroom counts, and secondary market demand depth |
    """)


# ============================================================================
# 4. PRICE TRENDS & GROWTH FORECAST (Phase 5)
# ============================================================================
elif nav_choice == "📈 Price Trends & Growth Forecast":
    st.markdown('<div class="main-header">Future Price Trends & Growth Forecast</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Micro-market appreciation trajectories based on empirical listing dispersion and locality CAGR modeling.</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        t_city = st.selectbox("Select City", sorted(list(city_to_locs.keys())), index=1)
    with col2:
        t_loc = st.selectbox("Select Locality", sorted(city_to_locs.get(t_city, ["Other"])))
        
    t_val = st.number_input("Current Property Valuation (₹ Lakh)", min_value=10.0, max_value=2000.0, value=85.0, step=5.0) * 100000
    
    trend_out = estimate_future_trends(t_city, t_loc, t_val, years=3)
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Annual Compound Growth (CAGR)", f"{trend_out['annual_cagr_pct']} %")
    with c2:
        st.metric("Micro-market Profile", trend_out["trend_profile"])
    with c3:
        st.metric("Locality Evidence Density", f"{trend_out['sample_size']} Listings", trend_out["confidence_level"])
        
    st.markdown("---")
    
    col_plot, col_tbl = st.columns([1.2, 1])
    with col_plot:
        st.subheader("Appreciation Forecast Curve")
        proj_data = trend_out["projections"]
        years_x = [2026] + [2026 + p["year"] for p in proj_data]
        base_y = [t_val] + [p["base_price"] for p in proj_data]
        bull_y = [t_val] + [p["bull_price"] for p in proj_data]
        bear_y = [t_val] + [p["bear_price"] for p in proj_data]
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=years_x, y=base_y, mode="lines+markers", name="Expected Base Case", line=dict(color="#10B981", width=3)))
        fig.add_trace(go.Scatter(x=years_x, y=bull_y, mode="lines", name="Bull Case (+Spread)", line=dict(color="#3B82F6", dash="dot")))
        fig.add_trace(go.Scatter(x=years_x, y=bear_y, mode="lines", name="Bear Case (-Spread)", line=dict(color="#F59E0B", dash="dot")))
        fig.update_layout(height=380, yaxis_title="Asset Value (₹)", xaxis_title="Horizon Year", margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)
        
    with col_tbl:
        st.subheader("Detailed Projections")
        p_table = []
        for p in proj_data:
            p_table.append({
                "Horizon": p["period"],
                "Expected Value": p["formatted_base"],
                "Variance Band": p["formatted_range"],
                "Appreciation (%)": f"+{p['projected_growth_pct']}%"
            })
        st.dataframe(pd.DataFrame(p_table), use_container_width=True, hide_index=True)
        st.caption("ℹ️ *Disclaimer: Projections represent bounded statistical estimation derived from empirical locality price dispersion and urban infrastructure benchmarks.*")


# ============================================================================
# 5. PROPERTY COMPARISON & DECISION SUPPORT (Phase 8)
# ============================================================================
elif nav_choice == "⚖️ Property Comparison & Decision":
    st.markdown('<div class="main-header">Property Comparison & Decision Engine</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Evaluate side-by-side asset options with rigorous BUY / HOLD / AVOID decision logic.</div>', unsafe_allow_html=True)
    
    st.markdown("Compare up to 3 candidate properties simultaneously to determine optimal capital allocation:")
    
    comp_cols = st.columns(3)
    properties_to_compare = []
    
    for i, col in enumerate(comp_cols, 1):
        with col:
            st.subheader(f"Asset Option #{i}")
            p_city = st.selectbox(f"City (Option {i})", sorted(list(city_to_locs.keys())), index=(i-1)%len(city_to_locs), key=f"c_city_{i}")
            p_loc = st.selectbox(f"Locality (Option {i})", sorted(city_to_locs.get(p_city, ["Other"])), key=f"c_loc_{i}")
            p_area = st.number_input(f"Area (Sq.Ft) #{i}", min_value=400.0, max_value=15000.0, value=1000.0 + (i-1)*250.0, step=50.0, key=f"c_area_{i}")
            p_bhk = st.selectbox(f"Bedrooms #{i}", [1, 2, 3, 4], index=min(i, 3), key=f"c_bhk_{i}")
            p_rera = st.selectbox(f"RERA Registered? #{i}", ["True", "False"], index=0 if i <= 2 else 1, key=f"c_rera_{i}")
            p_status = st.selectbox(f"Status #{i}", ["Ready to move", "Under Construction"], index=0 if i == 1 else 1, key=f"c_stat_{i}")
            
            properties_to_compare.append({
                "city": p_city,
                "location": p_loc,
                "area_sqft": p_area,
                "bedrooms": p_bhk,
                "property_type": "Apartment",
                "furnishing": "Semi-Furnished",
                "Property_status": p_status,
                "Property_building_status": "ACTIVE",
                "ready_to_move": "True" if p_status == "Ready to move" else "False",
                "rera_registered": p_rera
            })
            
    if st.button("⚖️ Run Comparative Valuation & Decision Analysis", use_container_width=True):
        comparison_results = compare_properties(properties_to_compare)
        st.markdown("---")
        st.subheader("Decision Support Scorecard")
        
        card_cols = st.columns(3)
        for idx, (res, c_col) in enumerate(zip(comparison_results, card_cols), 1):
            with c_col:
                rec = res["decision"]["recommendation"]
                badge_class = "badge-buy" if rec == "BUY" else ("badge-hold" if rec == "HOLD" else "badge-avoid")
                
                st.markdown(f"""
                <div class="metric-card">
                    <h4>Option #{idx}: {res['property']['location']}</h4>
                    <span class="{badge_class}">{rec}</span>
                    <hr style="margin: 0.8rem 0;">
                    <p><strong>Predicted Price:</strong> {res['prediction']['formatted_price']}</p>
                    <p><strong>Rate / Sq.Ft:</strong> ₹ {res['prediction']['price_per_sqft']:,.0f}</p>
                    <p><strong>Locality Median:</strong> ₹ {res['decision']['locality_median_price_per_sqft']:,.0f}/sqft</p>
                    <p><strong>Valuation Premium:</strong> {res['decision']['valuation_vs_locality_pct']:+.1f}%</p>
                    <p><strong>Risk Score:</strong> {res['risk']['risk_score']}/100 ({res['risk']['risk_category']})</p>
                    <p><strong>3-Yr Growth:</strong> +{res['trend']['projections'][-1]['projected_growth_pct']}%</p>
                    <p style="font-size: 0.9rem; color: #4B5563;"><em>{res['decision']['rationale']}</em></p>
                </div>
                """, unsafe_allow_html=True)


# ============================================================================
# 6. GEOSPATIAL LOCALITY EXPLORER (Phase 6 Map Feature)
# ============================================================================
elif nav_choice == "🗺️ Geospatial Locality Explorer":
    st.markdown('<div class="main-header">Geospatial Locality Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Interactive geospatial map displaying median price per sqft across verified micro-market clusters.</div>', unsafe_allow_html=True)
    
    map_city = st.selectbox("Select Metro Region to Map", sorted(list(city_to_locs.keys())), index=1)
    
    # Build coordinates dataframe for the selected city
    map_records = []
    for loc in city_to_locs.get(map_city, []):
        coords = loc_coords.get(loc)
        lat, lon = None, None
        if isinstance(coords, dict):
            lat, lon = coords.get("lat"), coords.get("lon")
        elif isinstance(coords, (list, tuple)) and len(coords) >= 2:
            lat, lon = coords[0], coords[1]
            
        key = f"{map_city}::{loc}"
        loc_stat = intel["locality_stats"].get(key, {})
        
        if lat is not None and lon is not None and not np.isnan(lat) and not np.isnan(lon):
            map_records.append({
                "locality": loc,
                "lat": float(lat),
                "lon": float(lon),
                "median_price_sqft": loc_stat.get("median_price_per_sqft", intel["city_stats"].get(map_city, {}).get("median_price_per_sqft", 8000)),
                "listings": loc_stat.get("sample_count", 1),
                "volatility": loc_stat.get("volatility_tier", "Moderate"),
                "cagr": f"{loc_stat.get('estimated_annual_cagr', 0.07)*100:.1f}%"
            })
            
    map_df = pd.DataFrame(map_records)
    
    if len(map_df) > 0:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Mapped Micro-Markets", f"{len(map_df)} Locations")
        with c2:
            st.metric("City Median Rate", f"₹ {intel['city_stats'][map_city]['median_price_per_sqft']:,.0f} / sqft")
        with c3:
            st.metric("Active Listings Sample", f"{map_df['listings'].sum():,} Properties")
            
        fig_map = px.scatter_mapbox(
            map_df,
            lat="lat",
            lon="lon",
            hover_name="locality",
            hover_data={
                "median_price_sqft": ":,.0f",
                "listings": True,
                "volatility": True,
                "cagr": True,
                "lat": False,
                "lon": False
            },
            color="median_price_sqft",
            size="listings",
            size_max=22,
            zoom=10,
            mapbox_style="carto-positron",
            color_continuous_scale="Turbo",
            title=f"Micro-Market Valuation Clusters in {map_city}"
        )
        fig_map.update_layout(height=550, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_map, use_container_width=True)
    else:
        st.warning(f"No spatial coordinates available for {map_city}.")


# ============================================================================
# 7. BATCH CSV PROPERTY EVALUATOR (Phase 6 Batch Import Feature)
# ============================================================================
elif nav_choice == "📁 Batch CSV Property Evaluator":
    st.markdown('<div class="main-header">Batch CSV Property Evaluator</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload a CSV portfolio of property listings for bulk LightGBM valuation, risk scoring, and decision classification.</div>', unsafe_allow_html=True)
    
    st.markdown("""
    **CSV Formatting Guidelines:**
    - Mandatory columns: `city`, `location`, `area_sqft`, `bedrooms`
    - Optional columns: `property_type`, `furnishing`, `Property_status`, `Property_building_status`, `ready_to_move`, `rera_registered`
    """)
    
    # Sample CSV Download Template
    sample_df = pd.DataFrame([
        {"city": "Bangalore", "location": "Whitefield", "area_sqft": 1350, "bedrooms": 3, "property_type": "Apartment", "furnishing": "Semi-Furnished", "Property_status": "Ready to move", "ready_to_move": "True", "rera_registered": "True"},
        {"city": "Mumbai", "location": "Andheri West", "area_sqft": 850, "bedrooms": 2, "property_type": "Apartment", "furnishing": "Furnished", "Property_status": "Ready to move", "ready_to_move": "True", "rera_registered": "True"},
        {"city": "Delhi", "location": "Dwarka Mor", "area_sqft": 750, "bedrooms": 2, "property_type": "Independent Floor", "furnishing": "Unfurnished", "Property_status": "Under Construction", "ready_to_move": "False", "rera_registered": "False"}
    ])
    st.download_button(
        "📥 Download Sample CSV Template",
        sample_df.to_csv(index=False),
        "sample_real_estate_portfolio.csv",
        "text/csv"
    )
    
    uploaded_file = st.file_uploader("Upload Property Portfolio CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            input_df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(input_df)} property records. Running bulk ML evaluation...")
            
            with st.spinner("Executing LightGBM model and analytics across portfolio..."):
                enriched_df, summary = process_property_batch(input_df)
                
            st.success("Batch evaluation completed successfully!")
            
            s1, s2, s3, s4 = st.columns(4)
            with s1:
                st.metric("Total Portfolio Valuation", summary["formatted_valuation_sum"])
            with s2:
                st.metric("BUY Opportunities", summary["buy_count"], f"{round(summary['buy_count']/summary['total_properties']*100, 1)}%")
            with s3:
                st.metric("HOLD Candidates", summary["hold_count"])
            with s4:
                st.metric("AVOID Flagged", summary["avoid_count"])
                
            st.dataframe(
                enriched_df[[
                    "city", "location", "area_sqft", "bedrooms", 
                    "Predicted_Price", "Rate_Per_SqFt", "Risk_Score", 
                    "Risk_Category", "Decision", "Decision_Rationale"
                ]],
                use_container_width=True
            )
            
            st.download_button(
                "📥 Download Enriched Valuation & Decision CSV",
                enriched_df.to_csv(index=False),
                "evaluated_real_estate_portfolio.csv",
                "text/csv",
                use_container_width=True
            )
        except Exception as e:
            st.error(f"Error processing CSV: {str(e)}")


# ============================================================================
# 8. MARKET ANALYTICS & INSIGHTS (Phase 7)
# ============================================================================
elif nav_choice == "📊 Market Analytics & Insights":
    st.markdown('<div class="main-header">Market Analytics & Locality Insights</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Exploratory visual analytics across 295,549 master cleaned real-estate listings.</div>', unsafe_allow_html=True)
    
    city_summary = []
    for city, stats in intel["city_stats"].items():
        if stats["count"] >= 50:
            city_summary.append({
                "City": city,
                "Listing Count": stats["count"],
                "Median Price (₹ Lakh)": round(stats["median_price"] / 100000, 1),
                "Median Price/SqFt (₹)": round(stats["median_price_per_sqft"], 1),
                "Volatility (Std Dev)": round(stats["std_price_per_sqft"], 1)
            })
    df_city_sum = pd.DataFrame(city_summary)
    
    col1, col2 = st.columns(2)
    with col1:
        fig_price = px.bar(
            df_city_sum.sort_values("Median Price (₹ Lakh)", ascending=False),
            x="City", y="Median Price (₹ Lakh)",
            title="Median Property Price by City (₹ Lakh)",
            color="Median Price (₹ Lakh)",
            color_continuous_scale="Blues"
        )
        st.plotly_chart(fig_price, use_container_width=True)
        
    with col2:
        fig_sqft = px.bar(
            df_city_sum.sort_values("Median Price/SqFt (₹)", ascending=False),
            x="City", y="Median Price/SqFt (₹)",
            title="Median Price per Sq.Ft by City (₹ / Sq.Ft)",
            color="Median Price/SqFt (₹)",
            color_continuous_scale="Purples"
        )
        st.plotly_chart(fig_sqft, use_container_width=True)
        
    st.markdown("---")
    st.subheader("Top High-Frequency Micro-Markets")
    top_locs = []
    for k, v in intel["locality_stats"].items():
        if v["sample_count"] >= 300 and v["location"] != "Unknown":
            top_locs.append({
                "City": v["city"],
                "Locality": v["location"],
                "Listings": v["sample_count"],
                "Median Price/SqFt (₹)": v["median_price_per_sqft"],
                "Volatility Tier": v["volatility_tier"],
                "CAGR (%)": round(v["estimated_annual_cagr"] * 100, 1)
            })
    st.dataframe(pd.DataFrame(top_locs).sort_values("Listings", ascending=False).head(20), use_container_width=True, hide_index=True)


# ============================================================================
# 9. MODEL PERFORMANCE & METRICS
# ============================================================================
elif nav_choice == "🎯 Model Performance & Metrics":
    st.markdown('<div class="main-header">Model Performance & Verification</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Empirical comparison between Random Forest baseline and the tuned LightGBM primary model.</div>', unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("LightGBM Tuned MAE", "₹ 33.04 Lakh", "-19.45% vs LGB Base")
    with c2:
        st.metric("LightGBM Median AE", "₹ 6.75 Lakh", "-50.11% vs LGB Base")
    with c3:
        st.metric("Test Set Evaluation", "59,110 Properties", "20% Holdout Split")
        
    st.markdown("---")
    st.subheader("Official Model Comparison Table")
    
    comp_df = pd.DataFrame([
        {"Metric": "Mean Absolute Error (MAE)", "Random Forest Baseline": "₹ 34.01 Lakh", "LightGBM Baseline": "₹ 41.01 Lakh", "LightGBM Tuned": "₹ 33.04 Lakh", "Winner": "LightGBM Tuned (-2.85% vs RF)"},
        {"Metric": "Median Absolute Error", "Random Forest Baseline": "₹ 8.01 Lakh", "LightGBM Baseline": "₹ 13.54 Lakh", "LightGBM Tuned": "₹ 6.75 Lakh", "Winner": "LightGBM Tuned (-15.66% vs RF)"},
        {"Metric": "R² Score (Variance Explained)", "Random Forest Baseline": "0.8879", "LightGBM Baseline": "0.8896", "LightGBM Tuned": "0.8855", "Winner": "Random Forest (Comparable)"},
        {"Metric": "Root Mean Squared Error (RMSE)", "Random Forest Baseline": "₹ 152.09 Lakh", "LightGBM Baseline": "₹ 150.93 Lakh", "LightGBM Tuned": "₹ 153.70 Lakh", "Winner": "LightGBM Baseline"},
        {"Metric": "Training Duration", "Random Forest Baseline": "545.2 s (9.1 min)", "LightGBM Baseline": "5.99 s", "LightGBM Tuned": "119.0 s (2.0 min)", "Winner": "LightGBM (4.5x faster)"}
    ])
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    st.subheader("Feature Importance Distribution (Top 15 Features)")
    feat_path = PROJECT_ROOT / "results" / "lightgbm_tuned_feature_importance.csv"
    if feat_path.exists():
        f_df = pd.read_csv(feat_path).head(15)
        fig_feat = px.bar(
            f_df, x="importance", y="feature", orientation="h",
            title="Split Counts across 3,000 Gradient Boosted Trees",
            color="importance", color_continuous_scale="Teal"
        )
        fig_feat.update_layout(yaxis=dict(autorange="reversed"), height=420)
        st.plotly_chart(fig_feat, use_container_width=True)
