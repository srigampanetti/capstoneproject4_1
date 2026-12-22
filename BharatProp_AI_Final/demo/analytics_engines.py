"""
analytics_engines.py  -  Core Decision Support, Risk Scoring, & Trend Estimation Engines

This module provides the core analytical capabilities for the Real Estate Decision Analyzer:
1. Model Prediction Pipeline (using trained LightGBM bundle & exact preprocessing)
2. Investment Risk Scoring Engine (transparent, weighted risk assessment)
3. Future Price Trend & Growth Forecasting Engine (locality CAGR & bounded projections)
4. Property Comparison & BUY / HOLD / AVOID Decision Engine

Preserves 100% compatibility with existing model bundles and preprocessing workflows.
"""

import json
import warnings
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import pandas as pd
from scipy.sparse import hstack
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# PATH CONFIGURATION
# ============================================================================
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent if MODULE_DIR.name in ("scripts", "demo") else MODULE_DIR

MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_tuned_bundle.joblib"
METADATA_PATH = PROJECT_ROOT / "results" / "location_metadata.json"
INTELLIGENCE_PATH = PROJECT_ROOT / "results" / "locality_intelligence.json"
ERROR_CITY_PATH = PROJECT_ROOT / "results" / "lightgbm_error_by_city.csv"

# Global lazy singletons
_BUNDLE = None
_LOCATION_METADATA = None
_LOCALITY_INTELLIGENCE = None


# ============================================================================
# 1. RESOURCE LOADERS
# ============================================================================
def get_model_bundle() -> Dict[str, Any]:
    """Load and cache the tuned LightGBM bundle."""
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model bundle not found at: {MODEL_PATH}")
        _BUNDLE = joblib.load(str(MODEL_PATH))
    return _BUNDLE


def get_location_metadata() -> Tuple[Dict[str, List[str]], Dict[str, List[float]], Dict[str, float]]:
    """Load cached location metadata mapping and coordinates."""
    global _LOCATION_METADATA
    if _LOCATION_METADATA is None:
        if not METADATA_PATH.exists():
            raise FileNotFoundError(f"Location metadata not found at: {METADATA_PATH}")
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        city_to_locs = {c: locs for c, locs in meta["city_to_locations"].items() if locs}
        loc_coords = meta.get("location_coordinates", {})
        bundle = get_model_bundle()
        coord_medians = bundle["coordinate_medians"]
        _LOCATION_METADATA = (city_to_locs, loc_coords, coord_medians)
    return _LOCATION_METADATA


def get_locality_intelligence() -> Dict[str, Any]:
    """Load precomputed locality market intelligence and volatility benchmarks."""
    global _LOCALITY_INTELLIGENCE
    if _LOCALITY_INTELLIGENCE is None:
        if not INTELLIGENCE_PATH.exists():
            raise FileNotFoundError(f"Locality intelligence not found at: {INTELLIGENCE_PATH}")
        with open(INTELLIGENCE_PATH, "r", encoding="utf-8") as f:
            _LOCALITY_INTELLIGENCE = json.load(f)
    return _LOCALITY_INTELLIGENCE


# ============================================================================
# 2. PROPERTY PRICE PREDICTION PIPELINE
# ============================================================================
def predict_property_price(property_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict property price using the trained LightGBM model and exact training pipeline.
    
    Expected property_dict keys:
        - city (str)
        - location (str)
        - area_sqft (float)
        - bedrooms (int or float)
        - property_type (str)
        - furnishing (str)
        - Property_status (str)
        - Property_building_status (str)
        - ready_to_move (str or bool)
        - rera_registered (str or bool)
    """
    bundle = get_model_bundle()
    model = bundle["model"]
    encoder = bundle["encoder"]
    valid_locations = bundle["location_mapping"]
    coord_medians = bundle["coordinate_medians"]
    num_cols = bundle["numeric_columns"]
    cat_cols = bundle["categorical_columns"]
    
    _, loc_coords, _ = get_location_metadata()
    
    # 1. Normalize location
    raw_location = str(property_dict.get("location", "Other")).strip()
    if raw_location in valid_locations:
        loc_for_model = raw_location
    else:
        loc_for_model = "Other"
        
    # 2. Coordinate resolution
    coords = loc_coords.get(raw_location)
    lat, lon = None, None
    if isinstance(coords, dict):
        lat = coords.get("lat")
        lon = coords.get("lon")
    elif isinstance(coords, (list, tuple)) and len(coords) >= 2:
        lat, lon = coords[0], coords[1]
        
    if lat is not None and lon is not None and not np.isnan(lat) and not np.isnan(lon):
        lat, lon = float(lat), float(lon)
        lat_missing, lon_missing = 0.0, 0.0
    else:
        lat = float(coord_medians["Latitude"])
        lon = float(coord_medians["Longitude"])
        lat_missing, lon_missing = 1.0, 1.0
        
    # 3. Numeric row
    area_sqft = float(property_dict.get("area_sqft", 1000.0))
    bedrooms = float(property_dict.get("bedrooms", 2.0))
    
    num_df = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "Latitude": lat,
        "Longitude": lon,
        "latitude_missing": lat_missing,
        "longitude_missing": lon_missing
    }])[num_cols]
    
    # 4. Categorical row
    cat_df = pd.DataFrame([{
        "city": str(property_dict.get("city", "Mumbai")).strip(),
        "location": loc_for_model,
        "property_type": str(property_dict.get("property_type", "Apartment")).strip(),
        "furnishing": str(property_dict.get("furnishing", "Semi-Furnished")).strip(),
        "Property_status": str(property_dict.get("Property_status", "Ready to move")).strip(),
        "Property_building_status": str(property_dict.get("Property_building_status", "ACTIVE")).strip(),
        "ready_to_move": str(property_dict.get("ready_to_move", "True")).strip(),
        "rera_registered": str(property_dict.get("rera_registered", "True")).strip(),
    }])[cat_cols]
    
    # 5. Transform and Stack
    cat_encoded = encoder.transform(cat_df)
    X_pred = hstack([num_df.values, cat_encoded])
    
    # 6. Predict
    raw_price = float(model.predict(X_pred)[0])
    raw_price = max(raw_price, 100000.0)  # Bound to non-negative realistic minimum
    price_per_sqft = raw_price / area_sqft if area_sqft > 0 else 0.0
    
    # Formatted Indian Rupee representation
    if raw_price >= 10000000:
        cr_val = raw_price / 10000000
        formatted_price = f"₹ {cr_val:.2f} Cr"
    elif raw_price >= 100000:
        lakh_val = raw_price / 100000
        formatted_price = f"₹ {lakh_val:.2f} Lakh"
    else:
        formatted_price = f"₹ {raw_price:,.0f}"
        
    return {
        "predicted_price": raw_price,
        "formatted_price": formatted_price,
        "price_per_sqft": price_per_sqft,
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "location_mapped": loc_for_model,
        "coordinates_used": {"latitude": lat, "longitude": lon, "imputed": (lat_missing == 1.0)}
    }


# ============================================================================
# 3. INVESTMENT RISK SCORING ENGINE (Phase 6)
# ============================================================================
def calculate_risk_score(property_dict: Dict[str, Any], predicted_price: float) -> Dict[str, Any]:
    """
    Calculate comprehensive 0-100 Investment Risk Score:
    Score Breakdown:
    - Prediction Uncertainty & Residual Risk (25%)
    - Locality Price-per-sqft Volatility (25%)
    - Legal & RERA Compliance Risk (20%)
    - Construction & Building Execution Risk (20%)
    - Furnishing / Liquidity Risk (10%)
    
    Classification:
    - 0 to 35: LOW RISK (Favorable for conservative buyers & stable investors)
    - 36 to 65: MODERATE RISK (Balanced risk/reward profile)
    - 66 to 100: HIGH RISK (Elevated speculation or potential delays)
    """
    intel = get_locality_intelligence()
    city = str(property_dict.get("city", "Mumbai")).strip()
    loc = str(property_dict.get("location", "Other")).strip()
    key = f"{city}::{loc}"
    
    loc_info = intel["locality_stats"].get(key)
    city_info = intel["city_stats"].get(city, {
        "median_price_per_sqft": 8000.0,
        "std_price_per_sqft": 4000.0
    })
    city_err = intel["city_model_errors"].get(city, {"Median_AE": 800000.0, "MAE": 2500000.0})
    
    # -------------------------------------------------------------
    # Factor 1: Model Prediction Uncertainty Risk (Weight: 25)
    # -------------------------------------------------------------
    # Derived from city Median Absolute Error vs predicted price scale
    expected_error_ratio = city_err["Median_AE"] / max(predicted_price, 500000.0)
    # ratio of 0.05 -> score ~5, ratio >= 0.35 -> score 25
    uncertainty_score = float(np.clip(expected_error_ratio * 70.0, 3.0, 25.0))
    
    # -------------------------------------------------------------
    # Factor 2: Locality Price Volatility Risk (Weight: 25)
    # -------------------------------------------------------------
    if loc_info:
        cv = loc_info.get("cv_volatility", 0.25)
    else:
        cv = (city_info["std_price_per_sqft"] / city_info["median_price_per_sqft"]) if city_info["median_price_per_sqft"] > 0 else 0.3
    # CV of 0.15 is very low (5 pts), CV >= 0.65 is very volatile (25 pts)
    volatility_score = float(np.clip((cv - 0.10) / 0.55 * 25.0, 4.0, 25.0))
    
    # -------------------------------------------------------------
    # Factor 3: Legal & RERA Compliance Risk (Weight: 20)
    # -------------------------------------------------------------
    rera_val = str(property_dict.get("rera_registered", "True")).strip().lower()
    if rera_val in ("true", "1", "yes"):
        rera_score = 4.0  # RERA registered, minimal compliance risk
    elif rera_val in ("false", "0", "no"):
        rera_score = 20.0 # Non-RERA registered property in India carries major statutory risk
    else:
        rera_score = 12.0 # Status unknown/unverified
        
    # -------------------------------------------------------------
    # Factor 4: Construction & Building Execution Risk (Weight: 20)
    # -------------------------------------------------------------
    prop_status = str(property_dict.get("Property_status", "Ready to move")).strip().lower()
    bldg_status = str(property_dict.get("Property_building_status", "ACTIVE")).strip().upper()
    rtm_val = str(property_dict.get("ready_to_move", "True")).strip().lower()
    
    construction_score = 4.0
    if "under construction" in prop_status or rtm_val in ("false", "0", "no"):
        construction_score += 8.0  # Delivery risk
        
    if bldg_status == "INACTIVE":
        construction_score += 8.0  # Stalled or inactive project
    elif bldg_status == "UNVERIFIED" or bldg_status == "UNKNOWN":
        construction_score += 5.0
        
    construction_score = min(construction_score, 20.0)
    
    # -------------------------------------------------------------
    # Factor 5: Liquidity & Property Attribute Risk (Weight: 10)
    # -------------------------------------------------------------
    furnishing = str(property_dict.get("furnishing", "Semi-Furnished")).strip().lower()
    bedrooms = float(property_dict.get("bedrooms", 2))
    
    liquidity_score = 2.0
    if furnishing in ("unknown", "unfurnished"):
        liquidity_score += 3.0
    if bedrooms > 4 or bedrooms == 0:
        liquidity_score += 3.0  # Niche demand, slightly slower resale
    liquidity_score = min(liquidity_score, 10.0)
    
    # Total Composite Risk Score (0 - 100)
    total_risk_score = round(uncertainty_score + volatility_score + rera_score + construction_score + liquidity_score, 1)
    total_risk_score = min(max(total_risk_score, 5.0), 98.0)
    
    # Risk Tier Classification
    if total_risk_score <= 35.0:
        risk_category = "LOW RISK"
        risk_color = "#28a745"
        risk_summary = "High stability profile. Property benefits from RERA compliance, established locality price bands, and low completion risk."
    elif total_risk_score <= 65.0:
        risk_category = "MODERATE RISK"
        risk_color = "#ffc107"
        risk_summary = "Balanced investment profile. Normal market variance and moderate execution risks typical of growing urban corridors."
    else:
        risk_category = "HIGH RISK"
        risk_color = "#dc3545"
        risk_summary = "Elevated risk profile. Higher volatility, absence of RERA backing, or ongoing project construction risk requires thorough due diligence."
        
    factors = [
        {"factor": "Model Prediction Uncertainty", "score": round(uncertainty_score, 1), "max": 25, "impact": "High" if uncertainty_score > 15 else "Low"},
        {"factor": "Locality Price Volatility", "score": round(volatility_score, 1), "max": 25, "impact": "High" if volatility_score > 15 else "Low"},
        {"factor": "Legal & RERA Compliance", "score": round(rera_score, 1), "max": 20, "impact": "High" if rera_score > 12 else "Low"},
        {"factor": "Construction / Project Execution", "score": round(construction_score, 1), "max": 20, "impact": "High" if construction_score > 12 else "Low"},
        {"factor": "Liquidity & Specification", "score": round(liquidity_score, 1), "max": 10, "impact": "Moderate" if liquidity_score > 5 else "Low"}
    ]
    
    return {
        "risk_score": total_risk_score,
        "risk_category": risk_category,
        "risk_color": risk_color,
        "risk_summary": risk_summary,
        "factor_breakdown": factors,
        "locality_cv": loc_info.get("cv_volatility") if loc_info else round(city_info["std_price_per_sqft"] / max(city_info["median_price_per_sqft"], 1.0), 3)
    }


# ============================================================================
# 4. FUTURE PRICE TREND & GROWTH ESTIMATION ENGINE (Phase 5)
# ============================================================================
def estimate_future_trends(city: str, location: str, current_price: float, years: int = 3) -> Dict[str, Any]:
    """
    Estimate locality-level future price appreciation trends over 1, 2, and 3 years.
    
    Transparency Notice:
    Historical transactions reflect listing-level distributions. Future estimates apply
    locality CAGR benchmarks bounded by empirical volatility confidence intervals.
    """
    intel = get_locality_intelligence()
    key = f"{city}::{location}"
    loc_info = intel["locality_stats"].get(key)
    
    if loc_info:
        cagr = loc_info.get("estimated_annual_cagr", 0.075)
        profile = loc_info.get("trend_profile", "Moderate Urban Growth")
        sample_size = loc_info.get("sample_count", 50)
        cv = loc_info.get("cv_volatility", 0.25)
    else:
        cagr = 0.072  # Standard default benchmark for top Indian metros
        profile = "Urban Metro Benchmark"
        sample_size = 0
        cv = 0.25
        
    # Confidence level based on sample density
    if sample_size >= 100:
        confidence = "High (Extensive Locality Data)"
    elif sample_size >= 25:
        confidence = "Moderate (Sufficient Locality Data)"
    else:
        confidence = "Indicative (City Baseline Imputed)"
        
    # Projected values with bounded variance (Bear, Base, Bull)
    # Volatility band spread grows with sqrt(years)
    projections = []
    
    for yr in range(1, years + 1):
        base_val = current_price * ((1.0 + cagr) ** yr)
        band_spread = (cv * 0.35) * np.sqrt(yr)
        bear_val = base_val * (1.0 - band_spread)
        bull_val = base_val * (1.0 + band_spread)
        
        projections.append({
            "year": yr,
            "period": f"Year {yr} ({2026 + yr})",
            "base_price": round(base_val, 2),
            "bear_price": round(bear_val, 2),
            "bull_price": round(bull_val, 2),
            "formatted_base": format_currency(base_val),
            "formatted_range": f"{format_currency(bear_val)} - {format_currency(bull_val)}",
            "projected_growth_pct": round(((base_val - current_price) / current_price) * 100.0, 1)
        })
        
    return {
        "city": city,
        "location": location,
        "annual_cagr_pct": round(cagr * 100.0, 2),
        "trend_profile": profile,
        "sample_size": sample_size,
        "confidence_level": confidence,
        "projections": projections,
        "methodology": "Locality demand-tier growth modeling bounded by empirical listing price dispersion."
    }


# ============================================================================
# 5. PROPERTY COMPARISON & DECISION ENGINE (Phase 8)
# ============================================================================
def evaluate_investment_decision(property_dict: Dict[str, Any], predicted_price: float, risk_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate BUY / HOLD / AVOID recommendation based on:
    - Valuation relative to locality median price-per-sqft
    - Composite Risk Score
    - Projected 3-year growth rate
    """
    intel = get_locality_intelligence()
    city = str(property_dict.get("city", "Mumbai")).strip()
    loc = str(property_dict.get("location", "Other")).strip()
    key = f"{city}::{loc}"
    
    area_sqft = float(property_dict.get("area_sqft", 1000.0))
    prop_ppsqft = predicted_price / area_sqft if area_sqft > 0 else 0.0
    
    loc_info = intel["locality_stats"].get(key)
    city_info = intel["city_stats"].get(city, {"median_price_per_sqft": 8000.0})
    
    benchmark_ppsqft = loc_info["median_price_per_sqft"] if loc_info else city_info["median_price_per_sqft"]
    price_ratio = prop_ppsqft / max(benchmark_ppsqft, 1.0)
    
    risk_score = risk_data["risk_score"]
    
    # Decision Rules:
    # BUY: Fair or attractive valuation (<= 1.10x locality median) AND Low to Moderate Risk (<= 55)
    # HOLD: High valuation (> 1.25x locality median) OR Moderate Risk (56 - 70)
    # AVOID: High Risk (> 70) OR Extreme Price Disconnection (> 1.50x without justification)
    
    if risk_score > 70.0:
        recommendation = "AVOID"
        rec_color = "#dc3545"
        rationale = f"Elevated investment risk score ({risk_score}/100) due to compliance, execution uncertainty, or elevated market volatility."
    elif price_ratio > 1.35 and risk_score > 50.0:
        recommendation = "AVOID"
        rec_color = "#dc3545"
        rationale = f"Property is priced at a significant premium ({round((price_ratio - 1)*100, 1)}% above locality median) with moderate-to-high risk."
    elif price_ratio <= 1.08 and risk_score <= 52.0:
        recommendation = "BUY"
        rec_color = "#28a745"
        rationale = f"Attractive entry valuation ({round((1 - price_ratio)*100, 1) if price_ratio < 1 else 'within 8%'} of locality benchmark) combined with low risk profile ({risk_score}/100)."
    elif risk_score <= 40.0 and price_ratio <= 1.20:
        recommendation = "BUY"
        rec_color = "#28a745"
        rationale = f"Solid investment fundamentals: Exceptional low-risk profile ({risk_score}/100) with defensible locality pricing."
    else:
        recommendation = "HOLD"
        rec_color = "#ffc107"
        rationale = f"Balanced profile: Fairly valued relative to micro-market ({round(prop_ppsqft)}/sqft vs {round(benchmark_ppsqft)}/sqft median) with acceptable risk ({risk_score}/100). Consider negotiating or awaiting market clearance."
        
    return {
        "recommendation": recommendation,
        "recommendation_color": rec_color,
        "rationale": rationale,
        "property_price_per_sqft": round(prop_ppsqft, 1),
        "locality_median_price_per_sqft": round(benchmark_ppsqft, 1),
        "valuation_vs_locality_pct": round((price_ratio - 1.0) * 100.0, 1),
        "risk_score": risk_score
    }


def compare_properties(prop_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compare multiple properties side-by-side with full prediction, risk, and decision output."""
    results = []
    for idx, prop in enumerate(prop_list, 1):
        pred = predict_property_price(prop)
        risk = calculate_risk_score(prop, pred["predicted_price"])
        trend = estimate_future_trends(prop.get("city", "Mumbai"), prop.get("location", "Other"), pred["predicted_price"])
        decision = evaluate_investment_decision(prop, pred["predicted_price"], risk)
        
        results.append({
            "id": f"Property {idx}",
            "property": prop,
            "prediction": pred,
            "risk": risk,
            "trend": trend,
            "decision": decision
        })
    return results


# ============================================================================
# 6. UTILITY HELPERS
# ============================================================================
def format_currency(amount: float) -> str:
    """Format numerical value to human-readable Indian currency string."""
    if amount >= 10000000:
        return f"₹ {amount / 10000000:.2f} Cr"
    elif amount >= 100000:
        return f"₹ {amount / 100000:.2f} Lakh"
    else:
        return f"₹ {amount:,.0f}"
