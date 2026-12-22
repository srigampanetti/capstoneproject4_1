"""
batch_prediction_engine.py  -  CSV Batch Property Prediction & Evaluation Engine

Allows users to upload a CSV file of multiple property listings, validates inputs,
runs LightGBM predictions, computes Risk Scores, and outputs BUY / HOLD / AVOID decisions.
"""

from typing import List, Dict, Any, Tuple
import pandas as pd
import numpy as np

from scripts.analytics_engines import (
    predict_property_price,
    calculate_risk_score,
    estimate_future_trends,
    evaluate_investment_decision,
    format_currency
)

REQUIRED_FIELDS = ["city", "location", "area_sqft", "bedrooms"]
OPTIONAL_DEFAULTS = {
    "property_type": "Apartment",
    "furnishing": "Semi-Furnished",
    "Property_status": "Ready to move",
    "Property_building_status": "ACTIVE",
    "ready_to_move": "True",
    "rera_registered": "True"
}


def process_property_batch(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Process an uploaded batch DataFrame, validate fields, and execute inference and analytics.
    
    Returns:
        enriched_df: DataFrame with predicted prices, risk scores, and decisions.
        summary_stats: High-level metrics on the batch.
    """
    df = df.copy()
    
    # Check for required fields
    missing_required = [col for col in REQUIRED_FIELDS if col not in df.columns]
    if missing_required:
        raise ValueError(f"Uploaded CSV is missing mandatory columns: {missing_required}")
        
    # Populate missing optional columns with sensible defaults
    for col, default_val in OPTIONAL_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = df[col].fillna(default_val)
            
    # Clean numerical columns
    df["area_sqft"] = pd.to_numeric(df["area_sqft"], errors="coerce").fillna(1000.0)
    df["bedrooms"] = pd.to_numeric(df["bedrooms"], errors="coerce").fillna(2.0)
    
    # Results collectors
    predicted_prices = []
    formatted_prices = []
    price_per_sqfts = []
    risk_scores = []
    risk_categories = []
    recommendations = []
    rationales = []
    cagrs = []
    
    for _, row in df.iterrows():
        prop = {
            "city": str(row["city"]).strip(),
            "location": str(row["location"]).strip(),
            "area_sqft": float(row["area_sqft"]),
            "bedrooms": float(row["bedrooms"]),
            "property_type": str(row["property_type"]).strip(),
            "furnishing": str(row["furnishing"]).strip(),
            "Property_status": str(row["Property_status"]).strip(),
            "Property_building_status": str(row["Property_building_status"]).strip(),
            "ready_to_move": str(row["ready_to_move"]).strip(),
            "rera_registered": str(row["rera_registered"]).strip()
        }
        
        pred = predict_property_price(prop)
        risk = calculate_risk_score(prop, pred["predicted_price"])
        trend = estimate_future_trends(prop["city"], prop["location"], pred["predicted_price"], years=1)
        dec = evaluate_investment_decision(prop, pred["predicted_price"], risk)
        
        predicted_prices.append(pred["predicted_price"])
        formatted_prices.append(pred["formatted_price"])
        price_per_sqfts.append(round(pred["price_per_sqft"], 1))
        risk_scores.append(risk["risk_score"])
        risk_categories.append(risk["risk_category"])
        recommendations.append(dec["recommendation"])
        rationales.append(dec["rationale"])
        cagrs.append(trend["annual_cagr_pct"])
        
    df["Predicted_Price_INR"] = predicted_prices
    df["Predicted_Price"] = formatted_prices
    df["Rate_Per_SqFt"] = price_per_sqfts
    df["Risk_Score"] = risk_scores
    df["Risk_Category"] = risk_categories
    df["Decision"] = recommendations
    df["Decision_Rationale"] = rationales
    df["Locality_CAGR_Pct"] = cagrs
    
    summary_stats = {
        "total_properties": len(df),
        "total_valuation_sum": sum(predicted_prices),
        "formatted_valuation_sum": format_currency(sum(predicted_prices)),
        "buy_count": recommendations.count("BUY"),
        "hold_count": recommendations.count("HOLD"),
        "avoid_count": recommendations.count("AVOID"),
        "mean_risk_score": round(float(np.mean(risk_scores)), 1)
    }
    
    return df, summary_stats
