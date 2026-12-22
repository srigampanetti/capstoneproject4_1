import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analytics_engines import (
    predict_property_price,
    calculate_risk_score,
    estimate_future_trends,
    evaluate_investment_decision,
    compare_properties
)

def run_test():
    print("Testing Analytics Engines...")
    prop1 = {
        "city": "Bangalore",
        "location": "Whitefield",
        "area_sqft": 1350.0,
        "bedrooms": 3,
        "property_type": "Apartment",
        "furnishing": "Semi-Furnished",
        "Property_status": "Ready to move",
        "Property_building_status": "ACTIVE",
        "ready_to_move": "True",
        "rera_registered": "True"
    }
    
    # 1. Prediction
    pred = predict_property_price(prop1)
    print("\n--- 1. PREDICTION RESULT ---")
    print("Predicted Price:", pred["formatted_price"], f"({pred['predicted_price']:,.2f})")
    print("Price per sqft:", f"₹ {pred['price_per_sqft']:,.2f}")
    assert pred["predicted_price"] > 100000, "Price prediction failed bounds"
    
    # 2. Risk Score
    risk = calculate_risk_score(prop1, pred["predicted_price"])
    print("\n--- 2. RISK SCORE RESULT ---")
    print("Risk Score:", risk["risk_score"], f"({risk['risk_category']})")
    print("Summary:", risk["risk_summary"])
    assert 0 <= risk["risk_score"] <= 100, "Risk score outside 0-100"
    
    # 3. Future Trend
    trend = estimate_future_trends(prop1["city"], prop1["location"], pred["predicted_price"], years=3)
    print("\n--- 3. FUTURE TREND RESULT ---")
    print("Annual CAGR:", trend["annual_cagr_pct"], "%")
    print("Trend Profile:", trend["trend_profile"])
    for p in trend["projections"]:
        print(f"  {p['period']}: Base {p['formatted_base']} (Range: {p['formatted_range']}) (+{p['projected_growth_pct']}%)")
        
    # 4. Decision Engine
    decision = evaluate_investment_decision(prop1, pred["predicted_price"], risk)
    print("\n--- 4. DECISION SUPPORT ---")
    print("Recommendation:", decision["recommendation"])
    print("Rationale:", decision["rationale"])
    assert decision["recommendation"] in ("BUY", "HOLD", "AVOID")
    
    # 5. Side-by-side comparison
    prop2 = dict(prop1)
    prop2["location"] = "Indiranagar"
    prop2["rera_registered"] = "False"
    prop2["Property_status"] = "Under Construction"
    
    comp = compare_properties([prop1, prop2])
    print("\n--- 5. COMPARISON TEST ---")
    print(f"Compared {len(comp)} properties successfully.")
    for c in comp:
        print(f"  {c['id']} ({c['property']['location']}): {c['prediction']['formatted_price']} | Risk: {c['risk']['risk_score']} ({c['risk']['risk_category']}) -> Decision: {c['decision']['recommendation']}")
        
    print("\nALL ANALYTICS ENGINE TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_test()
