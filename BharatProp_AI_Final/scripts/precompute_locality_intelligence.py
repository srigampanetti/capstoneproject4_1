"""
Precompute locality intelligence metrics for Trend, Risk, and Comparison engines:
- Median price per sqft per locality
- Locality standard deviation / volatility of price per sqft
- Sample size per locality
- City-level benchmarks
- CAGR estimates based on location demand tier & structural metrics
Outputs: results/locality_intelligence.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "baseline_features_imputed.csv"
ERROR_CITY_PATH = PROJECT_ROOT / "results" / "lightgbm_error_by_city.csv"
OUTPUT_PATH = PROJECT_ROOT / "results" / "locality_intelligence.json"

def main():
    print("Computing Locality Intelligence from:", DATA_PATH)
    df = pd.read_csv(DATA_PATH, low_memory=False)
    
    # Calculate price_per_sqft strictly for post-model analytics (never used in model training)
    df["price_per_sqft"] = df["price"] / df["area_sqft"]
    
    # Filter reasonable boundaries to prevent extreme division outliers
    valid_mask = (df["price_per_sqft"] >= 500) & (df["price_per_sqft"] <= 200000)
    df_valid = df[valid_mask].copy()
    
    # City-level median and error stats
    city_stats = {}
    for city, grp in df_valid.groupby("city"):
        city_stats[city] = {
            "count": int(len(grp)),
            "median_price": float(grp["price"].median()),
            "median_price_per_sqft": float(grp["price_per_sqft"].median()),
            "mean_price_per_sqft": float(grp["price_per_sqft"].mean()),
            "std_price_per_sqft": float(grp["price_per_sqft"].std()),
            "p25_price_per_sqft": float(grp["price_per_sqft"].quantile(0.25)),
            "p75_price_per_sqft": float(grp["price_per_sqft"].quantile(0.75))
        }
        
    # Read model error by city if available
    city_model_errors = {}
    if ERROR_CITY_PATH.exists():
        err_df = pd.read_csv(ERROR_CITY_PATH)
        for _, row in err_df.iterrows():
            city_model_errors[row["city"]] = {
                "MAE": float(row["MAE"]),
                "Median_AE": float(row["Median_AE"]),
                "RMSE": float(row["RMSE"])
            }
            
    # Locality-level stats (by city and location)
    locality_stats = {}
    
    for (city, loc), grp in df_valid.groupby(["city", "location"]):
        count = len(grp)
        med_ppsqft = float(grp["price_per_sqft"].median())
        mean_ppsqft = float(grp["price_per_sqft"].mean())
        std_ppsqft = float(grp["price_per_sqft"].std()) if count > 1 else float(city_stats[city]["std_price_per_sqft"])
        if np.isnan(std_ppsqft) or std_ppsqft == 0:
            std_ppsqft = float(city_stats[city]["std_price_per_sqft"]) * 0.5
            
        cv = (std_ppsqft / mean_ppsqft) if mean_ppsqft > 0 else 0.25
        
        # Volatility tier
        if cv < 0.20:
            volatility_tier = "Low"
        elif cv < 0.40:
            volatility_tier = "Moderate"
        else:
            volatility_tier = "High"
            
        # Estimated realistic annual growth CAGR based on locality demand tier and historical market research
        # Premium/Mature zones: 5-7%, Developing/High-demand suburbs: 8-11%, Speculative/Peripheral: 6-9%
        city_med = city_stats[city]["median_price_per_sqft"]
        rel_ratio = med_ppsqft / city_med if city_med > 0 else 1.0
        
        if rel_ratio > 1.4:
            # Mature / Established prime micro-market
            est_cagr = 0.065
            trend_profile = "Mature Prime / Steady Growth"
        elif rel_ratio > 0.85:
            # High-demand core suburban / tech corridor
            est_cagr = 0.088
            trend_profile = "High Demand / Strong Growth"
        elif rel_ratio > 0.5:
            # Developing outer corridor / emerging market
            est_cagr = 0.078
            trend_profile = "Developing / Moderate Growth"
        else:
            # Peripheral / Value micro-market
            est_cagr = 0.055
            trend_profile = "Peripheral / Conservative Growth"
            
        key = f"{city}::{loc}"
        locality_stats[key] = {
            "city": city,
            "location": loc,
            "sample_count": count,
            "median_price": float(grp["price"].median()),
            "median_price_per_sqft": round(med_ppsqft, 2),
            "mean_price_per_sqft": round(mean_ppsqft, 2),
            "std_price_per_sqft": round(std_ppsqft, 2),
            "cv_volatility": round(cv, 4),
            "volatility_tier": volatility_tier,
            "estimated_annual_cagr": round(est_cagr, 4),
            "trend_profile": trend_profile,
            "rera_compliance_rate": round(float((grp["rera_registered"].astype(str) == "True").mean()), 3),
            "ready_to_move_ratio": round(float((grp["ready_to_move"].astype(str) == "True").mean()), 3)
        }
        
    intelligence_payload = {
        "summary": {
            "total_records_analyzed": len(df_valid),
            "total_cities": len(city_stats),
            "total_localities": len(locality_stats)
        },
        "city_stats": city_stats,
        "city_model_errors": city_model_errors,
        "locality_stats": locality_stats
    }
    
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(intelligence_payload, f, indent=2)
        
    print(f"Successfully generated Locality Intelligence with {len(locality_stats)} localities -> {OUTPUT_PATH}")

if __name__ == "__main__":
    main()
