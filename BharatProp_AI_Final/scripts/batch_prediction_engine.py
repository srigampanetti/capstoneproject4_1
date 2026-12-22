"""
batch_prediction_engine.py  -  Enhanced CSV Batch Property Prediction & Evaluation Engine

Reuses scripts.analytics_engines for LightGBM inference, heuristic risk screening,
illustrative scenarios, and BUY / HOLD / AVOID decisions.

Phase 3C Enhancements:
- Sample CSV template generator
- Strict required-column & schema validation
- Row-level error handling (records failure reason without aborting the batch)
- Optional progress callback for Streamlit progress bars
- Honest summary statistics including active model version
"""

from typing import Callable, Dict, Any, Optional, Tuple
import pandas as pd
import numpy as np

from scripts.analytics_engines import (
    calculate_risk_score,
    estimate_future_trends,
    evaluate_investment_decision,
    format_currency,
    get_active_model_info,
    normalize_bool_status,
    predict_property_price,
)

REQUIRED_FIELDS = ["city", "location", "area_sqft", "bedrooms"]
OPTIONAL_DEFAULTS = {
    "property_type": "Apartment",
    "furnishing": "Unknown",
    "Property_status": "Unknown",
    "Property_building_status": "Unknown",
    "ready_to_move": "Unknown",
    "rera_registered": "Unknown",
}
MAX_BATCH_ROWS = 500
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB safety limit for CSV uploads
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> Any:
    """Neutralize spreadsheet formula injection (CWE-1236) on string cells."""
    if isinstance(value, str) and value and value[0] in _CSV_FORMULA_PREFIXES:
        return "'" + value
    return value


def sanitize_csv_for_export(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with string cells neutralized for safe CSV export."""
    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object:
            out[col] = out[col].apply(sanitize_csv_cell)
    return out


def get_batch_template_csv() -> str:
    """Return a clean downloadable sample CSV template matching required & optional columns."""
    template_df = pd.DataFrame([
        {
            "city": "Bangalore",
            "location": "Whitefield",
            "area_sqft": 1350,
            "bedrooms": 3,
            "property_type": "Apartment",
            "furnishing": "Semi-Furnished",
            "Property_status": "Ready to move",
            "Property_building_status": "ACTIVE",
            "ready_to_move": "True",
            "rera_registered": "True",
        },
        {
            "city": "Mumbai",
            "location": "Andheri West",
            "area_sqft": 950,
            "bedrooms": 2,
            "property_type": "Apartment",
            "furnishing": "Furnished",
            "Property_status": "Ready to move",
            "Property_building_status": "ACTIVE",
            "ready_to_move": "True",
            "rera_registered": "True",
        },
        {
            "city": "Hyderabad",
            "location": "Gachibowli",
            "area_sqft": 1600,
            "bedrooms": 3,
            "property_type": "Apartment",
            "furnishing": "Unfurnished",
            "Property_status": "Under Construction",
            "Property_building_status": "Unknown",
            "ready_to_move": "False",
            "rera_registered": "Unknown",
        },
    ])
    return template_df.to_csv(index=False)


def process_property_batch(
    df: pd.DataFrame,
    progress_callback: Optional[Callable[[int, int], None]] = None,
    max_rows: int = MAX_BATCH_ROWS,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Validate and score an uploaded batch DataFrame row-by-row.
    Individual invalid rows are captured with Row_Status='ERROR' and Error_Message
    instead of crashing the entire batch.
    """
    if df is None or df.empty:
        raise ValueError("Uploaded CSV contains no rows to evaluate.")

    df = df.copy()
    # Normalize header whitespace
    df.columns = [str(c).strip() for c in df.columns]

    missing_required = [col for col in REQUIRED_FIELDS if col not in df.columns]
    if missing_required:
        raise ValueError(f"Uploaded CSV is missing mandatory columns: {missing_required}")

    truncated = False
    if len(df) > max_rows:
        df = df.iloc[:max_rows].copy()
        truncated = True

    # Populate missing optional columns honestly with 'Unknown' / defaults
    for col, default_val in OPTIONAL_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default_val
        else:
            df[col] = df[col].where(df[col].notna(), default_val)

    total = len(df)
    predicted_prices = []
    formatted_prices = []
    price_per_sqfts = []
    loc_benchmarks = []
    risk_scores = []
    risk_categories = []
    recommendations = []
    rationales = []
    cagrs = []
    row_statuses = []
    error_messages = []

    for i, (_, row) in enumerate(df.iterrows()):
        try:
            city_val = "" if pd.isna(row["city"]) else str(row["city"]).strip()
            loc_val = "" if pd.isna(row["location"]) else str(row["location"]).strip()
            if not city_val:
                raise ValueError("Missing city")
            if not loc_val:
                loc_val = "Other"

            area_val = pd.to_numeric(row["area_sqft"], errors="coerce")
            if pd.isna(area_val) or float(area_val) <= 0:
                raise ValueError(f"Invalid area_sqft: {row['area_sqft']!r}")

            bhk_val = pd.to_numeric(row["bedrooms"], errors="coerce")
            if pd.isna(bhk_val) or float(bhk_val) < 0 or float(bhk_val) > 20:
                raise ValueError(f"Invalid bedrooms: {row['bedrooms']!r}")

            prop = {
                "city": city_val,
                "location": loc_val,
                "area_sqft": float(area_val),
                "bedrooms": float(bhk_val),
                "property_type": str(row["property_type"]).strip() or "Apartment",
                "furnishing": str(row["furnishing"]).strip() or "Unknown",
                "Property_status": str(row["Property_status"]).strip() or "Unknown",
                "Property_building_status": str(row["Property_building_status"]).strip() or "Unknown",
                "ready_to_move": normalize_bool_status(row["ready_to_move"]),
                "rera_registered": normalize_bool_status(row["rera_registered"]),
            }

            pred = predict_property_price(prop)
            risk = calculate_risk_score(prop, pred["predicted_price"])
            trend = estimate_future_trends(prop["city"], prop["location"], pred["predicted_price"], years=1)
            dec = evaluate_investment_decision(prop, pred["predicted_price"], risk)

            predicted_prices.append(round(pred["predicted_price"], 2))
            formatted_prices.append(pred["formatted_price"])
            price_per_sqfts.append(round(pred["price_per_sqft"], 1))
            loc_benchmarks.append(pred["locality_median_ppsqft"])
            risk_scores.append(risk["risk_score"])
            risk_categories.append(risk["risk_category"])
            recommendations.append(dec["recommendation"])
            rationales.append(dec["rationale"])
            cagrs.append(trend["annual_cagr_pct"])
            row_statuses.append("OK")
            error_messages.append("")
        except Exception as exc:
            predicted_prices.append(np.nan)
            formatted_prices.append("ERROR")
            price_per_sqfts.append(np.nan)
            loc_benchmarks.append(np.nan)
            risk_scores.append(np.nan)
            risk_categories.append("ERROR")
            recommendations.append("ERROR")
            rationales.append("")
            cagrs.append(np.nan)
            row_statuses.append("ERROR")
            error_messages.append(str(exc))

        if progress_callback is not None:
            progress_callback(i + 1, total)

    df["Row_Status"] = row_statuses
    df["Error_Message"] = error_messages
    df["Predicted_Price_INR"] = predicted_prices
    df["Predicted_Price"] = formatted_prices
    df["Rate_Per_SqFt"] = price_per_sqfts
    df["Locality_Median_SqFt"] = loc_benchmarks
    df["Risk_Score"] = risk_scores
    df["Risk_Category"] = risk_categories
    df["Decision"] = recommendations
    df["Decision_Rationale"] = rationales
    df["Assumed_Growth_Tier_Pct"] = cagrs

    valid_prices = [p for p in predicted_prices if not pd.isna(p)]
    valid_risks = [r for r in risk_scores if not pd.isna(r)]
    model_info = get_active_model_info()

    summary_stats = {
        "model_version": model_info["version"],
        "model_label": model_info["label"],
        "total_properties": total,
        "success_count": row_statuses.count("OK"),
        "error_count": row_statuses.count("ERROR"),
        "truncated_to_limit": truncated,
        "max_rows_limit": max_rows,
        "total_valuation_sum": sum(valid_prices) if valid_prices else 0.0,
        "formatted_valuation_sum": format_currency(sum(valid_prices)) if valid_prices else "N/A",
        "buy_count": recommendations.count("BUY"),
        "hold_count": recommendations.count("HOLD"),
        "avoid_count": recommendations.count("AVOID"),
        "mean_risk_score": round(float(np.mean(valid_risks)), 1) if valid_risks else None,
    }

    return df, summary_stats
