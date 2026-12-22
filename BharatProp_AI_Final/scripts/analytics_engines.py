"""
analytics_engines.py  -  Core Decision Support, Risk Scoring, & Trend Estimation Engines

This module provides the core analytical capabilities for the Real Estate Decision Analyzer:
1. Model Prediction Pipeline (using trained LightGBM bundle & exact preprocessing)
2. Heuristic Investment Risk Screening Engine (0-100 rule-based composite score)
3. Illustrative Future Scenario Engine (assumption-based locality growth scenarios)
4. Property Comparison & BUY / HOLD / AVOID Decision Engine

Preserves 100% backward compatibility with existing model bundles, preprocessing workflows,
legacy callers, and test suites.
"""

import json
import math
import os
import warnings
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List

import numpy as np
import pandas as pd
from scipy.sparse import hstack
import joblib

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# PATH CONFIGURATION & MODEL VERSIONING (WITH INSTANT ROLLBACK)
# ============================================================================
MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent if MODULE_DIR.name in ("scripts", "demo") else MODULE_DIR

MODEL_CONFIGS = {
    "phase3b_v1": {
        "label": "Phase 3B Tuned LightGBM (Leak-Free, Recommended)",
        "model_path": PROJECT_ROOT / "models" / "phase3b_v1" / "lightgbm_tuned_bundle.joblib",
        "intel_path": PROJECT_ROOT / "results" / "phase3b_v1" / "locality_intelligence_descriptive.json",
        "metrics_path": PROJECT_ROOT / "results" / "phase3b_v1" / "lightgbm_tuned_metrics.json",
        "error_city_path": PROJECT_ROOT / "results" / "phase3b_v1" / "lightgbm_error_by_city.csv",
    },
    "legacy": {
        "label": "Legacy Tuned LightGBM (Pre-Audit Split)",
        "model_path": PROJECT_ROOT / "models" / "lightgbm_tuned_bundle.joblib",
        "intel_path": PROJECT_ROOT / "results" / "locality_intelligence.json",
        "metrics_path": PROJECT_ROOT / "results" / "lightgbm_tuned_metrics.json",
        "error_city_path": PROJECT_ROOT / "results" / "lightgbm_error_by_city.csv",
    },
}

DEFAULT_MODEL_VERSION = os.environ.get("BHARATPROP_MODEL_VERSION", "phase3b_v1").strip().lower()
if DEFAULT_MODEL_VERSION not in MODEL_CONFIGS:
    DEFAULT_MODEL_VERSION = "phase3b_v1"

ACTIVE_MODEL_VERSION = DEFAULT_MODEL_VERSION
MODEL_PATH = MODEL_CONFIGS[ACTIVE_MODEL_VERSION]["model_path"]
METADATA_PATH = PROJECT_ROOT / "results" / "location_metadata.json"
INTELLIGENCE_PATH = MODEL_CONFIGS[ACTIVE_MODEL_VERSION]["intel_path"]
ERROR_CITY_PATH = MODEL_CONFIGS[ACTIVE_MODEL_VERSION]["error_city_path"]

# Single source of truth for decision rule thresholds
DECISION_THRESHOLDS = {
    "avoid_risk_gt": 70.0,
    "avoid_ratio_gt": 1.35,
    "avoid_ratio_risk_gt": 50.0,
    "buy_ratio_lte": 1.08,
    "buy_risk_lte": 52.0,
    "buy_low_risk_lte": 40.0,
    "buy_low_risk_ratio_lte": 1.20,
}

# Global lazy singletons
_BUNDLE = None
_LOCATION_METADATA = None
_LOCALITY_INTELLIGENCE = None
_CITY_COORD_MEDIANS = None
_ACTIVE_METRICS = None


def set_active_model_version(version: str) -> Dict[str, Any]:
    """
    Switch the active model version at runtime ('phase3b_v1' or 'legacy') for
    safe rollback or A/B validation without modifying or deleting model files.
    """
    global ACTIVE_MODEL_VERSION, MODEL_PATH, INTELLIGENCE_PATH, ERROR_CITY_PATH
    global _BUNDLE, _LOCALITY_INTELLIGENCE, _ACTIVE_METRICS

    v = str(version).strip().lower()
    if v not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model version {version!r}. Valid options: {sorted(MODEL_CONFIGS.keys())}")
    cfg = MODEL_CONFIGS[v]
    if not cfg["model_path"].exists():
        raise FileNotFoundError(f"Model bundle for version {v!r} not found at: {cfg['model_path']}")

    ACTIVE_MODEL_VERSION = v
    MODEL_PATH = cfg["model_path"]
    INTELLIGENCE_PATH = cfg["intel_path"]
    ERROR_CITY_PATH = cfg["error_city_path"]
    _BUNDLE = None
    _LOCALITY_INTELLIGENCE = None
    _ACTIVE_METRICS = None
    return get_active_model_info()


def get_active_model_info() -> Dict[str, Any]:
    """Return exact metadata and verified metrics for the currently active model version."""
    global _ACTIVE_METRICS
    cfg = MODEL_CONFIGS[ACTIVE_MODEL_VERSION]
    if _ACTIVE_METRICS is None:
        m_path = cfg["metrics_path"]
        _ACTIVE_METRICS = json.loads(m_path.read_text(encoding="utf-8")) if m_path.exists() else {}

    m = _ACTIVE_METRICS
    if "metrics" in m and isinstance(m["metrics"], dict):
        # Phase 3B schema (raw vs clipped)
        raw_m = m["metrics"].get("raw", {})
        mae = raw_m.get("MAE")
        medae = raw_m.get("Median_AE")
        rmse = raw_m.get("RMSE")
        r2 = raw_m.get("R2")
        neg_preds = raw_m.get("negative_predictions")
    else:
        # Legacy schema
        mae = m.get("MAE")
        medae = m.get("median_absolute_error")
        rmse = m.get("RMSE")
        r2 = m.get("R2")
        neg_preds = m.get("negative_predictions")

    return {
        "version": ACTIVE_MODEL_VERSION,
        "label": cfg["label"],
        "model_path": str(MODEL_PATH),
        "intel_path": str(INTELLIGENCE_PATH),
        "is_leak_free": ACTIVE_MODEL_VERSION == "phase3b_v1",
        "n_estimators": int(m.get("hyperparameters", {}).get("n_estimators", 0)),
        "train_rows": int(m.get("train_rows", 0)),
        "test_rows": int(m.get("test_rows", 0)),
        "encoded_features": int(m.get("encoded_feature_count", 0)),
        "mae": mae,
        "median_ae": medae,
        "rmse": rmse,
        "r2": r2,
        "negative_predictions": neg_preds,
        "sklearn_version": m.get("sklearn_version", "1.4.2 (legacy)"),
        "model_size_mb": m.get("model_size_mb"),
    }


# ============================================================================
# 0. SAFE NORMALIZATION & VALIDATION HELPERS
# ============================================================================
def normalize_bool_status(value: Any) -> str:
    """
    Safely normalize boolean-like values (bool, numpy bool, NaN, None, strings)
    into exactly one of: 'True', 'False', or 'Unknown'.

    Never treats NaN, None, empty string, or 'False' as truthy.
    """
    if value is None:
        return "Unknown"
    if isinstance(value, (bool, np.bool_)):
        return "True" if bool(value) else "False"
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return "Unknown"
        if float(value) == 1.0:
            return "True"
        if float(value) == 0.0:
            return "False"
        return "Unknown"
    if isinstance(value, (int, np.integer)):
        if int(value) == 1:
            return "True"
        if int(value) == 0:
            return "False"
        return "Unknown"

    text = str(value).strip().lower()
    if text in ("true", "1", "yes", "y", "registered"):
        return "True"
    if text in ("false", "0", "no", "n"):
        return "False"
    if text in ("", "nan", "none", "null", "na", "n/a", "unknown", "unverified"):
        return "Unknown"
    return "Unknown"


def format_rera_label(value: Any) -> str:
    """Return an honest human-readable RERA status label."""
    norm = normalize_bool_status(value)
    if norm == "True":
        return "RERA Listed"
    if norm == "False":
        return "Not RERA Registered"
    return "RERA Unknown"


def format_completion_label(value: Any) -> str:
    """Return an honest human-readable ready-to-move / completion status label."""
    norm = normalize_bool_status(value)
    if norm == "True":
        return "Ready to Move"
    if norm == "False":
        return "Under Construction"
    return "Status Unknown"


def _extract_valid_lat_lon(coords: Any) -> Tuple[Optional[float], Optional[float]]:
    """Extract finite (lat, lon) pair or (None, None) if missing/invalid."""
    lat, lon = None, None
    if isinstance(coords, dict):
        lat = coords.get("lat")
        lon = coords.get("lon")
    elif isinstance(coords, (list, tuple)) and len(coords) >= 2:
        lat, lon = coords[0], coords[1]

    if lat is None or lon is None:
        return None, None
    try:
        f_lat = float(lat)
        f_lon = float(lon)
    except (TypeError, ValueError):
        return None, None
    if not (math.isfinite(f_lat) and math.isfinite(f_lon)):
        return None, None
    # Basic sanity bounds for India
    if not (6.0 <= f_lat <= 38.0 and 68.0 <= f_lon <= 98.0):
        return None, None
    return f_lat, f_lon


def _safe_float(value: Any, field_name: str, default: Optional[float] = None) -> float:
    """Parse a finite float value or raise a clear ValueError."""
    if value is None or (isinstance(value, str) and value.strip() == ""):
        if default is not None:
            return default
        raise ValueError(f"{field_name} is required.")
    try:
        fval = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{field_name} must be a valid number (got {value!r}).")
    if not math.isfinite(fval):
        raise ValueError(f"{field_name} must be a finite number (got {value!r}).")
    return fval


# ============================================================================
# 1. RESOURCE LOADERS
# ============================================================================
def get_model_bundle() -> Dict[str, Any]:
    """Load and cache the tuned LightGBM bundle."""
    global _BUNDLE
    if _BUNDLE is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model bundle not found at: {MODEL_PATH}")
        bundle = joblib.load(str(MODEL_PATH))
        required_keys = {
            "model", "encoder", "location_mapping",
            "coordinate_medians", "numeric_columns", "categorical_columns",
        }
        missing = required_keys - set(bundle.keys())
        if missing:
            raise ValueError(f"Model bundle is missing required keys: {sorted(missing)}")
        _BUNDLE = bundle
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


GENERIC_LOCATION_NAMES = {"other", "unknown", "", "none", "nan", "n/a", "na"}


def get_city_coordinate_medians() -> Dict[str, Tuple[float, float]]:
    """
    Compute city-level median (lat, lon) strictly from non-generic localities
    (excluding pooled 'Other' / 'Unknown' labels) so missing locations never
    inherit cross-city or global medians.
    """
    global _CITY_COORD_MEDIANS
    if _CITY_COORD_MEDIANS is None:
        city_to_locs, loc_coords, _ = get_location_metadata()
        medians: Dict[str, Tuple[float, float]] = {}
        for city, locs in city_to_locs.items():
            lats, lons = [], []
            for loc in locs:
                if str(loc).strip().lower() in GENERIC_LOCATION_NAMES:
                    continue
                lat, lon = _extract_valid_lat_lon(loc_coords.get(loc))
                if lat is not None and lon is not None:
                    lats.append(lat)
                    lons.append(lon)
            if lats and lons:
                medians[city] = (float(np.median(lats)), float(np.median(lons)))
        _CITY_COORD_MEDIANS = medians
    return _CITY_COORD_MEDIANS


def resolve_coordinates(city: str, raw_location: str) -> Dict[str, Any]:
    """
    Resolve coordinates honestly with provenance metadata.
    Priority:
      1. Exact locality coordinates (excluding generic 'Other'/'Unknown', which pool all cities)
      2. City-level median coordinates (computed from valid non-generic localities)
      3. Parent metro median (e.g., 'Kolkata South' -> 'Kolkata')
      4. Training-time global median (model input only; flagged location_available=False)
    """
    _, loc_coords, coord_medians = get_location_metadata()
    city_medians = get_city_coordinate_medians()

    clean_city = str(city).strip()
    clean_loc = str(raw_location).strip()

    # 1. Exact locality (never trust pooled generic 'Other' or 'Unknown')
    if clean_loc.lower() not in GENERIC_LOCATION_NAMES:
        lat, lon = _extract_valid_lat_lon(loc_coords.get(clean_loc))
        if lat is not None and lon is not None:
            return {
                "model_lat": lat,
                "model_lon": lon,
                "lat_missing": 0.0,
                "lon_missing": 0.0,
                "display_lat": lat,
                "display_lon": lon,
                "imputed": False,
                "location_available": True,
                "coordinate_source": "locality_median",
                "coordinate_note": "Locality-level median coordinates from dataset.",
            }

    # 2. City-level median
    if clean_city in city_medians:
        lat, lon = city_medians[clean_city]
        return {
            "model_lat": lat,
            "model_lon": lon,
            "lat_missing": 1.0,
            "lon_missing": 1.0,
            "display_lat": lat,
            "display_lon": lon,
            "imputed": True,
            "location_available": True,
            "coordinate_source": "city_median",
            "coordinate_note": f"Approximate {clean_city} city-level median coordinates (exact locality coordinates unavailable).",
        }

    # 3. Parent metro fallback (e.g., Kolkata South/East/North/West/Central -> Kolkata)
    if clean_city.startswith("Kolkata ") and "Kolkata" in city_medians:
        lat, lon = city_medians["Kolkata"]
        return {
            "model_lat": lat,
            "model_lon": lon,
            "lat_missing": 1.0,
            "lon_missing": 1.0,
            "display_lat": lat,
            "display_lon": lon,
            "imputed": True,
            "location_available": True,
            "coordinate_source": "parent_city_median",
            "coordinate_note": f"Approximate Kolkata metro median coordinates (no exact coordinates for {clean_city}).",
        }

    # 4. Training-time global median (used for model input compatibility only; NEVER shown as a real pin)
    g_lat = float(coord_medians["Latitude"])
    g_lon = float(coord_medians["Longitude"])
    return {
        "model_lat": g_lat,
        "model_lon": g_lon,
        "lat_missing": 1.0,
        "lon_missing": 1.0,
        "display_lat": None,
        "display_lon": None,
        "imputed": True,
        "location_available": False,
        "coordinate_source": "global_median_model_only",
        "coordinate_note": (
            f"No geographic coordinates exist in the dataset for {clean_city}. "
            "Model inference used the training-time global median with missingness flags set to 1; "
            "no map pin is displayed."
        ),
    }


def get_locality_intelligence() -> Dict[str, Any]:
    """Load precomputed locality market intelligence and volatility benchmarks."""
    global _LOCALITY_INTELLIGENCE
    if _LOCALITY_INTELLIGENCE is None:
        if not INTELLIGENCE_PATH.exists():
            raise FileNotFoundError(f"Locality intelligence not found at: {INTELLIGENCE_PATH}")
        with open(INTELLIGENCE_PATH, "r", encoding="utf-8") as f:
            _LOCALITY_INTELLIGENCE = json.load(f)
    return _LOCALITY_INTELLIGENCE


def get_market_benchmarks(city: str, location: str) -> Dict[str, Any]:
    """
    Fetch actual precomputed city and locality price-per-sqft benchmarks.
    Never substitutes the predicted price or a made-up constant when missing.
    """
    clean_city = str(city).strip()
    clean_loc = str(location).strip()
    try:
        intel = get_locality_intelligence()
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {
            "locality_median_ppsqft": None,
            "locality_sample_count": 0,
            "city_median_ppsqft": None,
            "city_sample_count": 0,
            "benchmark_ppsqft": None,
            "benchmark_source": "unavailable",
        }

    key = f"{clean_city}::{clean_loc}"
    loc_info = intel.get("locality_stats", {}).get(key)
    city_info = intel.get("city_stats", {}).get(clean_city)

    loc_ppsqft = float(loc_info["median_price_per_sqft"]) if loc_info and loc_info.get("median_price_per_sqft") is not None else None
    loc_count = int(loc_info.get("sample_count", 0)) if loc_info else 0
    city_ppsqft = float(city_info["median_price_per_sqft"]) if city_info and city_info.get("median_price_per_sqft") is not None else None
    city_count = int(city_info.get("count", 0)) if city_info else 0

    if loc_ppsqft is not None and loc_ppsqft > 0:
        bench_ppsqft = loc_ppsqft
        bench_source = "locality"
    elif city_ppsqft is not None and city_ppsqft > 0:
        bench_ppsqft = city_ppsqft
        bench_source = "city"
    else:
        bench_ppsqft = None
        bench_source = "unavailable"

    return {
        "locality_median_ppsqft": round(loc_ppsqft, 2) if loc_ppsqft is not None else None,
        "locality_sample_count": loc_count,
        "city_median_ppsqft": round(city_ppsqft, 2) if city_ppsqft is not None else None,
        "city_sample_count": city_count,
        "benchmark_ppsqft": round(bench_ppsqft, 2) if bench_ppsqft is not None else None,
        "benchmark_source": bench_source,
    }


# ============================================================================
# 2. PROPERTY PRICE PREDICTION PIPELINE
# ============================================================================
def predict_property_price(property_dict: Dict[str, Any]) -> Dict[str, Any]:
    """
    Predict advertised listing price using the trained LightGBM model and exact training pipeline.

    Expected property_dict keys:
        - city (str)
        - location (str)
        - area_sqft (float, > 0)
        - bedrooms (int or float, >= 0)
        - property_type (str)
        - furnishing (str)
        - Property_status (str)
        - Property_building_status (str)
        - ready_to_move (str, bool, or None/NaN -> normalized to True/False/Unknown)
        - rera_registered (str, bool, or None/NaN -> normalized to True/False/Unknown)
    """
    if not isinstance(property_dict, dict):
        raise ValueError("property_dict must be a dictionary.")

    # Validate numeric inputs strictly before loading model
    area_sqft = _safe_float(property_dict.get("area_sqft", 1000.0), "area_sqft")
    if area_sqft <= 0:
        raise ValueError(f"area_sqft must be greater than 0 (got {area_sqft}).")

    bedrooms = _safe_float(property_dict.get("bedrooms", 2.0), "bedrooms")
    if bedrooms < 0 or bedrooms > 20:
        raise ValueError(f"bedrooms must be between 0 and 20 (got {bedrooms}).")

    city = str(property_dict.get("city", "") or "").strip()
    if not city:
        raise ValueError("city is required.")

    bundle = get_model_bundle()
    model = bundle["model"]
    encoder = bundle["encoder"]
    valid_locations = bundle["location_mapping"]
    num_cols = bundle["numeric_columns"]
    cat_cols = bundle["categorical_columns"]

    # 1. Normalize location for model vocabulary
    raw_location = str(property_dict.get("location", "Other") or "Other").strip()
    loc_for_model = raw_location if raw_location in valid_locations else "Other"

    # 2. Honest coordinate resolution (locality -> city median -> parent metro -> global model-only)
    coord_info = resolve_coordinates(city, raw_location)

    # 3. Normalize boolean-like categorical fields (fixes NaN / 'False' truthiness)
    rtm_str = normalize_bool_status(property_dict.get("ready_to_move", "Unknown"))
    rera_str = normalize_bool_status(property_dict.get("rera_registered", "Unknown"))

    # 4. Numeric row
    num_df = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "Latitude": coord_info["model_lat"],
        "Longitude": coord_info["model_lon"],
        "latitude_missing": coord_info["lat_missing"],
        "longitude_missing": coord_info["lon_missing"],
    }])[num_cols]

    # 5. Categorical row
    cat_df = pd.DataFrame([{
        "city": city,
        "location": loc_for_model,
        "property_type": str(property_dict.get("property_type", "Apartment") or "Apartment").strip(),
        "furnishing": str(property_dict.get("furnishing", "Unknown") or "Unknown").strip(),
        "Property_status": str(property_dict.get("Property_status", "Unknown") or "Unknown").strip(),
        "Property_building_status": str(property_dict.get("Property_building_status", "Unknown") or "Unknown").strip(),
        "ready_to_move": rtm_str,
        "rera_registered": rera_str,
    }])[cat_cols]

    # 6. Transform and Stack
    cat_encoded = encoder.transform(cat_df)
    X_pred = hstack([num_df.values, cat_encoded])

    # 7. Predict
    raw_model_price = float(model.predict(X_pred)[0])
    was_clamped = raw_model_price < 100000.0
    predicted_price = max(raw_model_price, 100000.0)  # Floor at Rs 1 Lakh to prevent negative outputs
    price_per_sqft = predicted_price / area_sqft

    # 8. Attach actual market benchmarks (None when unavailable — never fabricated)
    benchmarks = get_market_benchmarks(city, raw_location)

    return {
        "predicted_price": predicted_price,
        "raw_model_price": raw_model_price,
        "was_clamped_to_min": was_clamped,
        "formatted_price": format_currency(predicted_price),
        "price_per_sqft": price_per_sqft,
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "location_mapped": loc_for_model,
        "locality_median_ppsqft": benchmarks["locality_median_ppsqft"],
        "locality_sample_count": benchmarks["locality_sample_count"],
        "city_median_ppsqft": benchmarks["city_median_ppsqft"],
        "city_sample_count": benchmarks["city_sample_count"],
        "benchmark_ppsqft": benchmarks["benchmark_ppsqft"],
        "benchmark_source": benchmarks["benchmark_source"],
        "coordinates_used": {
            "latitude": coord_info["model_lat"],
            "longitude": coord_info["model_lon"],
            "display_latitude": coord_info["display_lat"],
            "display_longitude": coord_info["display_lon"],
            "imputed": coord_info["imputed"],
            "location_available": coord_info["location_available"],
            "coordinate_source": coord_info["coordinate_source"],
            "coordinate_note": coord_info["coordinate_note"],
        },
        "target_definition": "Estimated advertised listing price (not a registered transaction price).",
    }


# ============================================================================
# 3. HEURISTIC INVESTMENT RISK SCREENING ENGINE (Phase 6)
# ============================================================================
def calculate_risk_score(property_dict: Dict[str, Any], predicted_price: float) -> Dict[str, Any]:
    """
    Calculate a heuristic 0-100 Investment Risk Screening Score.
    NOTE: Weights and thresholds are rule-based heuristics — NOT a statistically
    calibrated probability of financial loss, fraud, default, or legal clearance.

    Score Breakdown:
    - Model Prediction Uncertainty (25 pts max)
    - Locality Price-per-sqft Volatility / CV (25 pts max)
    - RERA Registration Status (20 pts max)
    - Construction & Building Execution Status (20 pts max)
    - Furnishing / Liquidity Profile (10 pts max)
    """
    pred_val = _safe_float(predicted_price, "predicted_price")
    if pred_val <= 0:
        raise ValueError(f"predicted_price must be greater than 0 (got {pred_val}).")

    intel = get_locality_intelligence()
    city = str(property_dict.get("city", "") or "").strip()
    loc = str(property_dict.get("location", "Other") or "Other").strip()
    key = f"{city}::{loc}"

    loc_info = intel.get("locality_stats", {}).get(key)
    city_info = intel.get("city_stats", {}).get(city)
    city_err = intel.get("city_model_errors", {}).get(city)

    # -------------------------------------------------------------
    # Factor 1: Model Prediction Uncertainty (Max: 25)
    # -------------------------------------------------------------
    uncertainty_available = city_err is not None and city_err.get("Median_AE") is not None
    if uncertainty_available:
        city_med_ae = float(city_err["Median_AE"])
        expected_error_ratio = city_med_ae / max(pred_val, 500000.0)
        uncertainty_score = float(np.clip(expected_error_ratio * 70.0, 3.0, 25.0))
    else:
        city_med_ae = None
        uncertainty_score = 12.5  # Mid-scale neutral penalty when city error stats are missing

    # -------------------------------------------------------------
    # Factor 2: Locality Price-per-sqft Volatility / CV (Max: 25)
    # -------------------------------------------------------------
    if loc_info and loc_info.get("cv_volatility") is not None:
        cv = float(loc_info["cv_volatility"])
        volatility_source = "locality"
    elif city_info and city_info.get("median_price_per_sqft", 0) > 0:
        cv = float(city_info["std_price_per_sqft"]) / float(city_info["median_price_per_sqft"])
        volatility_source = "city"
    else:
        cv = None
        volatility_source = "unavailable"

    if cv is not None:
        volatility_score = float(np.clip((cv - 0.10) / 0.55 * 25.0, 4.0, 25.0))
    else:
        volatility_score = 12.5  # Neutral midpoint when dispersion data is unavailable

    # -------------------------------------------------------------
    # Factor 3: RERA Registration Status (Max: 20)
    # -------------------------------------------------------------
    rera_norm = normalize_bool_status(property_dict.get("rera_registered", "Unknown"))
    if rera_norm == "True":
        rera_score = 4.0
    elif rera_norm == "False":
        rera_score = 20.0
    else:
        rera_score = 12.0  # Unknown / not reported in listing

    # -------------------------------------------------------------
    # Factor 4: Construction & Building Execution (Max: 20)
    # -------------------------------------------------------------
    prop_status = str(property_dict.get("Property_status", "Unknown") or "Unknown").strip().lower()
    bldg_status = str(property_dict.get("Property_building_status", "Unknown") or "Unknown").strip().upper()
    rtm_norm = normalize_bool_status(property_dict.get("ready_to_move", "Unknown"))

    construction_score = 4.0
    if "under construction" in prop_status or rtm_norm == "False":
        construction_score += 8.0
    elif rtm_norm == "Unknown" and "ready" not in prop_status:
        construction_score += 4.0  # Moderate uncertainty when completion status is unknown

    if bldg_status == "INACTIVE":
        construction_score += 8.0
    elif bldg_status in ("UNVERIFIED", "UNKNOWN"):
        construction_score += 5.0

    construction_score = min(construction_score, 20.0)

    # -------------------------------------------------------------
    # Factor 5: Liquidity & Property Specification (Max: 10)
    # -------------------------------------------------------------
    furnishing = str(property_dict.get("furnishing", "Unknown") or "Unknown").strip().lower()
    bedrooms = _safe_float(property_dict.get("bedrooms", 2.0), "bedrooms", default=2.0)

    liquidity_score = 2.0
    if furnishing in ("unknown", "unfurnished"):
        liquidity_score += 3.0
    if bedrooms > 4 or bedrooms == 0:
        liquidity_score += 3.0
    liquidity_score = min(liquidity_score, 10.0)

    # Total Composite Screening Score (0 - 100)
    total_risk_score = round(
        uncertainty_score + volatility_score + rera_score + construction_score + liquidity_score, 1
    )
    total_risk_score = min(max(total_risk_score, 5.0), 98.0)

    # Risk Tier Classification
    if total_risk_score <= 35.0:
        risk_category = "LOW RISK"
        risk_color = "#28a745"
        risk_summary = (
            "Lower heuristic screening score. Reported listing attributes indicate relatively "
            "lower dispersion, RERA listing status, and/or completed construction."
        )
    elif total_risk_score <= 65.0:
        risk_category = "MODERATE RISK"
        risk_color = "#ffc107"
        risk_summary = (
            "Moderate heuristic screening score. Review market price dispersion, construction "
            "status, and any missing listing attributes carefully."
        )
    else:
        risk_category = "HIGH RISK"
        risk_color = "#dc3545"
        risk_summary = (
            "Elevated heuristic screening score driven by high volatility, missing/absent RERA "
            "status, construction uncertainty, or higher relative model error."
        )

    factors = [
        {"factor": "Model Prediction Uncertainty", "score": round(uncertainty_score, 1), "max": 25, "impact": "High" if uncertainty_score > 15 else ("Moderate" if uncertainty_score > 9 else "Low")},
        {"factor": "Locality Price Volatility", "score": round(volatility_score, 1), "max": 25, "impact": "High" if volatility_score > 15 else ("Moderate" if volatility_score > 9 else "Low")},
        {"factor": "RERA Registration Status", "score": round(rera_score, 1), "max": 20, "impact": "High" if rera_score > 12 else ("Moderate" if rera_score > 8 else "Low")},
        {"factor": "Construction / Project Execution", "score": round(construction_score, 1), "max": 20, "impact": "High" if construction_score > 12 else ("Moderate" if construction_score > 8 else "Low")},
        {"factor": "Liquidity & Specification", "score": round(liquidity_score, 1), "max": 10, "impact": "High" if liquidity_score > 7 else ("Moderate" if liquidity_score > 4 else "Low")},
    ]

    return {
        "risk_score": total_risk_score,
        "risk_category": risk_category,
        "risk_color": risk_color,
        "risk_summary": risk_summary,
        "factor_breakdown": factors,
        "locality_cv": round(cv, 3) if cv is not None else None,
        "volatility_source": volatility_source,
        "city_median_ae": round(city_med_ae, 2) if city_med_ae is not None else None,
        "uncertainty_data_available": uncertainty_available,
        "rera_status_normalized": rera_norm,
        "ready_to_move_normalized": rtm_norm,
        "methodology_note": (
            "Heuristic rule-based screening indicator (0-100) using hand-assigned weights. "
            "It is NOT a calibrated probability of financial loss, legal clearance, or builder verification."
        ),
    }


# ============================================================================
# 4. ILLUSTRATIVE FUTURE PRICE SCENARIO ENGINE (Phase 5)
# ============================================================================
def estimate_future_trends(city: str, location: str, current_price: float, years: int = 3) -> Dict[str, Any]:
    """
    Generate illustrative 1..N year compounding scenarios using rule-based
    locality demand-tier growth assumptions bounded by cross-sectional listing dispersion.

    IMPORTANT: Because the underlying dataset is a cross-sectional listing snapshot
    (not historical longitudinal sales), these are assumption-based scenarios —
    NOT empirically validated price forecasts.
    """
    curr_val = _safe_float(current_price, "current_price")
    if curr_val <= 0:
        raise ValueError(f"current_price must be greater than 0 (got {curr_val}).")
    if years < 1 or years > 10:
        raise ValueError(f"years must be between 1 and 10 (got {years}).")

    intel = get_locality_intelligence()
    key = f"{city}::{location}"
    loc_info = intel.get("locality_stats", {}).get(key)

    if loc_info:
        cagr = float(loc_info.get("estimated_annual_cagr", 0.075))
        profile = loc_info.get("trend_profile", "Moderate Urban Growth")
        sample_size = int(loc_info.get("sample_count", 0))
        cv = float(loc_info.get("cv_volatility", 0.25))
        cagr_source = "rule_based_tier"
    else:
        cagr = 0.072  # Illustrative metro benchmark assumption when locality stats absent
        profile = "Illustrative Default Assumption"
        sample_size = 0
        cv = 0.25
        cagr_source = "default_assumption"

    if sample_size >= 100:
        confidence = "Moderate (High Cross-Sectional Listing Count)"
    elif sample_size >= 25:
        confidence = "Low-Moderate (Limited Listing Count)"
    else:
        confidence = "Illustrative Only (Insufficient Locality Listings)"

    projections = []
    for yr in range(1, years + 1):
        base_val = curr_val * ((1.0 + cagr) ** yr)
        band_spread = (cv * 0.35) * math.sqrt(yr)
        bear_val = max(base_val * (1.0 - band_spread), 0.0)
        bull_val = base_val * (1.0 + band_spread)

        projections.append({
            "year": yr,
            "period": f"Year {yr} ({2026 + yr})",
            "base_price": round(base_val, 2),
            "bear_price": round(bear_val, 2),
            "bull_price": round(bull_val, 2),
            "band_spread_pct": round(band_spread * 100.0, 1),
            "formatted_base": format_currency(base_val),
            "formatted_range": f"{format_currency(bear_val)} - {format_currency(bull_val)}",
            "projected_growth_pct": round(((base_val - curr_val) / curr_val) * 100.0, 1),
        })

    return {
        "city": city,
        "location": location,
        "annual_cagr_pct": round(cagr * 100.0, 2),
        "cagr_source": cagr_source,
        "cv_used": round(cv, 3),
        "trend_profile": profile,
        "sample_size": sample_size,
        "confidence_level": confidence,
        "scenario_label": "Illustrative Assumption-Based Scenario (Not a Validated Forecast)",
        "band_label": "Dispersion Band (±35% × Locality CV × √Year)",
        "projections": projections,
        "methodology": (
            "Applies rule-based annual growth tier assumptions (5.5%, 6.5%, 7.8%, or 8.8%) "
            "derived from locality-vs-city median price ratios, bounded by cross-sectional "
            "listing price dispersion (CV). Not trained on historical time-series data."
        ),
    }


# ============================================================================
# 5. PROPERTY COMPARISON & DECISION ENGINE (Phase 8)
# ============================================================================
def evaluate_investment_decision(
    property_dict: Dict[str, Any],
    predicted_price: float,
    risk_data: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Generate BUY / HOLD / AVOID heuristic recommendation based on:
    - Predicted rate-per-sqft relative to actual locality/city median benchmark
    - Composite heuristic risk screening score
    """
    pred_val = _safe_float(predicted_price, "predicted_price")
    area_sqft = _safe_float(property_dict.get("area_sqft", 1000.0), "area_sqft")
    if area_sqft <= 0:
        raise ValueError(f"area_sqft must be greater than 0 (got {area_sqft}).")

    city = str(property_dict.get("city", "") or "").strip()
    loc = str(property_dict.get("location", "Other") or "Other").strip()
    prop_ppsqft = pred_val / area_sqft
    risk_score = float(risk_data["risk_score"])

    benchmarks = get_market_benchmarks(city, loc)
    benchmark_ppsqft = benchmarks["benchmark_ppsqft"]
    benchmark_source = benchmarks["benchmark_source"]
    bench_label = f"{benchmark_source} median" if benchmark_source in ("locality", "city") else "market benchmark"

    t = DECISION_THRESHOLDS

    if benchmark_ppsqft is None or benchmark_ppsqft <= 0:
        recommendation = "HOLD"
        rec_color = "#ffc107"
        price_ratio = None
        pct_vs_bench = None
        rationale = (
            f"Insufficient benchmark data for {loc}, {city} to judge relative pricing. "
            f"Heuristic risk score is {risk_score}/100; conduct independent comparable checks before deciding."
        )
    else:
        price_ratio = prop_ppsqft / benchmark_ppsqft
        pct_vs_bench = round((price_ratio - 1.0) * 100.0, 1)

        if pct_vs_bench < 0:
            gap_phrase = f"{abs(pct_vs_bench):.1f}% below {bench_label}"
        elif pct_vs_bench > 0:
            gap_phrase = f"{pct_vs_bench:.1f}% above {bench_label}"
        else:
            gap_phrase = f"in line with {bench_label}"

        if risk_score > t["avoid_risk_gt"]:
            recommendation = "AVOID"
            rec_color = "#dc3545"
            rationale = (
                f"Elevated heuristic risk score ({risk_score}/100, above {t['avoid_risk_gt']:.0f}) "
                f"due to compliance status, execution uncertainty, or market dispersion ({gap_phrase})."
            )
        elif price_ratio > t["avoid_ratio_gt"] and risk_score > t["avoid_ratio_risk_gt"]:
            recommendation = "AVOID"
            rec_color = "#dc3545"
            rationale = (
                f"Predicted unit rate is {gap_phrase} (ratio {price_ratio:.2f}x > {t['avoid_ratio_gt']:.2f}x) "
                f"with elevated risk ({risk_score}/100 > {t['avoid_ratio_risk_gt']:.0f})."
            )
        elif price_ratio <= t["buy_ratio_lte"] and risk_score <= t["buy_risk_lte"]:
            recommendation = "BUY"
            rec_color = "#28a745"
            rationale = (
                f"Competitive modeled unit rate ({gap_phrase}, ratio {price_ratio:.2f}x <= {t['buy_ratio_lte']:.2f}x) "
                f"combined with lower heuristic risk ({risk_score}/100 <= {t['buy_risk_lte']:.0f})."
            )
        elif risk_score <= t["buy_low_risk_lte"] and price_ratio <= t["buy_low_risk_ratio_lte"]:
            recommendation = "BUY"
            rec_color = "#28a745"
            rationale = (
                f"Low heuristic risk profile ({risk_score}/100 <= {t['buy_low_risk_lte']:.0f}) "
                f"with moderate pricing ({gap_phrase}, ratio {price_ratio:.2f}x <= {t['buy_low_risk_ratio_lte']:.2f}x)."
            )
        else:
            recommendation = "HOLD"
            rec_color = "#ffc107"
            rationale = (
                f"Mixed profile: modeled rate is {gap_phrase} "
                f"(Rs {prop_ppsqft:,.0f}/sq.ft vs Rs {benchmark_ppsqft:,.0f}/sq.ft {bench_label}, ratio {price_ratio:.2f}x) "
                f"with risk score {risk_score}/100. Verify comparable sales and negotiate before committing."
            )

    return {
        "recommendation": recommendation,
        "recommendation_color": rec_color,
        "rationale": rationale,
        "property_price_per_sqft": round(prop_ppsqft, 1),
        "locality_median_price_per_sqft": round(benchmark_ppsqft, 1) if benchmark_ppsqft is not None else None,
        "benchmark_source": benchmark_source,
        "has_benchmark": benchmark_ppsqft is not None and benchmark_ppsqft > 0,
        "valuation_gap_ratio": round(price_ratio, 3) if price_ratio is not None else None,
        "valuation_vs_locality_pct": pct_vs_bench,
        "risk_score": risk_score,
        "decision_thresholds": dict(t),
    }


def compare_properties(prop_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Compare multiple properties side-by-side with full prediction, risk, trend, and decision output."""
    if not prop_list:
        return []
    results = []
    for idx, prop in enumerate(prop_list, 1):
        pred = predict_property_price(prop)
        risk = calculate_risk_score(prop, pred["predicted_price"])
        trend = estimate_future_trends(prop.get("city", ""), prop.get("location", "Other"), pred["predicted_price"])
        decision = evaluate_investment_decision(prop, pred["predicted_price"], risk)

        results.append({
            "id": f"Property {idx}",
            "property": prop,
            "prediction": pred,
            "risk": risk,
            "trend": trend,
            "decision": decision,
        })
    return results


# ============================================================================
# 5B. MODEL EXPLANATION (NATIVE LIGHTGBM TREESHAP) & COMPARABLE LISTINGS
# ============================================================================
def explain_property_prediction(property_dict: Dict[str, Any], top_n: int = 8) -> Dict[str, Any]:
    """
    Explain a property prediction from the active LightGBM model with an explicit
    mathematical additivity check.

    1. Attempts exact local TreeSHAP via LightGBM pred_contrib=True.
    2. Verifies sum(contributions) + base_value == raw_model_price within tolerance.
       (Known LightGBM issue: L1 / regression_l1 deep trees can produce numerically
       corrupted TreeSHAP values; checking additivity prevents showing bogus outputs.)
    3. If additivity fails, falls back transparently to active-model local sensitivity
       analysis (real counterfactual model predictions varying one input at a time).
    """
    bundle = get_model_bundle()
    model = bundle["model"]
    encoder = bundle["encoder"]
    valid_locations = bundle["location_mapping"]
    num_cols = bundle["numeric_columns"]
    cat_cols = bundle["categorical_columns"]
    feature_names = bundle.get("feature_names")

    area_sqft = _safe_float(property_dict.get("area_sqft", 1000.0), "area_sqft")
    bedrooms = _safe_float(property_dict.get("bedrooms", 2.0), "bedrooms")
    city = str(property_dict.get("city", "") or "").strip()
    raw_location = str(property_dict.get("location", "Other") or "Other").strip()
    loc_for_model = raw_location if raw_location in valid_locations else "Other"
    coord_info = resolve_coordinates(city, raw_location)

    clean_prop = {
        "city": city,
        "location": raw_location,
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "property_type": str(property_dict.get("property_type", "Apartment") or "Apartment").strip(),
        "furnishing": str(property_dict.get("furnishing", "Unknown") or "Unknown").strip(),
        "Property_status": str(property_dict.get("Property_status", "Unknown") or "Unknown").strip(),
        "Property_building_status": str(property_dict.get("Property_building_status", "Unknown") or "Unknown").strip(),
        "ready_to_move": normalize_bool_status(property_dict.get("ready_to_move", "Unknown")),
        "rera_registered": normalize_bool_status(property_dict.get("rera_registered", "Unknown")),
    }

    num_df = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "Latitude": coord_info["model_lat"],
        "Longitude": coord_info["model_lon"],
        "latitude_missing": coord_info["lat_missing"],
        "longitude_missing": coord_info["lon_missing"],
    }])[num_cols]

    cat_df = pd.DataFrame([{
        "city": city,
        "location": loc_for_model,
        "property_type": clean_prop["property_type"],
        "furnishing": clean_prop["furnishing"],
        "Property_status": clean_prop["Property_status"],
        "Property_building_status": clean_prop["Property_building_status"],
        "ready_to_move": clean_prop["ready_to_move"],
        "rera_registered": clean_prop["rera_registered"],
    }])[cat_cols]

    X_pred = hstack([num_df.values, encoder.transform(cat_df)]).tocsr()
    raw_pred = float(model.predict(X_pred)[0])

    # Attempt exact TreeSHAP and verify additivity
    raw_contribs = model.predict(X_pred, pred_contrib=True)
    if hasattr(raw_contribs, "toarray"):
        raw_contribs = raw_contribs.toarray()
    contribs = np.asarray(raw_contribs, dtype=np.float64).reshape(-1)
    contrib_sum = float(np.sum(contribs))
    base_value = float(contribs[-1])
    tol = max(100.0, abs(raw_pred) * 1e-3)

    if math.isfinite(contrib_sum) and abs(contrib_sum - raw_pred) <= tol:
        feat_contribs = contribs[:-1]
        if not feature_names or len(feature_names) != len(feat_contribs):
            feature_names = num_cols + list(encoder.get_feature_names_out(cat_cols))

        rows = []
        for name, val in zip(feature_names, feat_contribs):
            if abs(float(val)) > 1.0:
                rows.append({
                    "feature": str(name),
                    "contribution_inr": float(val),
                    "contribution_lakh": round(float(val) / 1e5, 2),
                    "direction": "Increases Estimate" if val > 0 else "Decreases Estimate",
                })
        rows.sort(key=lambda r: abs(r["contribution_inr"]), reverse=True)
        return {
            "method": "Exact LightGBM TreeSHAP (pred_contrib=True)",
            "model_version": ACTIVE_MODEL_VERSION,
            "verified_exact": True,
            "shap_check_failed": False,
            "base_value_inr": base_value,
            "formatted_base_value": format_currency(base_value),
            "raw_prediction_inr": contrib_sum,
            "formatted_raw_prediction": format_currency(max(contrib_sum, 0.0)),
            "top_contributions": rows[:top_n],
            "note": "Exact additive decomposition of the raw model output relative to the training baseline value. Separate from market benchmark comparisons.",
        }

    # Fallback: genuine one-at-a-time local sensitivity using the active model
    # (never returns corrupted L1 TreeSHAP numbers)
    def _raw_predict(mod_prop: Dict[str, Any]) -> float:
        c_info = resolve_coordinates(mod_prop["city"], mod_prop["location"])
        l_mod = mod_prop["location"] if mod_prop["location"] in valid_locations else "Other"
        ndf = pd.DataFrame([{
            "area_sqft": float(mod_prop["area_sqft"]),
            "bedrooms": float(mod_prop["bedrooms"]),
            "Latitude": c_info["model_lat"],
            "Longitude": c_info["model_lon"],
            "latitude_missing": c_info["lat_missing"],
            "longitude_missing": c_info["lon_missing"],
        }])[num_cols]
        cdf = pd.DataFrame([{
            "city": mod_prop["city"],
            "location": l_mod,
            "property_type": mod_prop["property_type"],
            "furnishing": mod_prop["furnishing"],
            "Property_status": mod_prop["Property_status"],
            "Property_building_status": mod_prop["Property_building_status"],
            "ready_to_move": mod_prop["ready_to_move"],
            "rera_registered": mod_prop["rera_registered"],
        }])[cat_cols]
        return float(model.predict(hstack([ndf.values, encoder.transform(cdf)]).tocsr())[0])

    scenarios = [
        (f"Area +10% ({area_sqft * 1.10:,.0f} sq.ft)", {**clean_prop, "area_sqft": area_sqft * 1.10}),
        (f"Area -10% ({max(area_sqft * 0.90, 100.0):,.0f} sq.ft)", {**clean_prop, "area_sqft": max(area_sqft * 0.90, 100.0)}),
        (f"Bedrooms +1 ({min(bedrooms + 1, 10):.0f} BHK)", {**clean_prop, "bedrooms": min(bedrooms + 1, 10)}),
    ]
    if bedrooms > 1:
        scenarios.append((f"Bedrooms -1 ({bedrooms - 1:.0f} BHK)", {**clean_prop, "bedrooms": bedrooms - 1}))
    if clean_prop["location"] != "Other":
        scenarios.append(("Generic City Location ('Other')", {**clean_prop, "location": "Other"}))
    alt_furn = "Unfurnished" if clean_prop["furnishing"] != "Unfurnished" else "Furnished"
    scenarios.append((f"Furnishing -> {alt_furn}", {**clean_prop, "furnishing": alt_furn}))
    alt_rera = "False" if clean_prop["rera_registered"] == "True" else "True"
    scenarios.append((f"RERA -> {alt_rera}", {**clean_prop, "rera_registered": alt_rera}))
    alt_rtm = "False" if clean_prop["ready_to_move"] == "True" else "True"
    scenarios.append((f"Ready to Move -> {alt_rtm}", {**clean_prop, "ready_to_move": alt_rtm}))

    rows = []
    for label, mod_p in scenarios:
        delta = _raw_predict(mod_p) - raw_pred
        rows.append({
            "feature": label,
            "contribution_inr": float(delta),
            "contribution_lakh": round(float(delta) / 1e5, 2),
            "direction": "Increases Estimate" if delta > 0 else "Decreases Estimate",
        })
    rows.sort(key=lambda r: abs(r["contribution_inr"]), reverse=True)

    return {
        "method": "Active-Model Local Sensitivity (What-If Deltas)",
        "model_version": ACTIVE_MODEL_VERSION,
        "verified_exact": False,
        "shap_check_failed": True,
        "base_value_inr": raw_pred,
        "formatted_base_value": format_currency(max(raw_pred, 0.0)),
        "raw_prediction_inr": raw_pred,
        "formatted_raw_prediction": format_currency(max(raw_pred, 0.0)),
        "top_contributions": rows[:top_n],
        "note": (
            "LightGBM's built-in TreeSHAP (pred_contrib=True) failed its mathematical additivity check "
            "on this L1-loss model (known LightGBM numerical quirk), so corrupted SHAP values were suppressed. "
            "Bars show genuine one-at-a-time what-if price changes from the active model relative to your property."
        ),
    }


def find_comparable_listings(
    property_dict: Dict[str, Any],
    listings_df: pd.DataFrame,
    max_results: int = 6,
) -> Dict[str, Any]:
    """
    Find genuine comparable advertised listings from the provided dataset DataFrame.
    Prioritizes same city & locality, similar area (±30%), bedrooms (±1), and property type.
    Never fabricates listings.
    """
    if listings_df is None or listings_df.empty:
        return {"comparables": pd.DataFrame(), "scope": "unavailable", "match_note": "No listing dataset available."}

    city = str(property_dict.get("city", "") or "").strip()
    loc = str(property_dict.get("location", "") or "").strip()
    ptype = str(property_dict.get("property_type", "Apartment") or "Apartment").strip()
    area = _safe_float(property_dict.get("area_sqft", 1000.0), "area_sqft", default=1000.0)
    bhk = _safe_float(property_dict.get("bedrooms", 2.0), "bedrooms", default=2.0)

    df = listings_df[listings_df["city"].astype(str).str.strip() == city].copy()
    if df.empty:
        return {"comparables": pd.DataFrame(), "scope": "none", "match_note": f"No sample listings found in {city}."}

    # Compute transparent similarity distance (lower = more similar)
    df["_same_loc"] = (df["location"].astype(str).str.strip().str.lower() == loc.lower()).astype(int)
    df["_same_type"] = (df["property_type"].astype(str).str.strip().str.lower() == ptype.lower()).astype(int)
    df["_area_diff_pct"] = (df["area_sqft"] - area).abs() / max(area, 1.0)
    df["_bhk_diff"] = (df["bedrooms"] - bhk).abs()

    # Try strict locality matches first, then city-wide fallback
    loc_matches = df[(df["_same_loc"] == 1) & (df["_area_diff_pct"] <= 0.45)]
    if len(loc_matches) >= 2:
        pool = loc_matches.copy()
        scope = "locality"
        note = f"Comparable sample listings in {loc}, {city} (within ±45% area)."
    else:
        city_matches = df[(df["_area_diff_pct"] <= 0.35) & (df["_bhk_diff"] <= 1)]
        if len(city_matches) >= 2:
            pool = city_matches.copy()
            scope = "city"
            note = f"Insufficient direct matches in {loc}; showing similar sample listings across {city} (within ±35% area, ±1 BHK)."
        else:
            pool = df.copy()
            scope = "city_broad"
            note = f"Broad sample comparison across {city} (closest available listings)."

    pool["_score"] = (
        (1 - pool["_same_loc"]) * 3.0
        + (1 - pool["_same_type"]) * 1.5
        + pool["_area_diff_pct"] * 2.0
        + pool["_bhk_diff"] * 0.8
    )
    pool = pool.sort_values("_score", ascending=True).head(max_results)

    keep_cols = [c for c in ["property_id", "city", "location", "property_type", "bedrooms", "area_sqft", "price", "price_per_sqft", "furnishing", "ready_to_move", "rera_registered"] if c in pool.columns]
    return {
        "comparables": pool[keep_cols].reset_index(drop=True),
        "scope": scope,
        "match_note": note,
    }


# ============================================================================
# 6. UTILITY HELPERS
# ============================================================================
def format_currency(amount: float) -> str:
    """Format numerical value to human-readable Indian currency string."""
    if amount is None or not math.isfinite(float(amount)):
        return "N/A"
    amount = float(amount)
    sign = "-" if amount < 0 else ""
    abs_amt = abs(amount)
    if abs_amt >= 10000000:
        return f"{sign}₹ {abs_amt / 10000000:.2f} Cr"
    elif abs_amt >= 100000:
        return f"{sign}₹ {abs_amt / 100000:.2f} Lakh"
    else:
        return f"{sign}₹ {abs_amt:,.0f}"
