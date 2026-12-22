"""
demo_predict.py  -  Interactive Real Estate Price Predictor
Loads models/lightgbm_tuned_bundle.joblib and prompts the user to enter
a property description, then predicts the price using the EXACT same
preprocessing pipeline used during training.

Works when launched from the project root:
    python demo\\demo_predict.py

Or from inside the demo directory:
    python demo_predict.py
"""

# -- Standard library --------------------------------------------------------
import sys
import json
import warnings
from pathlib import Path

# -- Third-party -------------------------------------------------------------
import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

warnings.filterwarnings("ignore", category=UserWarning)

# ============================================================================
# 0.  PATH RESOLUTION
#     demo_predict.py always lives inside <ProjectRoot>/demo/
#     so the project root is always one level up from this script's directory.
# ============================================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

MODEL_PATH = PROJECT_ROOT / "models" / "lightgbm_tuned_bundle.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "processed" / "baseline_features_imputed.csv"
METADATA_PATH = PROJECT_ROOT / "results" / "location_metadata.json"

# ============================================================================
# 1.  LOAD MODEL BUNDLE  (done once; not reloaded between predictions)
# ============================================================================

BANNER = "=" * 66

def load_bundle():
    """Load the tuned LightGBM bundle from disk."""
    if not MODEL_PATH.exists():
        print(f"\n[ERROR] Model not found: {MODEL_PATH}")
        print("  Make sure you run this script from the project root or the demo/ folder.")
        sys.exit(1)

    print(BANNER)
    print("  REAL ESTATE PRICE PREDICTOR  -  LightGBM Tuned Model")
    print(BANNER)
    print(f"  Loading model from: {MODEL_PATH}")

    bundle = joblib.load(str(MODEL_PATH))

    required_keys = {"model", "encoder", "location_mapping",
                     "coordinate_medians", "numeric_columns", "categorical_columns"}
    missing = required_keys - set(bundle.keys())
    if missing:
        print(f"[ERROR] Bundle is missing keys: {missing}")
        sys.exit(1)

    print("  Model loaded successfully.\n")
    return bundle


# ============================================================================
# 2.  LOAD LOCATION METADATA  (city->locations, location->coordinates)
# ============================================================================

def load_location_metadata(bundle):
    """
    Build city->location list and location->coordinates lookup.
    Priority:
      1. results/location_metadata.json   (pre-computed, fast)
      2. Re-derive from baseline_features_imputed.csv  (fallback)
    """
    location_mapping = bundle["location_mapping"]   # Index / set of valid locs
    coord_medians    = bundle["coordinate_medians"]  # global fallback

    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            meta = json.load(f)
        city_to_locs = {c: locs for c, locs in meta["city_to_locations"].items() if locs}
        loc_coords   = meta.get("location_coordinates", {})
        return city_to_locs, loc_coords, coord_medians

    # -- Fallback: derive from CSV -------------------------------------------
    print("  [INFO] location_metadata.json not found; reading from CSV (may be slow)...")
    if not DATA_PATH.exists():
        print(f"[ERROR] Data file not found: {DATA_PATH}")
        sys.exit(1)

    df = pd.read_csv(str(DATA_PATH), low_memory=False,
                     usecols=["city", "location", "Latitude", "Longitude"])

    valid = set(location_mapping)
    df_valid = df[df["location"].isin(valid)].copy()

    city_to_locs = {}
    for city, grp in df_valid.groupby("city"):
        locs = sorted(grp["location"].dropna().unique().tolist())
        if locs:
            city_to_locs[city] = locs

    coord_df = df.groupby("location")[["Latitude", "Longitude"]].median()
    loc_coords = {}
    for loc in valid:
        if loc in coord_df.index:
            row = coord_df.loc[loc]
            lat = None if pd.isna(row["Latitude"])  else float(row["Latitude"])
            lon = None if pd.isna(row["Longitude"]) else float(row["Longitude"])
        else:
            lat, lon = None, None
        loc_coords[loc] = {"lat": lat, "lon": lon}

    return city_to_locs, loc_coords, coord_medians


# ============================================================================
# 3.  INPUT HELPERS
# ============================================================================

def _prompt_choice(prompt_text, options, allow_quit=True):
    """
    Display a numbered menu and return the chosen value.
    Press Q to quit.
    """
    print(f"\n{prompt_text}")
    for idx, opt in enumerate(options, 1):
        print(f"  {idx:>3}. {opt}")
    if allow_quit:
        print("    Q. Quit")

    while True:
        raw = input("  Enter number: ").strip()
        if allow_quit and raw.upper() == "Q":
            print("\nGoodbye!")
            sys.exit(0)
        if raw.isdigit():
            n = int(raw)
            if 1 <= n <= len(options):
                return options[n - 1]
        print(f"  [!] Please enter a number between 1 and {len(options)}.")


def _prompt_float(prompt_text, min_val=None, max_val=None):
    """Prompt for a float with optional range validation."""
    while True:
        raw = input(f"  {prompt_text}: ").strip()
        try:
            val = float(raw)
        except ValueError:
            print("  [!] Please enter a valid number.")
            continue
        if min_val is not None and val < min_val:
            print(f"  [!] Value must be >= {min_val}.")
            continue
        if max_val is not None and val > max_val:
            print(f"  [!] Value must be <= {max_val}.")
            continue
        return val


def _prompt_int(prompt_text, min_val=None, max_val=None):
    """Prompt for an integer with optional range validation."""
    while True:
        raw = input(f"  {prompt_text}: ").strip()
        try:
            val = int(raw)
        except ValueError:
            print("  [!] Please enter a whole number.")
            continue
        if min_val is not None and val < min_val:
            print(f"  [!] Value must be >= {min_val}.")
            continue
        if max_val is not None and val > max_val:
            print(f"  [!] Value must be <= {max_val}.")
            continue
        return val


# ============================================================================
# 4.  COLLECT USER INPUT
# ============================================================================

# Known categories (from encoder inspection / training data)
PROPERTY_TYPES = [
    "Apartment",
    "Apartment Land",
    "Independent Floor",
    "Independent House",
    "Independent House/Villa",
    "Independent/Builder Floor",
    "Residential Plot",
    "Villa",
]

FURNISHING_OPTIONS = ["Furnished", "Semi-Furnished", "Unfurnished", "Unknown"]

PROPERTY_STATUS_OPTIONS = ["Ready to move", "Under Construction", "Unknown"]

BUILDING_STATUS_OPTIONS = ["ACTIVE", "INACTIVE", "UNVERIFIED", "Unknown"]

BOOL_OPTIONS = ["True", "False", "Unknown"]


def collect_property(city_to_locs, loc_coords, coord_medians):
    """
    Interactively collect all raw features needed for prediction.
    Returns a dict matching the raw input schema expected by the pipeline.
    """
    print(f"\n{'─' * 66}")
    print("  ENTER PROPERTY DETAILS")
    print(f"{'─' * 66}")

    # -- City ----------------------------------------------------------------
    cities = sorted(city_to_locs.keys())
    city = _prompt_choice(
        f"Select City  [{len(cities)} available]:", cities
    )

    # -- Location (filtered by city) -----------------------------------------
    locations = city_to_locs[city]
    location = _prompt_choice(
        f"Select Location in {city}  [{len(locations)} available]:", locations
    )

    # -- Area ----------------------------------------------------------------
    area = _prompt_float(
        "Property Area (sq ft)  [e.g. 1200]",
        min_val=1.0, max_val=10_000_000.0
    )

    # -- Bedrooms ------------------------------------------------------------
    bedrooms = _prompt_int(
        "Number of Bedrooms  [0-15, 0 for studio/plot]",
        min_val=0, max_val=15
    )

    # -- Property Type -------------------------------------------------------
    property_type = _prompt_choice(
        "Select Property Type:", PROPERTY_TYPES
    )

    # -- Furnishing ----------------------------------------------------------
    furnishing = _prompt_choice(
        "Select Furnishing Status:", FURNISHING_OPTIONS
    )

    # -- Property Status -----------------------------------------------------
    prop_status = _prompt_choice(
        "Select Property Status:", PROPERTY_STATUS_OPTIONS
    )

    # -- Building Status -----------------------------------------------------
    bldg_status = _prompt_choice(
        "Select Building Status:", BUILDING_STATUS_OPTIONS
    )

    # -- Ready to Move -------------------------------------------------------
    ready_to_move = _prompt_choice(
        "Ready to Move?", BOOL_OPTIONS
    )

    # -- RERA Registered -----------------------------------------------------
    rera = _prompt_choice(
        "RERA Registered?", BOOL_OPTIONS
    )

    # -- Coordinates: derive from location lookup, else global median --------
    coord_info = loc_coords.get(location, {})
    lat = coord_info.get("lat")
    lon = coord_info.get("lon")

    lat_missing = 0
    lon_missing = 0

    if lat is None or (isinstance(lat, float) and np.isnan(lat)):
        lat = coord_medians["Latitude"]
        lat_missing = 1
    if lon is None or (isinstance(lon, float) and np.isnan(lon)):
        lon = coord_medians["Longitude"]
        lon_missing = 1

    return {
        # Raw categorical inputs
        "city":                     city,
        "location":                 location,
        "property_type":            property_type,
        "furnishing":               furnishing,
        "Property_status":          prop_status,
        "Property_building_status": bldg_status,
        "ready_to_move":            ready_to_move,
        "rera_registered":          rera,
        # Raw numeric inputs
        "area_sqft":                area,
        "bedrooms":                 bedrooms,
        # Coordinates (auto-derived)
        "Latitude":                 lat,
        "Longitude":                lon,
        "latitude_missing":         lat_missing,
        "longitude_missing":        lon_missing,
    }


# ============================================================================
# 5.  PREPROCESSING  (mirrors ml_preprocessing.py exactly)
# ============================================================================

def preprocess_and_predict(prop_dict, bundle):
    """
    Apply the exact same preprocessing as training and return the prediction.
    """
    model               = bundle["model"]
    encoder             = bundle["encoder"]
    location_mapping    = bundle["location_mapping"]
    numeric_columns     = bundle["numeric_columns"]
    categorical_columns = bundle["categorical_columns"]

    df = pd.DataFrame([prop_dict])

    # 1. Rare location -> "Other"  (same rule as training: < 20 occurrences)
    df.loc[~df["location"].isin(location_mapping), "location"] = "Other"

    # 2. Ensure missing-flag columns are present (already filled in collect_property)
    if "latitude_missing" not in df.columns:
        df["latitude_missing"]  = df["Latitude"].isna().astype(int)
    if "longitude_missing" not in df.columns:
        df["longitude_missing"] = df["Longitude"].isna().astype(int)

    # 3. Extract numeric matrix
    df_num = df[numeric_columns].values.astype(float)

    # 4. Encode categoricals  (handle_unknown="ignore" -> zeros for unseen)
    df_cat      = df[categorical_columns]
    encoded_cat = encoder.transform(df_cat)

    # 5. Combine into sparse matrix  (matches training shape)
    X_final = hstack([df_num, encoded_cat])

    # 6. Predict
    price = float(model.predict(X_final)[0])
    return price


# ============================================================================
# 6.  FORMAT PRICE
# ============================================================================

def format_price(price_inr):
    """Return a human-friendly INR string (Lakh / Crore)."""
    if price_inr >= 1e7:
        return f"Rs {price_inr / 1e7:.2f} Crore"
    else:
        return f"Rs {price_inr / 1e5:.2f} Lakh"


# ============================================================================
# 7.  DISPLAY RESULT
# ============================================================================

def display_result(prop_dict, price_inr):
    print(f"\n{'─' * 66}")
    print("  PROPERTY SUMMARY")
    print(f"{'─' * 66}")

    display_fields = [
        ("City",            prop_dict["city"]),
        ("Location",        prop_dict["location"]),
        ("Area (sq ft)",    f"{prop_dict['area_sqft']:,.0f}"),
        ("Bedrooms",        prop_dict["bedrooms"]),
        ("Property Type",   prop_dict["property_type"]),
        ("Furnishing",      prop_dict["furnishing"]),
        ("Property Status", prop_dict["Property_status"]),
        ("Building Status", prop_dict["Property_building_status"]),
        ("Ready to Move",   prop_dict["ready_to_move"]),
        ("RERA Registered", prop_dict["rera_registered"]),
        ("Latitude",        f"{prop_dict['Latitude']:.6f}"
                            + (" [auto-derived]" if prop_dict["latitude_missing"] else "")),
        ("Longitude",       f"{prop_dict['Longitude']:.6f}"
                            + (" [auto-derived]" if prop_dict["longitude_missing"] else "")),
    ]

    for label, value in display_fields:
        print(f"  {label:<22}: {value}")

    print(f"\n{'─' * 66}")
    print("  PREDICTION & DECISION ANALYTICS")
    print(f"{'─' * 66}")
    print(f"  Predicted Price  : Rs {price_inr:>20,.2f}")
    print(f"  Human-Friendly   : {format_price(price_inr)}")

    # Integrated Risk Scoring & Decision Support
    try:
        from demo.analytics_engines import calculate_risk_score, estimate_future_trends, evaluate_investment_decision
        risk_data = calculate_risk_score(prop_dict, price_inr)
        decision_data = evaluate_investment_decision(prop_dict, price_inr, risk_data)
        trend_data = estimate_future_trends(prop_dict["city"], prop_dict["location"], price_inr, years=3)

        print(f"  Risk Assessment  : {risk_data['risk_score']}/100 ({risk_data['risk_category']})")
        print(f"  Investment Advice: {decision_data['recommendation']} ({decision_data['rationale']})")
        print(f"  Annual Growth    : +{trend_data['annual_cagr_pct']}% CAGR ({trend_data['trend_profile']})")
        p3 = trend_data['projections'][-1]
        print(f"  3-Year Outlook   : {p3['formatted_base']} ({p3['formatted_range']})")
    except Exception as e:
        # Failsafe: ensures CLI never crashes if optional analytical engine fails
        pass

    print(f"{'─' * 66}\n")


# ============================================================================
# 8.  MAIN LOOP
# ============================================================================

def main():
    # Load once
    bundle = load_bundle()
    city_to_locs, loc_coords, coord_medians = load_location_metadata(bundle)

    total_locs = sum(len(v) for v in city_to_locs.values())
    print(f"  Cities available : {len(city_to_locs)}")
    print(f"  Locations loaded : {total_locs}")
    print("  (Locations with < 20 training samples are mapped to 'Other')\n")

    while True:
        try:
            prop_dict = collect_property(city_to_locs, loc_coords, coord_medians)
            price_inr = preprocess_and_predict(prop_dict, bundle)
            display_result(prop_dict, price_inr)

        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            sys.exit(0)

        # Ask to continue
        again = input("  Predict another property? (Y/N): ").strip().upper()
        if again != "Y":
            print("\n  Thank you for using the Real Estate Price Predictor!")
            print("  Goodbye!\n")
            break


if __name__ == "__main__":
    main()
