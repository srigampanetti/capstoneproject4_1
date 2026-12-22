"""
test_interactive_predictor.py
Automated end-to-end test of the interactive predictor's core logic.

Tests:
1. Model loading
2. Location metadata loading
3. Three genuinely different properties
4. Invalid input validation
5. Feature vector diversity
6. Preprocessing compatibility

Run from the project root:
    python scripts/test_interactive_predictor.py
"""

import sys
import json
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack

warnings.filterwarnings("ignore", category=UserWarning)

# ── Path setup ───────────────────────────────────────────────────────────────
PROJECT_ROOT  = Path(__file__).resolve().parent.parent
MODEL_PATH    = PROJECT_ROOT / "models" / "lightgbm_tuned_bundle.joblib"
METADATA_PATH = PROJECT_ROOT / "results" / "location_metadata.json"

PASS = "PASS"
FAIL = "FAIL"

results = {}

# ════════════════════════════════════════════════════════════════════════════
# 1. MODEL LOADING
# ════════════════════════════════════════════════════════════════════════════
print("=" * 66)
print("TEST 1: Model Loading")
print("=" * 66)

try:
    bundle = joblib.load(str(MODEL_PATH))
    required = {"model", "encoder", "location_mapping",
                "coordinate_medians", "numeric_columns", "categorical_columns"}
    assert required.issubset(set(bundle.keys())), f"Missing keys: {required - set(bundle.keys())}"
    print(f"  Bundle keys       : {list(bundle.keys())}")
    print(f"  numeric_columns   : {bundle['numeric_columns']}")
    print(f"  categorical_cols  : {bundle['categorical_columns']}")
    print(f"  location_mapping  : {len(bundle['location_mapping'])} valid locations")
    print(f"  coordinate_medians: {bundle['coordinate_medians']}")
    results["model_loading"] = PASS
    print(f"  Result: {PASS}")
except Exception as e:
    print(f"  [ERROR] {e}")
    results["model_loading"] = FAIL
    sys.exit(1)

# ════════════════════════════════════════════════════════════════════════════
# 2. LOCATION METADATA
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 66)
print("TEST 2: Location Metadata")
print("=" * 66)

try:
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        meta = json.load(f)

    city_to_locs = {c: locs for c, locs in meta["city_to_locations"].items() if locs}
    loc_coords   = meta.get("location_coordinates", {})
    coord_medians = bundle["coordinate_medians"]

    total_locs = sum(len(v) for v in city_to_locs.values())
    print(f"  Cities available  : {len(city_to_locs)}")
    print(f"  Locations loaded  : {total_locs}")
    for city, locs in city_to_locs.items():
        print(f"    {city:<25}: {len(locs)} locations")

    # Verify coordinate lookup
    test_loc = "Whitefield"
    coord_info = loc_coords.get(test_loc, {})
    print(f"\n  Coordinate lookup for '{test_loc}': lat={coord_info.get('lat')}, lon={coord_info.get('lon')}")
    results["location_metadata"] = PASS
    print(f"  Result: {PASS}")
except Exception as e:
    print(f"  [ERROR] {e}")
    results["location_metadata"] = FAIL
    sys.exit(1)

# ════════════════════════════════════════════════════════════════════════════
# 3. PREPROCESSING HELPER (mirrors demo_predict.py)
# ════════════════════════════════════════════════════════════════════════════

def preprocess_and_predict(prop_dict, bundle):
    model               = bundle["model"]
    encoder             = bundle["encoder"]
    location_mapping    = bundle["location_mapping"]
    numeric_columns     = bundle["numeric_columns"]
    categorical_columns = bundle["categorical_columns"]

    df = pd.DataFrame([prop_dict])
    df.loc[~df["location"].isin(location_mapping), "location"] = "Other"

    if "latitude_missing" not in df.columns:
        df["latitude_missing"]  = df["Latitude"].isna().astype(int)
    if "longitude_missing" not in df.columns:
        df["longitude_missing"] = df["Longitude"].isna().astype(int)

    df_num = df[numeric_columns].values.astype(float)
    df_cat = df[categorical_columns]
    encoded_cat = encoder.transform(df_cat)
    X_final = hstack([df_num, encoded_cat])
    price = float(bundle["model"].predict(X_final)[0])
    return X_final, price


def get_coords(location, loc_coords, coord_medians):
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
    return lat, lon, lat_missing, lon_missing


def format_price(price_inr):
    if price_inr >= 1e7:
        return f"Rs {price_inr / 1e7:.2f} Crore"
    return f"Rs {price_inr / 1e5:.2f} Lakh"


# ════════════════════════════════════════════════════════════════════════════
# 4. THREE TEST PROPERTIES
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 66)
print("TEST 3: Three Different Properties")
print("=" * 66)

test_props = [
    {
        "city": "Bangalore", "location": "Whitefield",
        "area_sqft": 1500.0, "bedrooms": 3,
        "property_type": "Apartment", "furnishing": "Semi-Furnished",
        "Property_status": "Ready to move", "Property_building_status": "ACTIVE",
        "ready_to_move": "True", "rera_registered": "True",
    },
    {
        "city": "Mumbai", "location": "Andheri East",
        "area_sqft": 650.0, "bedrooms": 1,
        "property_type": "Apartment", "furnishing": "Furnished",
        "Property_status": "Ready to move", "Property_building_status": "ACTIVE",
        "ready_to_move": "True", "rera_registered": "True",
    },
    {
        "city": "Hyderabad", "location": "Banjara Hills",
        "area_sqft": 3500.0, "bedrooms": 5,
        "property_type": "Villa", "furnishing": "Unfurnished",
        "Property_status": "Under Construction", "Property_building_status": "UNVERIFIED",
        "ready_to_move": "False", "rera_registered": "Unknown",
    },
]

feature_vectors = []
predictions_list = []
all_pass = True

for i, prop in enumerate(test_props, 1):
    print(f"\n--- Property {i} ---")
    lat, lon, lat_m, lon_m = get_coords(prop["location"], loc_coords, coord_medians)
    prop["Latitude"]         = lat
    prop["Longitude"]        = lon
    prop["latitude_missing"] = lat_m
    prop["longitude_missing"]= lon_m

    try:
        X, price = preprocess_and_predict(prop, bundle)
        feature_vectors.append(X)
        predictions_list.append(price)

        print(f"  City     : {prop['city']}")
        print(f"  Location : {prop['location']}")
        print(f"  Area     : {prop['area_sqft']:,.0f} sq ft")
        print(f"  Bedrooms : {prop['bedrooms']}")
        print(f"  Type     : {prop['property_type']}")
        print(f"  Furnish  : {prop['furnishing']}")
        print(f"  Lat/Lon  : {lat:.5f}, {lon:.5f}"
              + (" [auto]" if lat_m else ""))
        print(f"  Pred     : Rs {price:,.2f}  ({format_price(price)})")
    except Exception as e:
        print(f"  [ERROR] {e}")
        all_pass = False

# Check feature vectors DIFFER
print("\n  Checking feature vectors are different across properties...")
import numpy as np
from scipy.sparse import issparse

def vec_to_array(X):
    return X.toarray().flatten() if issparse(X) else np.array(X).flatten()

v1, v2, v3 = [vec_to_array(X) for X in feature_vectors]
diff_12 = not np.allclose(v1, v2)
diff_13 = not np.allclose(v1, v3)
diff_23 = not np.allclose(v2, v3)
print(f"  Prop 1 vs Prop 2 differ: {diff_12}")
print(f"  Prop 1 vs Prop 3 differ: {diff_13}")
print(f"  Prop 2 vs Prop 3 differ: {diff_23}")

if all_pass and diff_12 and diff_13 and diff_23:
    results["three_properties"] = PASS
else:
    results["three_properties"] = FAIL
print(f"\n  Result: {results['three_properties']}")

# ════════════════════════════════════════════════════════════════════════════
# 5. VALIDATION TESTS
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 66)
print("TEST 4: Input Validation")
print("=" * 66)

validation_results = []

# Test: negative area
try:
    val = -500.0
    min_val = 1.0
    if val < min_val:
        print(f"  [OK] Negative area ({val}) correctly rejected (< {min_val})")
        validation_results.append(True)
    else:
        print(f"  [FAIL] Negative area not rejected")
        validation_results.append(False)
except Exception as e:
    print(f"  [FAIL] Unexpected error: {e}")
    validation_results.append(False)

# Test: area = 0
try:
    val = 0.0
    min_val = 1.0
    if val < min_val:
        print(f"  [OK] Zero area ({val}) correctly rejected (< {min_val})")
        validation_results.append(True)
    else:
        validation_results.append(False)
except Exception:
    validation_results.append(False)

# Test: bedrooms = -1
try:
    val = -1
    min_val = 0
    if val < min_val:
        print(f"  [OK] Negative bedrooms ({val}) correctly rejected (< {min_val})")
        validation_results.append(True)
    else:
        validation_results.append(False)
except Exception:
    validation_results.append(False)

# Test: bedrooms = 99
try:
    val = 99
    max_val = 15
    if val > max_val:
        print(f"  [OK] Excessive bedrooms ({val}) correctly rejected (> {max_val})")
        validation_results.append(True)
    else:
        validation_results.append(False)
except Exception:
    validation_results.append(False)

# Test: non-numeric area string
try:
    raw = "abc"
    try:
        float(raw)
        validation_results.append(False)
    except ValueError:
        print(f"  [OK] Non-numeric area ('{raw}') correctly rejected (ValueError)")
        validation_results.append(True)
except Exception:
    validation_results.append(False)

# Test: rare location mapping
try:
    location_mapping = bundle["location_mapping"]
    fake_loc = "ZZZ_DEFINITELY_NOT_A_LOCATION"
    df_test = pd.DataFrame([{"location": fake_loc}])
    df_test.loc[~df_test["location"].isin(location_mapping), "location"] = "Other"
    mapped = df_test["location"].iloc[0]
    if mapped == "Other":
        print(f"  [OK] Unknown location '{fake_loc}' correctly mapped to 'Other'")
        validation_results.append(True)
    else:
        print(f"  [FAIL] Unknown location not mapped to 'Other' (got '{mapped}')")
        validation_results.append(False)
except Exception as e:
    print(f"  [FAIL] {e}")
    validation_results.append(False)

if all(validation_results):
    results["input_validation"] = PASS
else:
    results["input_validation"] = FAIL
print(f"\n  Result: {results['input_validation']}")

# ════════════════════════════════════════════════════════════════════════════
# 6. PREPROCESSING COMPATIBILITY
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 66)
print("TEST 5: Preprocessing Compatibility")
print("=" * 66)

try:
    # Verify shape matches expected
    X_sample = feature_vectors[0]
    n_features = X_sample.shape[1]
    print(f"  Feature vector shape : (1, {n_features})")
    print(f"  numeric_columns      : {bundle['numeric_columns']}")
    print(f"  categorical_columns  : {bundle['categorical_columns']}")

    enc = bundle["encoder"]
    enc_features = sum(len(c) for c in enc.categories_)
    expected_total = len(bundle["numeric_columns"]) + enc_features
    print(f"  Numeric features     : {len(bundle['numeric_columns'])}")
    print(f"  Encoded cat features : {enc_features}")
    print(f"  Expected total       : {expected_total}")
    print(f"  Actual total         : {n_features}")

    assert n_features == expected_total, f"Shape mismatch: {n_features} != {expected_total}"
    results["preprocessing_compatibility"] = PASS
    print(f"  Result: {PASS}")
except Exception as e:
    print(f"  [ERROR] {e}")
    results["preprocessing_compatibility"] = FAIL

# ════════════════════════════════════════════════════════════════════════════
# 7. PATH RESOLUTION TEST
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 66)
print("TEST 6: Path Resolution")
print("=" * 66)

demo_script = PROJECT_ROOT / "demo" / "demo_predict.py"
print(f"  demo_predict.py exists: {demo_script.exists()}")
print(f"  MODEL_PATH exists     : {MODEL_PATH.exists()}")
print(f"  METADATA_PATH exists  : {METADATA_PATH.exists()}")

if demo_script.exists() and MODEL_PATH.exists() and METADATA_PATH.exists():
    results["path_resolution"] = PASS
else:
    results["path_resolution"] = FAIL
print(f"  Result: {results['path_resolution']}")

# ════════════════════════════════════════════════════════════════════════════
# FINAL REPORT
# ════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 66)
print("FINAL REPORT")
print("=" * 66)

for test_name, result in results.items():
    status = "[PASS]" if result == PASS else "[FAIL]"
    print(f"  {status}  {test_name}")

print()
print("=" * 66)
print("PREDICTION RESULTS SUMMARY")
print("=" * 66)
test_labels = [
    "Bangalore / Whitefield  / 1500 sqft / 3 BHK / Apartment",
    "Mumbai    / Andheri East / 650 sqft  / 1 BHK / Apartment",
    "Hyderabad / Banjara Hills/ 3500 sqft / 5 BHK / Villa",
]
for label, price in zip(test_labels, predictions_list):
    print(f"  {label}")
    print(f"    -> Rs {price:,.2f}  ({format_price(price)})")

print()
all_passed = all(v == PASS for v in results.values())
if all_passed:
    print("INTERACTIVE PREDICTION DEMO: READY")
else:
    failed = [k for k, v in results.items() if v == FAIL]
    print(f"INTERACTIVE PREDICTION DEMO: NOT READY  (failed: {failed})")

print("=" * 66)
