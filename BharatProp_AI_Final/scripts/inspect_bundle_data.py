"""
inspect_bundle_data.py
Inspect model bundle and data for interactive predictor construction.
Run from project root: python scripts/inspect_bundle_data.py
"""
import joblib
import pandas as pd
import numpy as np
import json

print("=" * 60)
print("INSPECTION: lightgbm_tuned_bundle.joblib")
print("=" * 60)

bundle = joblib.load("models/lightgbm_tuned_bundle.joblib")
print("Bundle keys:", list(bundle.keys()))
print()
print("numeric_columns:", bundle["numeric_columns"])
print("categorical_columns:", bundle["categorical_columns"])
print()

cm = bundle["coordinate_medians"]
print("coordinate_medians:", cm)

lm = bundle["location_mapping"]
print("location_mapping type:", type(lm))
print("location_mapping len:", len(lm))
print("location_mapping sample (first 15):", list(lm)[:15])
print()

enc = bundle["encoder"]
print("Encoder categories count:", len(enc.categories_))
for i, (col, cat) in enumerate(zip(bundle["categorical_columns"], enc.categories_)):
    print(f"  [{i}] {col}: {list(cat)}")
print()

print("=" * 60)
print("INSPECTION: baseline_features_imputed.csv")
print("=" * 60)

df = pd.read_csv("data/processed/baseline_features_imputed.csv", low_memory=False)
print("Total rows:", len(df))
print("Columns:", list(df.columns))
print()

cities = sorted(df["city"].dropna().unique().tolist())
print("Cities:", cities)
print("City count:", len(cities))
print()

for col in ["property_type", "furnishing", "Property_status", "Property_building_status", "ready_to_move", "rera_registered"]:
    vals = sorted(df[col].dropna().unique().tolist(), key=str)
    print(f"{col}: {vals}")
print()

loc_counts = df["location"].value_counts()
valid_locs = loc_counts[loc_counts >= 20].index
print(f"Valid locations (>= 20 occurrences from full dataset): {len(valid_locs)}")
print("Total unique locations:", df["location"].nunique())
print()

print("bedrooms range:", df["bedrooms"].min(), "-", df["bedrooms"].max())
print("area_sqft range:", df["area_sqft"].min(), "-", df["area_sqft"].max())
print()

# City-location mapping
print("=" * 60)
print("City -> location mapping (valid locs per city)")
print("=" * 60)

# Filter to rows with valid locations (as the model uses)
# The training split was 80/20 with random_state=42, so we approximate by using all data
df_valid = df[df["location"].isin(valid_locs)].copy()
city_loc_map = df_valid.groupby("city")["location"].unique()
for city, locs in city_loc_map.items():
    print(f"  {city}: {len(locs)} locations")

# Show sample locations per city
print()
print("Sample locations per city:")
for city, locs in city_loc_map.items():
    loc_list = sorted(locs.tolist())
    print(f"  {city}: {loc_list[:10]}")

# Also compute coordinate lookup per location
print()
print("=" * 60)
print("Coordinate lookup (median lat/lon per location)")
print("=" * 60)
coord_lookup = df.groupby("location")[["Latitude", "Longitude"]].median()
print(f"Locations with coordinate info: {coord_lookup.notna().any(axis=1).sum()}")
print("Sample:")
print(coord_lookup.head(10))

# Save location metadata
print()
print("=" * 60)
print("Saving location metadata to results/location_metadata.json")
print("=" * 60)

city_to_locs = {}
for city, locs in city_loc_map.items():
    # Only include locations that are in the model's location_mapping
    valid_city_locs = sorted([loc for loc in locs.tolist() if loc in lm])
    city_to_locs[city] = valid_city_locs

# Save coordinate medians per location (from full dataset)
coord_median_dict = {}
for loc in lm:
    row = coord_lookup.loc[loc] if loc in coord_lookup.index else None
    if row is not None:
        lat = float(row["Latitude"]) if not pd.isna(row["Latitude"]) else None
        lon = float(row["Longitude"]) if not pd.isna(row["Longitude"]) else None
    else:
        lat, lon = None, None
    coord_median_dict[loc] = {"lat": lat, "lon": lon}

metadata = {
    "city_to_locations": city_to_locs,
    "location_coordinates": coord_median_dict,
    "global_coordinate_medians": cm,
    "cities": sorted(city_to_locs.keys()),
    "valid_location_count": len(lm),
    "city_count": len(city_to_locs),
}

import os
os.makedirs("results", exist_ok=True)
with open("results/location_metadata.json", "w") as f:
    json.dump(metadata, f, indent=2)
print("Saved -> results/location_metadata.json")

print()
print("INSPECTION COMPLETE.")
