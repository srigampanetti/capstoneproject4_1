import pandas as pd

INPUT_FILE = "data/processed/master_properties_ml_ready.csv"
OUTPUT_FILE = "data/processed/baseline_features.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

# Features for the first baseline model
features = [
    "area_sqft",
    "bedrooms",
    "city",
    "location",
    "property_type",
    "furnishing",
    "Property_status",
    "Property_building_status",
    "ready_to_move",
    "rera_registered",
    "Latitude",
    "Longitude"
]

target = "price"

# Create baseline dataset
baseline = df[features + [target]].copy()

print("========== BASELINE FEATURE DATASET ==========")

print("Rows:", len(baseline))
print("Columns:", len(baseline.columns))

print("\n========== FEATURES ==========")
print(features)

print("\n========== TARGET ==========")
print("Target:", target)

print("\n========== MISSING VALUES ==========")
print(
    baseline.isna()
    .sum()
    .sort_values(ascending=False)
)

print("\n========== DATA TYPES ==========")
print(baseline.dtypes)

print("\n========== SAMPLE ==========")
print(baseline.head())

baseline.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)