import pandas as pd

INPUT_FILE = "data/processed/baseline_features.csv"
OUTPUT_FILE = "data/processed/baseline_features_imputed.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== MISSING VALUE HANDLING ==========")

print("Rows before:", len(df))

# -------------------------------------------------
# 1. Categorical missing values
# -------------------------------------------------

categorical_columns = [
    "Property_status",
    "Property_building_status",
    "ready_to_move",
    "rera_registered"
]

for column in categorical_columns:
    df[column] = df[column].fillna("Unknown")

# -------------------------------------------------
# 2. Coordinate missing indicators
# -------------------------------------------------

df["latitude_missing"] = df["Latitude"].isna().astype(int)
df["longitude_missing"] = df["Longitude"].isna().astype(int)

# -------------------------------------------------
# -------------------------------------------------
# 3. Coordinate imputation (MOVED TO ML PIPELINE)
# -------------------------------------------------
# Median imputation is deferred to the ML preprocessing stage to prevent leakage.

# -------------------------------------------------
# 4. Check remaining missing values
# -------------------------------------------------

print("\n========== MISSING VALUES AFTER HANDLING ==========")

print(
    df.isna()
    .sum()
    .sort_values(ascending=False)
)



print("\nLatitude missing indicator:")
print(df["latitude_missing"].value_counts())

print("\nLongitude missing indicator:")
print(df["longitude_missing"].value_counts())

print("\nRows after:", len(df))

df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)