import pandas as pd

INPUT_FILE = "data/processed/master_properties_categorical_clean.csv"
OUTPUT_FILE = "data/processed/master_properties_ml_ready.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== LOCATION NORMALIZATION ==========")

print("Rows before:", len(df))

# Replace missing locations with "Unknown"
df["location"] = df["location"].fillna("Unknown")

print("Missing locations converted to Unknown:", (df["location"] == "Unknown").sum())

print("Unique locations after:",
      df["location"].nunique())

print("\n========== TOP LOCATIONS AFTER NORMALIZATION ==========")

print(
    df["location"]
    .value_counts()
    .head(30)
    .to_string()
)

df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)