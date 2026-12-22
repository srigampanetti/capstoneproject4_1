import pandas as pd

INPUT_FILE = "data/processed/master_properties_deduplicated.csv"
OUTPUT_FILE = "data/processed/master_properties_clean.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== COORDINATE CLEANING ==========")

# Check for coordinates outside the approximate geographic range of India
invalid_coordinates = (
    (df["Latitude"] < 6) |
    (df["Latitude"] > 38) |
    (df["Longitude"] < 68) |
    (df["Longitude"] > 98)
)

print("Rows before:", len(df))
print("Invalid coordinate rows:", invalid_coordinates.sum())

# Remove only records with clearly invalid coordinates
df_clean = df[~invalid_coordinates].copy()

print("Rows after:", len(df_clean))
print("Rows removed:", len(df) - len(df_clean))

df_clean.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)