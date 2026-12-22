import pandas as pd

INPUT_FILE = "data/processed/master_properties_clean_final.csv"
OUTPUT_FILE = "data/processed/master_properties_categorical_clean.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== FURNISHING NORMALIZATION ==========")

print("Before:")
print(df["furnishing"].value_counts(dropna=False))

# Normalize category spelling
df["furnishing"] = df["furnishing"].replace({
    "Semifurnished": "Semi-Furnished"
})

print("\nAfter:")
print(df["furnishing"].value_counts(dropna=False))

df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)