import pandas as pd

INPUT_FILE = "data/processed/master_properties.csv"
OUTPUT_FILE = "data/processed/master_properties_deduplicated.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

before = len(df)

# Remove rows that are identical across all columns
df_clean = df.drop_duplicates().copy()

after = len(df_clean)
removed = before - after

print("========== EXACT DUPLICATE REMOVAL ==========")
print("Rows before:", before)
print("Rows after:", after)
print("Rows removed:", removed)

df_clean.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)