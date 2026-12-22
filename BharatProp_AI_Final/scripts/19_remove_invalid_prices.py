import pandas as pd

INPUT_FILE = "data/processed/master_properties_clean.csv"
OUTPUT_FILE = "data/processed/master_properties_price_clean.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== PRICE CLEANING ==========")

print("Rows before:", len(df))

invalid_price = df["price"] <= 1

print("Invalid price rows:", invalid_price.sum())

df_clean = df[~invalid_price].copy()

print("Rows after:", len(df_clean))
print("Rows removed:", len(df) - len(df_clean))

df_clean.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)