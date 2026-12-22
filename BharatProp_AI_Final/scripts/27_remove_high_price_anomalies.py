import pandas as pd

INPUT_FILE = "data/processed/master_properties_area_clean.csv"
OUTPUT_FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== HIGH PRICE CLEANING ==========")

print("Rows before:", len(df))

invalid_high_price = df["price"] >= 900_000_000

print("High-price anomaly rows:", invalid_high_price.sum())

df_clean = df[~invalid_high_price].copy()

print("Rows after:", len(df_clean))
print("Rows removed:", len(df) - len(df_clean))

df_clean.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)