import pandas as pd

INPUT_FILE = "data/processed/master_properties_price_clean.csv"
OUTPUT_FILE = "data/processed/master_properties_area_clean.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== SMALL PLOT CLEANING ==========")

print("Rows before:", len(df))

# Identify the suspicious synthetic-looking records
invalid_small_plot = (
    (df["area_sqft"] <= 50) &
    (df["price"] == df["area_sqft"] * 1000)
)

print("Suspicious small-plot records:", invalid_small_plot.sum())

df_clean = df[~invalid_small_plot].copy()

print("Rows after:", len(df_clean))
print("Rows removed:", len(df) - len(df_clean))

df_clean.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)