import pandas as pd

FILE = "data/processed/master_properties_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== PRICE OUTLIER ANALYSIS ==========")

print("\nLowest 20 prices:")
print(df["price"].nsmallest(20).to_string(index=False))

print("\nHighest 20 prices:")
print(df["price"].nlargest(20).to_string(index=False))

print("\n========== PRICE PERCENTILES ==========")

print(df["price"].quantile([
    0.01,
    0.05,
    0.10,
    0.25,
    0.50,
    0.75,
    0.90,
    0.95,
    0.99,
    0.995,
    0.999
]))