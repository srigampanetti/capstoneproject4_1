import pandas as pd

FILE = "data/processed/master_properties_categorical_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== PRICE COLUMN ANALYSIS ==========")

print("Price sample:")
print(
    df[
        ["price", "area_sqft", "price_per_sqft", "price_per_sqft_calculated"]
    ].head(10).to_string(index=False)
)

print("\n========== CALCULATED PRICE/SQFT CHECK ==========")

calculated = df["price"] / df["area_sqft"]

difference = (
    calculated - df["price_per_sqft_calculated"]
).abs()

print("Maximum difference:",
      difference.max())

print("Rows where calculated value matches:",
      (difference < 0.01).sum())

print("Total rows:", len(df))

print("\n========== PRICE/SQFT STATISTICS ==========")

print(
    df[
        ["price_per_sqft", "price_per_sqft_calculated"]
    ].describe()
)

print("\n========== CORRELATION WITH PRICE ==========")

print(
    df[
        ["price", "area_sqft",
         "price_per_sqft",
         "price_per_sqft_calculated"]
    ].corr()["price"]
)