import pandas as pd

FILE = "data/processed/master_properties_deduplicated.csv"

df = pd.read_csv(FILE, low_memory=False)

# Count records for each property ID
id_counts = df["property_id"].value_counts()

print("========== PROPERTY ID ANALYSIS ==========")

print("Total rows:", len(df))
print("Unique property IDs:", df["property_id"].nunique())

print("\nProperty IDs appearing more than once:",
      (id_counts > 1).sum())

print("\nProperty IDs appearing exactly once:",
      (id_counts == 1).sum())

print("\n========== RECORDS PER PROPERTY ID ==========")
print(id_counts.describe())

# How many different prices does each property ID have?
price_counts = (
    df.groupby("property_id")["price"]
    .nunique()
)

print("\n========== DIFFERENT PRICES PER PROPERTY ==========")

print("Properties with only one price:",
      (price_counts == 1).sum())

print("Properties with multiple prices:",
      (price_counts > 1).sum())

print("\nMaximum different prices for one property:",
      price_counts.max())