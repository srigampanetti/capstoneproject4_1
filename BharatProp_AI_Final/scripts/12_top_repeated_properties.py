import pandas as pd

FILE = "data/processed/master_properties_deduplicated.csv"

df = pd.read_csv(FILE, low_memory=False)

# Count records per property
property_counts = (
    df.groupby("property_id")
    .agg(
        records=("property_id", "size"),
        unique_prices=("price", "nunique"),
        min_price=("price", "min"),
        max_price=("price", "max"),
        city=("city", "first"),
        location=("location", "first"),
        area_sqft=("area_sqft", "first"),
        bedrooms=("bedrooms", "first"),
        property_type=("property_type", "first")
    )
    .sort_values("records", ascending=False)
)

print("========== TOP REPEATED PROPERTIES ==========")

print(property_counts.head(20).to_string())

print("\n========== RECORD COUNT DISTRIBUTION ==========")

print(
    property_counts["records"]
    .value_counts()
    .sort_index()
    .head(20)
)