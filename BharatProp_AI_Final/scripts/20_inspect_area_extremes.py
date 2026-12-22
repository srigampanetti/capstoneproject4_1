import pandas as pd

FILE = "data/processed/master_properties_price_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== LOWEST AREA PROPERTIES ==========")

low = df.nsmallest(20, "area_sqft")

print(
    low[
        [
            "property_id",
            "city",
            "location",
            "area_sqft",
            "price",
            "bedrooms",
            "property_type"
        ]
    ].to_string(index=False)
)

print("\n========== HIGHEST AREA PROPERTIES ==========")

high = df.nlargest(20, "area_sqft")

print(
    high[
        [
            "property_id",
            "city",
            "location",
            "area_sqft",
            "price",
            "bedrooms",
            "property_type"
        ]
    ].to_string(index=False)
)