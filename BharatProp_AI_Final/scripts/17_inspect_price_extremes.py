import pandas as pd

FILE = "data/processed/master_properties_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== LOWEST PRICE PROPERTIES ==========")

low = df.nsmallest(
    20,
    "price"
)

print(
    low[
        [
            "property_id",
            "city",
            "location",
            "price",
            "area_sqft",
            "bedrooms",
            "property_type"
        ]
    ].to_string(index=False)
)

print("\n========== HIGHEST PRICE PROPERTIES ==========")

high = df.nlargest(
    20,
    "price"
)

print(
    high[
        [
            "property_id",
            "city",
            "location",
            "price",
            "area_sqft",
            "bedrooms",
            "property_type"
        ]
    ].to_string(index=False)
)