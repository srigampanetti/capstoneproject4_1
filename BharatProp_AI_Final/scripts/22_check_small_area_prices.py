import pandas as pd

FILE = "data/processed/master_properties_price_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

small = df[df["area_sqft"] <= 100].copy()

small["calculated_price_per_sqft"] = (
    small["price"] / small["area_sqft"]
)

print("========== SMALL AREA PRICE ANALYSIS ==========")

print(
    small[
        [
            "property_id",
            "city",
            "location",
            "area_sqft",
            "price",
            "calculated_price_per_sqft",
            "property_type"
        ]
    ]
    .sort_values("area_sqft")
    .to_string(index=False)
)
