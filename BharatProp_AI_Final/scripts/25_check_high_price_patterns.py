import pandas as pd

FILE = "data/processed/master_properties_area_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

high = df[df["price"] >= 900_000_000].copy()

print("========== HIGH PRICE ANALYSIS ==========")

print("Properties with price >= ₹900M:", len(high))

print("\n========== PRICE FREQUENCIES ==========")

print(
    high["price"]
    .value_counts()
    .head(20)
)

print("\n========== HIGH PRICE BY CITY ==========")

print(
    high["city"]
    .value_counts()
)

print("\n========== HIGH PRICE SAMPLE ==========")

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
    ]
    .sort_values("price", ascending=False)
    .head(30)
    .to_string(index=False)
)