import pandas as pd

FILE = "data/processed/master_properties_price_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

# Focus on very small plots
small = df[df["area_sqft"] <= 50].copy()

small["price_per_sqft"] = small["price"] / small["area_sqft"]

print("========== SMALL PLOT PATTERN ==========")

print("Records with area <= 50 sqft:", len(small))

print("\nRecords where price exactly equals area × 1000:")

pattern = small["price"] == small["area_sqft"] * 1000

print(pattern.sum())

print("\nMatching records:")

print(
    small[pattern][
        [
            "property_id",
            "city",
            "location",
            "area_sqft",
            "price",
            "price_per_sqft",
            "property_type"
        ]
    ].to_string(index=False)
)