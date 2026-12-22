import pandas as pd

FILE = "data/processed/master_properties.csv"

df = pd.read_csv(FILE, low_memory=False)

# Find property IDs that appear more than once
duplicate_ids = df[df["property_id"].duplicated(keep=False)]

print("========== DUPLICATE ID ANALYSIS ==========")

print("Rows belonging to duplicate IDs:")
print(len(duplicate_ids))

print("\nNumber of unique duplicate IDs:")
print(duplicate_ids["property_id"].nunique())

print("\n========== SAMPLE DUPLICATES ==========")

print(
    duplicate_ids[
        [
            "property_id",
            "source",
            "city",
            "location",
            "price",
            "area_sqft",
            "bedrooms",
            "property_type"
        ]
    ]
    .sort_values("property_id")
    .head(30)
)