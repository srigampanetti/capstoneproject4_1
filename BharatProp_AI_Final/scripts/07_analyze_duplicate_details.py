import pandas as pd

FILE = "data/processed/master_properties.csv"

df = pd.read_csv(FILE, low_memory=False)

# Count how many times each property ID occurs
id_counts = df["property_id"].value_counts()

# Select IDs appearing 3 or more times
repeated_ids = id_counts[id_counts >= 3].head(10).index

print("========== DETAILED DUPLICATE ANALYSIS ==========")

for pid in repeated_ids:
    print("\n----------------------------------------")
    print("PROPERTY ID:", pid)
    print("----------------------------------------")

    records = df[df["property_id"] == pid]

    print(
        records[
            [
                "property_id",
                "source",
                "city",
                "location",
                "price",
                "area_sqft",
                "bedrooms",
                "bathrooms",
                "property_type"
            ]
        ].to_string(index=False)
    )