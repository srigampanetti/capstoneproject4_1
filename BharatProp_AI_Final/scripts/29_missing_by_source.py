import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== RECORDS BY SOURCE ==========")
print(df["source"].value_counts())

columns_to_check = [
    "bathrooms",
    "floor_number",
    "total_floors",
    "property_age",
    "resale",
    "seller_type",
    "Builder_name",
    "Property_status",
    "Latitude",
    "Longitude",
    "location"
]

print("\n========== MISSING VALUES BY SOURCE ==========")

for column in columns_to_check:

    print(f"\n--- {column} ---")

    result = (
        df.groupby("source")[column]
        .apply(lambda x: x.isna().sum())
    )

    print(result)