import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

columns = [
    "bathrooms",
    "floor_number",
    "total_floors",
    "property_age",
    "resale",
    "seller_type"
]

print("========== FEATURE AVAILABILITY ==========")

for column in columns:

    print(f"\n========== {column.upper()} ==========")

    available = df[column].notna().sum()
    missing = df[column].isna().sum()

    print("Available:", available)
    print("Missing:", missing)

    if available > 0:
        print("\nUnique values:")
        print(df[column].dropna().value_counts().head(15))