import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

columns = [
    "city",
    "property_type",
    "furnishing",
    "Property_status",
    "Property_building_status"
]

print("========== CATEGORY VARIANT CHECK ==========")

for column in columns:
    print(f"\n========== {column.upper()} ==========")

    values = (
        df[column]
        .dropna()
        .astype(str)
        .unique()
    )

    for value in sorted(values):
        print(repr(value))