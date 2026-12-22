import pandas as pd

FILE = "data/processed/master_properties_categorical_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

features = [
    "area_sqft",
    "bedrooms",
    "city",
    "location",
    "property_type",
    "furnishing",
    "Property_status",
    "Property_building_status",
    "ready_to_move",
    "rera_registered",
    "Latitude",
    "Longitude",
    "source"
]

print("========== ML FEATURE AUDIT ==========")

for column in features:

    print(f"\n========== {column} ==========")

    print("Data type:", df[column].dtype)
    print("Missing:", df[column].isna().sum())
    print("Unique:", df[column].nunique(dropna=True))

    if pd.api.types.is_numeric_dtype(df[column]):

        print("Min:", df[column].min())
        print("Max:", df[column].max())
        print("Mean:", df[column].mean())
        print("Median:", df[column].median())

    else:

        print("Top values:")
        print(
            df[column]
            .value_counts(dropna=False)
            .head(10)
            .to_string()
        )

print("\n========== TARGET ==========")

print("Target: price")
print("Target missing:", df["price"].isna().sum())
print("Target unique:", df["price"].nunique())
print("Target min:", df["price"].min())
print("Target max:", df["price"].max())
print("Target median:", df["price"].median())