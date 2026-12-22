import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

columns = [
    "city",
    "location",
    "property_type",
    "furnishing"
]

print("========== CATEGORICAL FEATURE ANALYSIS ==========")

for column in columns:

    print(f"\n========== {column.upper()} ==========")

    print("Unique values:", df[column].nunique(dropna=True))
    print("Missing:", df[column].isna().sum())

    print("\nTop 20 values:")

    print(
        df[column]
        .value_counts(dropna=False)
        .head(20)
        .to_string()
    )