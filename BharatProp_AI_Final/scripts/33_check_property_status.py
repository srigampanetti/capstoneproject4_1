import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== PROPERTY STATUS ==========")

print(
    df["Property_status"]
    .value_counts(dropna=False)
)

print("\n========== PROPERTY BUILDING STATUS ==========")

print(
    df["Property_building_status"]
    .value_counts(dropna=False)
)

print("\n========== PROPERTY STATUS × BUILDING STATUS ==========")

print(
    pd.crosstab(
        df["Property_status"],
        df["Property_building_status"],
        dropna=False
    )
)