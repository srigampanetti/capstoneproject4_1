import pandas as pd

FILE = "data/processed/master_properties_categorical_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

location_counts = df["location"].value_counts()

# Locations appearing fewer than 20 times
rare_locations = location_counts[location_counts < 20].index

rare_mask = df["location"].isin(rare_locations)

missing_mask = df["location"].isna()

print("========== LOCATION GROUPING CHECK ==========")

print("Total rows:", len(df))

print("Unique locations before:", df["location"].nunique(dropna=True))

print("Missing locations:", missing_mask.sum())

print(
    "Rows with locations appearing < 20 times:",
    rare_mask.sum()
)

print(
    "Rows that would become 'Other':",
    rare_mask.sum()
)

print(
    "Rows that would become 'Unknown':",
    missing_mask.sum()
)

print(
    "Rows retaining their original location:",
    len(df) - rare_mask.sum() - missing_mask.sum()
)

print("\n========== UNIQUE VALUES AFTER GROUPING ==========")

remaining_locations = location_counts[
    location_counts >= 20
]

print(
    "Locations retained:",
    len(remaining_locations)
)

print(
    "New categorical values:",
    len(remaining_locations) + 2
)

print("\n========== TOP RETAINED LOCATIONS ==========")

print(
    remaining_locations.head(30).to_string()
)