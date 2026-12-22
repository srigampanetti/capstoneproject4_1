import pandas as pd

FILE = "data/processed/master_properties_categorical_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

location_counts = (
    df["location"]
    .value_counts(dropna=False)
)

print("========== LOCATION FREQUENCY ==========")

print("Total unique locations:", df["location"].nunique(dropna=True))

print("Missing location:", df["location"].isna().sum())

print("\n========== FREQUENCY DISTRIBUTION ==========")

for threshold in [1, 2, 5, 10, 20, 50, 100, 500, 1000]:

    count = (
        df["location"]
        .value_counts()
        .le(threshold)
        .sum()
    )

    print(
        f"Locations appearing <= {threshold} times: {count}"
    )

print("\n========== TOP 30 LOCATIONS ==========")

print(
    location_counts
    .head(30)
    .to_string()
)

print("\n========== RARE LOCATION SAMPLE ==========")

rare_locations = (
    df["location"]
    .value_counts()
)

rare_locations = rare_locations[rare_locations <= 5]

print(
    rare_locations
    .head(50)
    .to_string()
)