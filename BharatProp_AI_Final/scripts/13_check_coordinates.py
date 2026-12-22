import pandas as pd

FILE = "data/processed/master_properties_deduplicated.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== COORDINATE CHECK ==========")

# India approximate coordinate bounds
invalid_lat = df[
    (df["Latitude"] < 6) |
    (df["Latitude"] > 38)
]

invalid_lon = df[
    (df["Longitude"] < 68) |
    (df["Longitude"] > 98)
]

print("Invalid latitude rows:", len(invalid_lat))
print("Invalid longitude rows:", len(invalid_lon))

print("\n========== INVALID LATITUDE SAMPLE ==========")

print(
    invalid_lat[
        ["property_id", "city", "location", "Latitude", "Longitude"]
    ].head(20).to_string(index=False)
)