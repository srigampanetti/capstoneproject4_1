import pandas as pd

FILE = "data/processed/baseline_features.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== MISSING VALUES BY SOURCE ==========")

# Add source back temporarily from the ML-ready dataset
source_df = pd.read_csv(
    "data/processed/master_properties_ml_ready.csv",
    usecols=["source"],
    low_memory=False
)

df["source"] = source_df["source"]

columns = [
    "Property_status",
    "rera_registered",
    "ready_to_move",
    "Property_building_status",
    "Latitude",
    "Longitude"
]

for column in columns:
    print(f"\n--- {column} ---")
    print(
        df.groupby("source")[column]
        .apply(lambda x: x.isna().sum())
    )

print("\n========== SOURCE COUNTS ==========")
print(df["source"].value_counts())