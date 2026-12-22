import pandas as pd

FILE = "data/processed/master_properties_categorical_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== BUILDER ANALYSIS ==========")

print("Total rows:", len(df))

print("Missing:", df["Builder_name"].isna().sum())

print("Available:", df["Builder_name"].notna().sum())

print("Unique builders:",
      df["Builder_name"].nunique(dropna=True))

print("\n========== TOP BUILDERS ==========")

print(
    df["Builder_name"]
    .value_counts(dropna=False)
    .head(30)
    .to_string()
)