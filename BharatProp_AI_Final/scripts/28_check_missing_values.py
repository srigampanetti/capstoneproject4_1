import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== CURRENT DATASET ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n========== MISSING VALUES ==========")

missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100

result = pd.DataFrame({
    "missing_count": missing,
    "missing_percent": missing_percent.round(2)
})

print(
    result[result["missing_count"] > 0]
    .sort_values("missing_count", ascending=False)
    .to_string()
)