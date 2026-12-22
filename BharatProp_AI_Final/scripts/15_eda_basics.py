import pandas as pd

FILE = "data/processed/master_properties_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== DATASET ==========")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\n========== PRICE ==========")
print(df["price"].describe())

print("\n========== AREA ==========")
print(df["area_sqft"].describe())

print("\n========== BEDROOMS ==========")
print(df["bedrooms"].value_counts().sort_index())

print("\n========== PROPERTY TYPES ==========")
print(df["property_type"].value_counts().head(15))

print("\n========== CITIES ==========")
print(df["city"].value_counts())

print("\n========== FURNISHING ==========")
print(df["furnishing"].value_counts())