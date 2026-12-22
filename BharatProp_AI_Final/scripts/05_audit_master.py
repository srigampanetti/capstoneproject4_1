import pandas as pd

FILE = "data/processed/master_properties.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== DATASET SHAPE ==========")
print(df.shape)

print("\n========== COLUMNS ==========")
print(df.columns.tolist())

print("\n========== DATA TYPES ==========")
print(df.dtypes)

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== DUPLICATE PROPERTY IDs ==========")
print("Duplicate rows:", df["property_id"].duplicated().sum())
print("Unique property IDs:", df["property_id"].nunique())

print("\n========== NUMERICAL SUMMARY ==========")
print(df.describe())