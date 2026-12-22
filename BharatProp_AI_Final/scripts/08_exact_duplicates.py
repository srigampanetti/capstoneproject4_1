import pandas as pd

FILE = "data/processed/master_properties.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== EXACT DUPLICATE ANALYSIS ==========")

print("Total rows:", len(df))

print("Exact duplicate rows:", df.duplicated().sum())

print("Rows after removing exact duplicates:",
      len(df.drop_duplicates()))

print("Rows that would be removed:",
      len(df) - len(df.drop_duplicates()))