import pandas as pd

FILE = "data/processed/master_properties.csv"

df = pd.read_csv(FILE, low_memory=False)

# Identify exact duplicate rows
duplicate_mask = df.duplicated(keep=False)

duplicates = df[duplicate_mask]

print("========== EXACT DUPLICATES BY SOURCE ==========")
print(duplicates["source"].value_counts())

print("\n========== EXACT DUPLICATES BY PROPERTY TYPE ==========")
print(duplicates["property_type"].value_counts().head(20))

print("\n========== EXACT DUPLICATES BY CITY ==========")
print(duplicates["city"].value_counts().head(20))