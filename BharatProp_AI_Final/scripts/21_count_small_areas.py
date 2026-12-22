import pandas as pd

FILE = "data/processed/master_properties_price_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== SMALL AREA COUNTS ==========")

for threshold in [10, 20, 50, 100, 200, 300, 500]:
    count = (df["area_sqft"] <= threshold).sum()
    print(f"Area <= {threshold} sqft: {count}")

print("\n========== SMALL AREAS BY PROPERTY TYPE ==========")

small = df[df["area_sqft"] <= 100]

print(
    small["property_type"]
    .value_counts()
)