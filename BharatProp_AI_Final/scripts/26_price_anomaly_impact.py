import pandas as pd

FILE = "data/processed/master_properties_area_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

high_price = df["price"] >= 900_000_000

count = high_price.sum()
percentage = (count / len(df)) * 100

print("========== HIGH PRICE ANOMALY IMPACT ==========")

print("Total rows:", len(df))
print("Rows >= ₹900M:", count)
print("Percentage of dataset:", round(percentage, 4))

print("\nRows after removing high-price anomalies:",
      len(df) - count)