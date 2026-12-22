import pandas as pd

FILE = "data/processed/master_properties_clean.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== SUSPICIOUS PRICE COUNTS ==========")

print("Price exactly ₹1:",
      (df["price"] == 1).sum())

print("\nPrice >= ₹900,000,000:",
      (df["price"] >= 900_000_000).sum())

print("\nPrice >= ₹950,000,000:",
      (df["price"] >= 950_000_000).sum())

print("\nPrice >= ₹990,000,000:",
      (df["price"] >= 990_000_000).sum())

print("\nPrice exactly ₹999,999,999:",
      (df["price"] == 999_999_999).sum())