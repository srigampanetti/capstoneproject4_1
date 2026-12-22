import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== SELLER TYPE ==========")

print(df["seller_type"].value_counts(dropna=False))

print("\n========== SELLER TYPE WITH RESALE ==========")

print(
    pd.crosstab(
        df["seller_type"],
        df["resale"],
        dropna=False
    )
)

print("\n========== SELLER TYPE WITH PROPERTY TYPE ==========")

print(
    pd.crosstab(
        df["seller_type"],
        df["property_type"],
        dropna=False
    )
)