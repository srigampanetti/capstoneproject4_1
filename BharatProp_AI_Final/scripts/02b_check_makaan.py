import pandas as pd

FILE = "data/staging/makaan_cleaned.csv"

df = pd.read_csv(FILE)

print("=" * 60)
print("MAKAAN DATA QUALITY CHECK")
print("=" * 60)

print("\nShape:")
print(df.shape)


# ------------------------------------------------------------
# 1. NUMERIC SUMMARY
# ------------------------------------------------------------

print("\n\nNUMERIC SUMMARY")
print("-" * 60)

print(
    df[
        [
            "price",
            "area_sqft",
            "price_per_sqft_calculated",
            "bedrooms"
        ]
    ].describe()
)


# ------------------------------------------------------------
# 2. PRICE DISTRIBUTION
# ------------------------------------------------------------

print("\n\nPRICE PERCENTILES")
print("-" * 60)

print(
    df["price"].quantile(
        [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
    )
)


# ------------------------------------------------------------
# 3. AREA DISTRIBUTION
# ------------------------------------------------------------

print("\n\nAREA PERCENTILES")
print("-" * 60)

print(
    df["area_sqft"].quantile(
        [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
    )
)


# ------------------------------------------------------------
# 4. PRICE PER SQFT DISTRIBUTION
# ------------------------------------------------------------

print("\n\nPRICE PER SQFT PERCENTILES")
print("-" * 60)

print(
    df["price_per_sqft_calculated"].quantile(
        [0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1]
    )
)


# ------------------------------------------------------------
# 5. BEDROOM DISTRIBUTION
# ------------------------------------------------------------

print("\n\nBEDROOM DISTRIBUTION")
print("-" * 60)

print(
    df["bedrooms"].value_counts()
    .sort_index()
)


# ------------------------------------------------------------
# 6. EXTREME AREA RECORDS
# ------------------------------------------------------------

print("\n\nLARGEST AREA RECORDS")
print("-" * 60)

print(
    df.nlargest(10, "area_sqft")[
        [
            "property_id",
            "city",
            "location",
            "property_type",
            "price",
            "area_sqft",
            "bedrooms"
        ]
    ].to_string(index=False)
)


# ------------------------------------------------------------
# 7. EXTREME PRICE RECORDS
# ------------------------------------------------------------

print("\n\nHIGHEST PRICE RECORDS")
print("-" * 60)

print(
    df.nlargest(10, "price")[
        [
            "property_id",
            "city",
            "location",
            "property_type",
            "price",
            "area_sqft",
            "bedrooms"
        ]
    ].to_string(index=False)
)


# ------------------------------------------------------------
# 8. EXTREME PRICE/SQFT
# ------------------------------------------------------------

print("\n\nHIGHEST PRICE/SQFT RECORDS")
print("-" * 60)

print(
    df.nlargest(10, "price_per_sqft_calculated")[
        [
            "property_id",
            "city",
            "location",
            "property_type",
            "price",
            "area_sqft",
            "price_per_sqft_calculated"
        ]
    ].to_string(index=False)
)


# ------------------------------------------------------------
# 9. MISSING VALUES
# ------------------------------------------------------------

print("\n\nMISSING VALUES")
print("-" * 60)

missing = df.isna().sum()

print(
    missing[missing > 0]
    .sort_values(ascending=False)
)


# ------------------------------------------------------------
# 10. UNIQUE CITIES
# ------------------------------------------------------------

print("\n\nCITIES")
print("-" * 60)

print("Number of cities:", df["city"].nunique())

print(
    df["city"]
    .value_counts()
    .head(20)
)


print("\n" + "=" * 60)
print("QUALITY CHECK COMPLETED")
print("=" * 60)