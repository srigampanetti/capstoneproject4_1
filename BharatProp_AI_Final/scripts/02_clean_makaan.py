import pandas as pd
import numpy as np
import os

# ============================================================
# 1. FILE PATHS
# ============================================================

INPUT_FILE = "data/raw/Makaan_Properties_Buy.csv"
OUTPUT_FILE = "data/staging/makaan_cleaned.csv"


# ============================================================
# 2. LOAD RAW DATA
# ============================================================

print("Loading Makaan dataset...")

df = pd.read_csv(
    INPUT_FILE,
    encoding="cp1252",
    low_memory=False
)

print(f"Original shape: {df.shape}")


# ============================================================
# 3. REMOVE COMPLETELY EMPTY COLUMNS
# ============================================================

empty_columns = df.columns[df.isna().all()].tolist()

if empty_columns:
    print("\nRemoving completely empty columns:")
    print(empty_columns)

    df = df.drop(columns=empty_columns)


# ============================================================
# 4. REMOVE EXACT DUPLICATES
# ============================================================

duplicates = df.duplicated().sum()

print(f"\nDuplicate rows found: {duplicates}")

if duplicates > 0:
    df = df.drop_duplicates()


# ============================================================
# 5. CLEAN PRICE
# ============================================================

print("\nCleaning Price...")

# Example:
# "75,00,000" -> 7500000
# "2,36,88,000" -> 23688000

df["Price"] = (
    df["Price"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("₹", "", regex=False)
    .str.strip()
)

df["Price"] = pd.to_numeric(df["Price"], errors="coerce")


# ============================================================
# 6. CLEAN AREA / SIZE
# ============================================================

print("Cleaning Size...")

# Example:
# "1,750 sq ft" -> 1750

df["Size"] = (
    df["Size"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.extract(r"([\d.]+)", expand=False)
)

df["Size"] = pd.to_numeric(df["Size"], errors="coerce")


# ============================================================
# 7. CLEAN PRICE PER UNIT AREA
# ============================================================

print("Cleaning Price_per_unit_area...")

df["Price_per_unit_area"] = (
    df["Price_per_unit_area"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.extract(r"([\d.]+)", expand=False)
)

df["Price_per_unit_area"] = pd.to_numeric(
    df["Price_per_unit_area"],
    errors="coerce"
)


# ============================================================
# 8. CLEAN BHK
# ============================================================

print("Cleaning No_of_BHK...")

# Example:
# "3 BHK" -> 3
# "2 BHK" -> 2
# "0 BHK" -> 0

df["No_of_BHK"] = (
    df["No_of_BHK"]
    .astype(str)
    .str.extract(r"(\d+)", expand=False)
)

df["No_of_BHK"] = pd.to_numeric(
    df["No_of_BHK"],
    errors="coerce"
)


# ============================================================
# 9. CLEAN TEXT COLUMNS
# ============================================================

text_columns = [
    "Property_Name",
    "Property_id",
    "Property_type",
    "Property_status",
    "Builder_name",
    "City_name",
    "Locality_Name",
    "Sub_urban_name",
    "is_furnished",
    "Listing_Category"
]

for column in text_columns:

    if column in df.columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )


# ============================================================
# 10. STANDARDIZE CITY AND LOCALITY
# ============================================================

print("Standardizing location fields...")

df["City_name"] = (
    df["City_name"]
    .str.strip()
    .str.title()
)

df["Locality_Name"] = (
    df["Locality_Name"]
    .str.strip()
)


# ============================================================
# 11. CONVERT BOOLEAN COLUMNS
# ============================================================

boolean_columns = [
    "is_RERA_registered",
    "is_ready_to_move",
    "is_plot",
    "is_Apartment",
    "is_commercial_Listing",
    "is_PentaHouse",
    "is_studio"
]

for column in boolean_columns:

    if column in df.columns:

        df[column] = df[column].astype("boolean")


# ============================================================
# 12. CREATE STANDARDIZED COLUMNS
# ============================================================

print("\nCreating standardized columns...")


# Property ID
df["property_id"] = df["Property_id"]


# Property type
df["property_type"] = df["Property_type"]


# City
df["city"] = df["City_name"]


# Location
df["location"] = df["Locality_Name"]


# Price
df["price"] = df["Price"]


# Area
df["area_sqft"] = df["Size"]


# Bedrooms
df["bedrooms"] = df["No_of_BHK"]


# Price per square foot
df["price_per_sqft"] = df["Price_per_unit_area"]


# RERA
df["rera_registered"] = df["is_RERA_registered"]


# Ready to move
df["ready_to_move"] = df["is_ready_to_move"]


# Furnishing
df["furnishing"] = df["is_furnished"]


# Source
df["source"] = "Makaan"


# ============================================================
# 13. VALIDATE CORE NUMERIC FIELDS
# ============================================================

print("\nChecking invalid core values...")

# Price should be greater than zero
invalid_price = (
    df["price"].isna() |
    (df["price"] <= 0)
)

# Area should be greater than zero
invalid_area = (
    df["area_sqft"].isna() |
    (df["area_sqft"] <= 0)
)

# Bedrooms cannot be negative
invalid_bedrooms = (
    df["bedrooms"].isna() |
    (df["bedrooms"] < 0)
)

invalid_rows = (
    invalid_price |
    invalid_area |
    invalid_bedrooms
)

print(f"Invalid price rows: {invalid_price.sum()}")
print(f"Invalid area rows: {invalid_area.sum()}")
print(f"Invalid bedroom rows: {invalid_bedrooms.sum()}")
print(f"Total invalid core rows: {invalid_rows.sum()}")


# ============================================================
# 14. REMOVE INVALID CORE RECORDS
# ============================================================

df = df.loc[~invalid_rows].copy()


# ============================================================
# 15. RE-CALCULATE PRICE PER SQFT
# ============================================================

print("\nRecalculating price per square foot...")

df["price_per_sqft_calculated"] = (
    df["price"] / df["area_sqft"]
)


# ============================================================
# 16. CHECK FOR EXTREME VALUES
# ============================================================

print("\nChecking extreme values...")

print(
    "Price range:",
    df["price"].min(),
    "to",
    df["price"].max()
)

print(
    "Area range:",
    df["area_sqft"].min(),
    "to",
    df["area_sqft"].max()
)

print(
    "Price/sqft range:",
    df["price_per_sqft_calculated"].min(),
    "to",
    df["price_per_sqft_calculated"].max()
)


# ============================================================
# 17. FINAL COLUMN SELECTION
# ============================================================

final_columns = [
    "property_id",
    "property_type",
    "city",
    "location",
    "price",
    "area_sqft",
    "price_per_sqft",
    "price_per_sqft_calculated",
    "bedrooms",
    "rera_registered",
    "ready_to_move",
    "furnishing",
    "Property_status",
    "Property_building_status",
    "Builder_name",
    "Posted_On",
    "Latitude",
    "Longitude",
    "listing_domain_score",
    "source"
]

# Keep only columns that actually exist
final_columns = [
    column for column in final_columns
    if column in df.columns
]

df_clean = df[final_columns].copy()


# ============================================================
# 18. FINAL MISSING VALUE REPORT
# ============================================================

print("\nFinal missing-value report:")

missing = df_clean.isna().sum()

print(
    missing[missing > 0]
    .sort_values(ascending=False)
)


# ============================================================
# 19. SAVE CLEAN DATA
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

df_clean.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 20. FINAL SUMMARY
# ============================================================

print("\n========================================")
print("MAKAAN CLEANING COMPLETED")
print("========================================")

print(f"Final shape: {df_clean.shape}")

print(f"Saved to: {OUTPUT_FILE}")

print("\nFinal columns:")
print(df_clean.columns.tolist())

print("\nFirst 5 cleaned records:")
print(df_clean.head())