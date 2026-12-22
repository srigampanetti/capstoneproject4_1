import pandas as pd
import numpy as np
import os

# ============================================================
# 1. FILE PATHS
# ============================================================

INPUT_FILE = "data/raw/RE_Combined_Data.xlsx"
OUTPUT_FILE = "data/staging/re_cleaned.csv"


# ============================================================
# 2. LOAD DATA
# ============================================================

print("Loading RE_Combined dataset...")

df = pd.read_excel(INPUT_FILE)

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

print("\nCleaning PRICE...")

df["PRICE"] = (
    df["PRICE"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("₹", "", regex=False)
    .str.strip()
)

df["PRICE"] = pd.to_numeric(
    df["PRICE"],
    errors="coerce"
)

# NOTE: Raw PRICE values are stored in two different non-rupee units:
#   Group A (PRICE < 1000)  : values are in CRORES   (e.g. 2.63 means ₹2.63 crore)
#   Group B (PRICE >= 1000) : values are PRICE/SQFT  (e.g. 43 means ₹43 per sqft)
# PRICE_SQFT in this dataset = PRICE (Group B) or is correctly populated from raw.
# Unit conversion is applied AFTER area columns are parsed (see Step 5b below).


# ============================================================
# 6. CLEAN PRICE PER SQFT
# ============================================================

print("Cleaning PRICE_SQFT...")

df["PRICE_SQFT"] = (
    df["PRICE_SQFT"]
    .astype(str)
    .str.replace(",", "", regex=False)
    .str.replace("₹", "", regex=False)
    .str.strip()
)

df["PRICE_SQFT"] = pd.to_numeric(
    df["PRICE_SQFT"],
    errors="coerce"
)


# ============================================================
# 7. CLEAN AREA COLUMNS
# ============================================================

print("Cleaning area columns...")

area_columns = [
    "CARPET_SQFT",
    "SUPERBUILTUP_SQFT"
]

for column in area_columns:

    if column in df.columns:

        df[column] = (
            df[column]
            .astype(str)
            .str.replace(",", "", regex=False)
            .str.extract(r"([\d.]+)", expand=False)
        )

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )


# ============================================================
# 5b. PRICE UNIT CLASSIFICATION & CONVERSION
# ============================================================
print("\nApplying mathematical PRICE unit classification...")

import numpy as np

# Best available area
area_for_conversion = df["SUPERBUILTUP_SQFT"].combine_first(df["CARPET_SQFT"])
valid_mask = df["PRICE"].notna() & df["PRICE_SQFT"].notna() & area_for_conversion.notna() & (area_for_conversion > 0)

implied_crores = (df["PRICE"] * 10_000_000) / area_for_conversion
implied_lakhs = (df["PRICE"] * 100_000) / area_for_conversion
implied_rent = df["PRICE"] / area_for_conversion

tol = 0.15
is_crore = np.isclose(implied_crores, df["PRICE_SQFT"], rtol=tol) & valid_mask
is_lakh = np.isclose(implied_lakhs, df["PRICE_SQFT"], rtol=tol) & valid_mask
is_rent = np.isclose(implied_rent, df["PRICE_SQFT"], rtol=tol) & valid_mask

# Conflict resolution: if a record matches multiple rules, mark it as ambiguous
conflict_mask = (is_crore.astype(int) + is_lakh.astype(int) + is_rent.astype(int)) > 1
is_crore[conflict_mask] = False
is_lakh[conflict_mask] = False
is_rent[conflict_mask] = False

is_ambiguous = ~(is_crore | is_lakh | is_rent)

df["price_unit_class"] = "AMBIGUOUS"
df.loc[is_crore, "price_unit_class"] = "SALE_CRORE"
df.loc[is_lakh, "price_unit_class"] = "SALE_LAKH"
df.loc[is_rent, "price_unit_class"] = "RENTAL"

# Preserve provenance
df["raw_PRICE"] = df["PRICE"]
df["price_reconstructed"] = df["PRICE_SQFT"] * area_for_conversion

# Convert valid sales
df.loc[is_crore, "PRICE"] = df.loc[is_crore, "PRICE"] * 10_000_000
df.loc[is_lakh, "PRICE"] = df.loc[is_lakh, "PRICE"] * 100_000

# Report counts
original_rows = len(df)
print(f"  original RE rows: {original_rows}")
print(f"  SALE_CRORE count: {is_crore.sum()}")
print(f"  SALE_LAKH count: {is_lakh.sum()}")
print(f"  RENTAL count: {is_rent.sum()}")
print(f"  AMBIGUOUS count: {is_ambiguous.sum()}")
print(f"  conflicting-rule count: {conflict_mask.sum()}")

# Filter out RENTALS and AMBIGUOUS
df = df[df["price_unit_class"].isin(["SALE_CRORE", "SALE_LAKH"])].copy()
retained_rows = len(df)
print(f"  rows retained for sale modeling: {retained_rows}")
print(f"  rows excluded: {original_rows - retained_rows}")



# ============================================================
# 8. CLEAN BEDROOMS
# ============================================================

print("Cleaning BEDROOM_NUM...")

df["BEDROOM_NUM"] = (
    df["BEDROOM_NUM"]
    .astype(str)
    .str.extract(r"(\d+)", expand=False)
)

df["BEDROOM_NUM"] = pd.to_numeric(
    df["BEDROOM_NUM"],
    errors="coerce"
)


# ============================================================
# 9. CLEAN BATHROOMS
# ============================================================

print("Cleaning BATHROOM_NUM...")

df["BATHROOM_NUM"] = (
    df["BATHROOM_NUM"]
    .astype(str)
    .str.extract(r"([\d.]+)", expand=False)
)

df["BATHROOM_NUM"] = pd.to_numeric(
    df["BATHROOM_NUM"],
    errors="coerce"
)


# ============================================================
# 10. CLEAN FLOOR NUMBERS
# ============================================================

print("Cleaning floor information...")

for column in ["FLOOR_NUM", "TOTAL_FLOOR"]:

    if column in df.columns:

        df[column] = (
            df[column]
            .astype(str)
            .str.extract(r"(\d+)", expand=False)
        )

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )


# ============================================================
# 11. CLEAN AGE
# ============================================================

print("Cleaning AGE...")

if "AGE" in df.columns:

    df["AGE"] = (
        df["AGE"]
        .astype(str)
        .str.extract(r"(\d+)", expand=False)
    )

    df["AGE"] = pd.to_numeric(
        df["AGE"],
        errors="coerce"
    )


# ============================================================
# 12. CLEAN TEXT COLUMNS
# ============================================================

text_columns = [
    "PROP_ID",
    "PROPERTY_TYPE",
    "CITY",
    "ADDRESS",
    "FURNISH",
    "RESALE",
    "OWNTYPE"
]

for column in text_columns:

    if column in df.columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )


# ============================================================
# 13. STANDARDIZE CITY
# ============================================================

print("Standardizing CITY...")

df["CITY"] = (
    df["CITY"]
    .str.strip()
    .str.title()
)


# ============================================================
# 14. STANDARDIZE FURNISHING
# ============================================================

if "FURNISH" in df.columns:

    df["FURNISH"] = (
        df["FURNISH"]
        .str.strip()
        .str.title()
    )


# ============================================================
# 15. CREATE STANDARDIZED COLUMNS
# ============================================================

print("\nCreating standardized columns...")


# Property ID
df["property_id"] = df["PROP_ID"]


# Property type
df["property_type"] = df["PROPERTY_TYPE"]


# City
df["city"] = df["CITY"]


# Location
df["location"] = df["ADDRESS"]


# Price
df["price"] = df["PRICE"]


# ------------------------------------------------------------
# AREA
# ------------------------------------------------------------
# We initially prefer SUPERBUILTUP_SQFT.
# If it is unavailable, use CARPET_SQFT.

df["area_sqft"] = df["SUPERBUILTUP_SQFT"]

df["area_sqft"] = df["area_sqft"].fillna(
    df["CARPET_SQFT"]
)


# Price per sqft
df["price_per_sqft"] = df["PRICE_SQFT"]


# Bedrooms
df["bedrooms"] = df["BEDROOM_NUM"]


# Bathrooms
df["bathrooms"] = df["BATHROOM_NUM"]


# Furnishing
df["furnishing"] = df["FURNISH"]


# Property age
df["property_age"] = df["AGE"]


# Floor
df["floor_number"] = df["FLOOR_NUM"]


# Total floors
df["total_floors"] = df["TOTAL_FLOOR"]


# Resale
df["resale"] = df["RESALE"]


# Seller / owner type
df["seller_type"] = df["OWNTYPE"]


# Source
df["source"] = "RE_Combined"


# ============================================================
# 16. VALIDATE CORE FIELDS
# ============================================================

print("\nChecking invalid core values...")

invalid_price = (
    df["price"].isna() |
    (df["price"] <= 0)
)

invalid_area = (
    df["area_sqft"].isna() |
    (df["area_sqft"] <= 0)
)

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
# 17. REMOVE INVALID CORE RECORDS
# ============================================================

df = df.loc[~invalid_rows].copy()


# ============================================================
# 18. RECALCULATE PRICE PER SQFT
# ============================================================

print("\nRecalculating price per square foot...")

df["price_per_sqft_calculated"] = (
    df["price"] / df["area_sqft"]
)


# ============================================================
# 19. CHECK BASIC RANGES
# ============================================================

print("\nChecking ranges...")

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
# 20. FINAL COLUMN SELECTION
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
    "bathrooms",
    "furnishing",
    "property_age",
    "floor_number",
    "total_floors",
    "resale",
    "seller_type",
    "source"
]

final_columns = [
    column
    for column in final_columns
    if column in df.columns
]

df_clean = df[final_columns].copy()


# ============================================================
# 21. FINAL MISSING VALUE REPORT
# ============================================================

print("\nFinal missing-value report:")

missing = df_clean.isna().sum()

print(
    missing[missing > 0]
    .sort_values(ascending=False)
)


# ============================================================
# 22. SAVE CLEAN DATA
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
# 23. FINAL SUMMARY
# ============================================================

print("\n========================================")
print("RE_COMBINED CLEANING COMPLETED")
print("========================================")

print(f"Final shape: {df_clean.shape}")

print(f"Saved to: {OUTPUT_FILE}")

print("\nFinal columns:")
print(df_clean.columns.tolist())

print("\nFirst 5 cleaned records:")
print(df_clean.head())