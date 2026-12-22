import pandas as pd
import os

# ============================================================
# 1. FILE PATHS
# ============================================================

MAKAAN_FILE = "data/staging/makaan_cleaned.csv"
RE_FILE = "data/staging/re_cleaned.csv"

OUTPUT_FILE = "data/processed/master_properties.csv"


# ============================================================
# 2. LOAD CLEANED DATASETS
# ============================================================

print("=" * 60)
print("LOADING CLEANED DATASETS")
print("=" * 60)

print("\nLoading Makaan...")
makaan = pd.read_csv(MAKAAN_FILE)

print(f"Makaan shape: {makaan.shape}")

print("\nLoading RE_Combined...")
re_data = pd.read_csv(RE_FILE)

print(f"RE_Combined shape: {re_data.shape}")


# ============================================================
# 3. CHECK SOURCE INFORMATION
# ============================================================

print("\n" + "=" * 60)
print("SOURCE CHECK")
print("=" * 60)

print("\nMakaan source values:")
print(makaan["source"].value_counts(dropna=False))

print("\nRE_Combined source values:")
print(re_data["source"].value_counts(dropna=False))


# ============================================================
# 4. FIND DIFFERENT COLUMNS
# ============================================================

print("\n" + "=" * 60)
print("COLUMN COMPARISON")
print("=" * 60)

makaan_columns = set(makaan.columns)
re_columns = set(re_data.columns)

only_makaan = sorted(makaan_columns - re_columns)
only_re = sorted(re_columns - makaan_columns)
common_columns = sorted(makaan_columns & re_columns)

print("\nColumns only in Makaan:")
print(only_makaan)

print("\nColumns only in RE_Combined:")
print(only_re)

print("\nCommon columns:")
print(common_columns)


# ============================================================
# 5. CREATE COMMON COLUMN SET
# ============================================================

print("\n" + "=" * 60)
print("ALIGNING COLUMNS")
print("=" * 60)

# Union of all columns
all_columns = sorted(
    makaan_columns | re_columns
)

print(f"\nTotal columns after alignment: {len(all_columns)}")


# Add missing columns to each dataset
for column in all_columns:

    if column not in makaan.columns:
        makaan[column] = pd.NA

    if column not in re_data.columns:
        re_data[column] = pd.NA


# Make sure both datasets have the exact same column order
makaan = makaan[all_columns]
re_data = re_data[all_columns]


# ============================================================
# 6. MERGE / CONCATENATE
# ============================================================

print("\n" + "=" * 60)
print("MERGING DATASETS")
print("=" * 60)

master = pd.concat(
    [makaan, re_data],
    ignore_index=True
)

print(f"\nMakaan records: {len(makaan):,}")
print(f"RE_Combined records: {len(re_data):,}")
print(f"Master records: {len(master):,}")


# ============================================================
# 7. CHECK SOURCE DISTRIBUTION
# ============================================================

print("\n" + "=" * 60)
print("SOURCE DISTRIBUTION")
print("=" * 60)

print(
    master["source"]
    .value_counts(dropna=False)
)


# ============================================================
# 8. CHECK PROPERTY ID
# ============================================================

print("\n" + "=" * 60)
print("PROPERTY ID CHECK")
print("=" * 60)

missing_ids = master["property_id"].isna().sum()

duplicate_ids = master["property_id"].duplicated().sum()

print(f"\nMissing property IDs: {missing_ids:,}")
print(f"Duplicate property IDs: {duplicate_ids:,}")


# ============================================================
# 9. CHECK DUPLICATE COMPLETE RECORDS
# ============================================================

duplicate_rows = master.duplicated().sum()

print(f"\nDuplicate complete rows: {duplicate_rows:,}")


# ============================================================
# 10. CHECK CORE FIELDS
# ============================================================

print("\n" + "=" * 60)
print("CORE FIELD CHECK")
print("=" * 60)

core_columns = [
    "property_id",
    "price",
    "area_sqft",
    "bedrooms",
    "city",
    "location",
    "property_type",
    "source"
]

for column in core_columns:

    if column in master.columns:

        missing = master[column].isna().sum()

        print(
            f"{column:25s} missing: {missing:,}"
        )


# ============================================================
# 11. FINAL DATASET SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("MASTER DATASET SUMMARY")
print("=" * 60)

print("\nShape:")
print(master.shape)

print("\nColumns:")
print(master.columns.tolist())

print("\nData types:")
print(master.dtypes)


# ============================================================
# 12. SAVE MASTER DATASET
# ============================================================

os.makedirs(
    os.path.dirname(OUTPUT_FILE),
    exist_ok=True
)

master.to_csv(
    OUTPUT_FILE,
    index=False,
    encoding="utf-8"
)


# ============================================================
# 13. VERIFY SAVED FILE
# ============================================================

print("\n" + "=" * 60)
print("VERIFYING SAVED FILE")
print("=" * 60)

saved = pd.read_csv(OUTPUT_FILE)

print(f"\nSaved file shape: {saved.shape}")

print(f"Saved location: {OUTPUT_FILE}")


# ============================================================
# 14. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 60)
print("MERGE COMPLETED SUCCESSFULLY")
print("=" * 60)

print("\nMaster dataset created:")
print(OUTPUT_FILE)

print("\nFirst 5 records:")
print(saved.head())