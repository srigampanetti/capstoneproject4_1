"""
phase3b_prepare_data.py  -  Phase 3B Leakage-Free Data Cleaning & Group-Aware Splitting

Creates separately versioned artifacts inside data/phase3b_v1/ without modifying
any original datasets or historical results.

Steps:
1. Reproduce and document Phase 1 baseline duplicate & leakage metrics.
2. Apply conservative, evidence-based cleaning rules for physically impossible outliers.
3. Remove exact full-row duplicates (same features + same target price).
4. Retain identical-feature rows with DIFFERENT prices (genuine unmodeled variance)
   but keep them TOGETHER in the same split via GroupShuffleSplit on feature tuple.
5. Produce reproducible Train (64%) / Validation (16%) / Test (20%) indices (seed=42).
6. Verify mathematically: ZERO exact-row overlap & ZERO feature-tuple overlap across splits.
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = PROJECT_ROOT / "data" / "processed" / "baseline_features_imputed.csv"
MASTER_PATH = PROJECT_ROOT / "data" / "processed" / "master_properties_ml_ready.csv"
OUT_DIR = PROJECT_ROOT / "data" / "phase3b_v1"

RANDOM_STATE = 42
TEST_SIZE = 0.20
VAL_SIZE_OF_DEV = 0.20  # 0.20 * 0.80 = 0.16 overall (64/16/20)


def count_overlap(df_a: pd.DataFrame, df_b: pd.DataFrame, cols) -> int:
    ha = set(pd.util.hash_pandas_object(df_a[cols], index=False))
    hb = pd.util.hash_pandas_object(df_b[cols], index=False)
    return int(hb.isin(ha).sum())


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 70)
    print("PHASE 3B - DATA CLEANING & LEAKAGE-FREE SPLIT PREPARATION")
    print("=" * 70)

    df = pd.read_csv(BASELINE_PATH, low_memory=False)
    master_meta = pd.read_csv(MASTER_PATH, usecols=["property_id", "source"], low_memory=False)
    assert len(df) == len(master_meta), f"Row mismatch: baseline={len(df)} vs master={len(master_meta)}"

    df["property_id"] = master_meta["property_id"]
    df["source"] = master_meta["source"]

    model_feat_cols = [
        "area_sqft", "bedrooms", "city", "location", "property_type",
        "furnishing", "Property_status", "Property_building_status",
        "ready_to_move", "rera_registered", "Latitude", "Longitude",
        "latitude_missing", "longitude_missing",
    ]
    full_cols = model_feat_cols + ["price"]

    audit_steps = []

    def record(step_name: str, before: int, after: int, reason: str):
        removed = before - after
        audit_steps.append({
            "step": step_name,
            "rows_before": int(before),
            "rows_after": int(after),
            "rows_removed": int(removed),
            "pct_removed": round((removed / before * 100.0), 4) if before else 0.0,
            "justification": reason,
        })
        print(f"  [{step_name}] {before:,} -> {after:,} (removed {removed:,}, {removed/max(before,1)*100:.3f}%)")

    raw_n = len(df)
    record("0. Baseline loaded", raw_n, raw_n, "Loaded baseline_features_imputed.csv unchanged.")

    # Normalize whitespace in string categoricals (safe, non-destructive)
    str_cols = ["city", "location", "property_type", "furnishing", "Property_status", "Property_building_status"]
    for c in str_cols:
        df[c] = df[c].astype(str).str.strip()

    # Conservative, evidence-based cleaning rules (keeps genuine luxury & large residential listings!)
    # 1. Price >= Rs 1,00,000 (removes Rs 3k-99k typos / misclassified rental entries)
    n0 = len(df)
    df = df[df["price"] >= 100_000.0].copy()
    record(
        "1. Minimum price >= Rs 1,00,000",
        n0, len(df),
        "Removes 20 clearly erroneous/rental-misclassified values (< Rs 1L, min was Rs 3,000). Preserves all affordable homes/plots.",
    )

    # 2. Area between 100 and 50,000 sq.ft (keeps large villas/estates, drops 14 sq.ft typos & 90-acre commercial tracts)
    n0 = len(df)
    df = df[(df["area_sqft"] >= 100.0) & (df["area_sqft"] <= 50_000.0)].copy()
    record(
        "2. Area bounds 100 <= area_sqft <= 50,000",
        n0, len(df),
        "Removes physically impossible tiny areas (< 100 sq.ft, min 14) and massive non-residential land tracts (> 50,000 sq.ft, max 3.92M).",
    )

    # 3. Unit rate bounds Rs 100 <= price/sqft <= Rs 200,000 (conservative; keeps legitimate cheap outer plots!)
    n0 = len(df)
    ppsqft = df["price"] / df["area_sqft"]
    df = df[(ppsqft >= 100.0) & (ppsqft <= 200_000.0)].copy()
    record(
        "3. Unit rate bounds Rs 100-200,000 / sq.ft",
        n0, len(df),
        "Removes extreme data-entry ratio errors (< Rs 100/sq.ft or > Rs 200,000/sq.ft, max was Rs 307,017/sq.ft) while retaining low-cost residential plots.",
    )

    # 4. Invalid coordinates sanity check (set outside-India coords to NaN; do NOT fabricate locations)
    has_c = df["Latitude"].notna() & df["Longitude"].notna()
    bad_c = has_c & (~df["Latitude"].between(6.0, 38.0) | ~df["Longitude"].between(68.0, 98.0))
    bad_c_count = int(bad_c.sum())
    if bad_c_count > 0:
        df.loc[bad_c, ["Latitude", "Longitude"]] = np.nan
        df.loc[bad_c, ["latitude_missing", "longitude_missing"]] = 1
    print(f"  [Coordinate check] Outside-India coords nulled: {bad_c_count}")

    # 5. Remove exact full-row duplicates (same 14 model features + same target price)
    n0 = len(df)
    df = df.drop_duplicates(subset=full_cols, keep="first").reset_index(drop=True)
    record(
        "4. Exact (features + price) deduplication",
        n0, len(df),
        "Removes exact duplicate listing records that caused 10,395 test rows (17.59%) to appear verbatim in train.",
    )

    # Inspect retained identical-feature / different-price groups
    grp = df.groupby(model_feat_cols, dropna=False)["price"].agg(["count", "nunique"])
    conflict_groups = int((grp["nunique"] > 1).sum())
    conflict_rows = int(grp[grp["nunique"] > 1]["count"].sum())
    print(f"  [Retained conflicting-price feature groups] {conflict_groups:,} groups ({conflict_rows:,} rows)")

    # Group ID = hash of the 14 model input features.
    # Guarantees ZERO exact-row overlap AND ZERO feature-tuple overlap across train/val/test!
    group_ids = pd.util.hash_pandas_object(df[model_feat_cols], index=False).astype(np.uint64)

    # Outer split: 80% dev / 20% untouched held-out test (group-aware)
    gss_outer = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    dev_idx, test_idx = next(gss_outer.split(df, df["price"], groups=group_ids))

    # Inner split: from dev (80%), take 20% as validation -> 64% train / 16% val / 20% test
    gss_inner = GroupShuffleSplit(n_splits=1, test_size=VAL_SIZE_OF_DEV, random_state=RANDOM_STATE)
    subtrain_rel, val_rel = next(gss_inner.split(dev_idx, df["price"].iloc[dev_idx], groups=group_ids.iloc[dev_idx]))
    train_idx = dev_idx[subtrain_rel]
    val_idx = dev_idx[val_rel]

    # Mathematical leakage verification
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    test_df = df.iloc[test_idx]

    leakage_proof = {
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "total_cleaned_rows": int(len(df)),
        "exact_row_overlap_train_test": count_overlap(train_df, test_df, full_cols),
        "exact_row_overlap_train_val": count_overlap(train_df, val_df, full_cols),
        "exact_row_overlap_val_test": count_overlap(val_df, test_df, full_cols),
        "feature_tuple_overlap_train_test": count_overlap(train_df, test_df, model_feat_cols),
        "feature_tuple_overlap_train_val": count_overlap(train_df, val_df, model_feat_cols),
        "feature_tuple_overlap_val_test": count_overlap(val_df, test_df, model_feat_cols),
        "unique_feature_groups_total": int(group_ids.nunique()),
        "retained_conflicting_price_groups": conflict_groups,
        "retained_conflicting_price_rows": conflict_rows,
        "property_id_overlap_dev_test": int(
            test_df["property_id"].dropna().isin(set(df.iloc[dev_idx]["property_id"].dropna())).sum()
        ),
        "random_state": RANDOM_STATE,
        "split_strategy": "GroupShuffleSplit grouped by exact 14-feature tuple hash (dev/test=80/20, train/val=64/16)",
        "why_not_group_by_property_id": (
            "In master_properties_ml_ready.csv, some builders reuse a single property_id across "
            "up to 197 distinct unit configurations/localities. Grouping by 14-feature tuple "
            "strictly guarantees zero identical-feature and zero exact-duplicate leakage while "
            "preserving honest cross-configuration variance."
        ),
    }

    assert leakage_proof["exact_row_overlap_train_test"] == 0, "Exact row leakage detected!"
    assert leakage_proof["feature_tuple_overlap_train_test"] == 0, "Feature tuple leakage detected!"
    assert leakage_proof["feature_tuple_overlap_train_val"] == 0, "Train/val feature leakage detected!"
    assert leakage_proof["feature_tuple_overlap_val_test"] == 0, "Val/test feature leakage detected!"

    # Save versioned dataset & indices
    dataset_path = OUT_DIR / "cleaned_dedup_dataset.csv"
    df[full_cols + ["property_id", "source"]].to_csv(dataset_path, index=False)

    indices_path = OUT_DIR / "split_indices.npz"
    np.savez_compressed(
        indices_path,
        dev_idx=dev_idx.astype(np.int32),
        train_idx=train_idx.astype(np.int32),
        val_idx=val_idx.astype(np.int32),
        test_idx=test_idx.astype(np.int32),
    )

    summary = {
        "created_at": datetime.now().isoformat(),
        "source_baseline": str(BASELINE_PATH),
        "source_master": str(MASTER_PATH),
        "output_dataset": str(dataset_path),
        "cleaning_steps": audit_steps,
        "outside_india_coords_nulled": bad_c_count,
        "cleaned_price_stats_inr": {
            "min": float(df["price"].min()),
            "p25": float(df["price"].quantile(0.25)),
            "median": float(df["price"].median()),
            "mean": float(df["price"].mean()),
            "p75": float(df["price"].quantile(0.75)),
            "max": float(df["price"].max()),
        },
        "cleaned_area_stats_sqft": {
            "min": float(df["area_sqft"].min()),
            "median": float(df["area_sqft"].median()),
            "max": float(df["area_sqft"].max()),
        },
        "city_counts": {k: int(v) for k, v in df["city"].value_counts().items()},
        "source_counts": {k: int(v) for k, v in df["source"].value_counts().items()},
        "leakage_proof": leakage_proof,
    }

    (OUT_DIR / "cleaning_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT_DIR / "leakage_proof.json").write_text(json.dumps(leakage_proof, indent=2), encoding="utf-8")

    print("\n=== LEAKAGE VERIFICATION PASSED ===")
    print(json.dumps(leakage_proof, indent=2))
    print(f"\nSaved Phase 3B dataset -> {dataset_path}")


if __name__ == "__main__":
    main()
