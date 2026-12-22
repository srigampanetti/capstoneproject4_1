import pandas as pd

FILE = "data/processed/master_properties_clean_final.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== READY TO MOVE ==========")

print(
    df["ready_to_move"]
    .value_counts(dropna=False)
)

print("\n========== RERA REGISTERED ==========")

print(
    df["rera_registered"]
    .value_counts(dropna=False)
)

print("\n========== READY TO MOVE × RERA ==========")

print(
    pd.crosstab(
        df["ready_to_move"],
        df["rera_registered"],
        dropna=False
    )
)