import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from scipy.sparse import hstack

FILE = "data/processed/baseline_features_imputed.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== BASELINE ERROR ANALYSIS ==========")

X = df.drop(columns=["price"])
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

categorical_columns = [
    "city",
    "location",
    "property_type",
    "furnishing",
    "Property_status",
    "Property_building_status",
    "ready_to_move",
    "rera_registered"
]

numeric_columns = [
    "area_sqft",
    "bedrooms",
    "Latitude",
    "Longitude",
    "latitude_missing",
    "longitude_missing"
]

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_train_cat = encoder.fit_transform(
    X_train[categorical_columns]
)

X_test_cat = encoder.transform(
    X_test[categorical_columns]
)

X_train_num = X_train[numeric_columns].values
X_test_num = X_test[numeric_columns].values

X_train_final = hstack([
    X_train_num,
    X_train_cat
])

X_test_final = hstack([
    X_test_num,
    X_test_cat
])

print("\n========== TRAINING MODEL ==========")

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=20,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_final, y_train)

print("Training complete.")

predictions = model.predict(X_test_final)

# -------------------------------------------------
# Error table
# -------------------------------------------------

results = X_test.copy()

results["actual_price"] = y_test.values
results["predicted_price"] = predictions

results["absolute_error"] = (
    results["actual_price"] -
    results["predicted_price"]
).abs()

results["percentage_error"] = (
    results["absolute_error"] /
    results["actual_price"]
) * 100

print("\n========== ERROR SUMMARY ==========")

print(
    results[
        [
            "actual_price",
            "predicted_price",
            "absolute_error",
            "percentage_error"
        ]
    ].describe()
)

print("\n========== 20 LARGEST ERRORS ==========")

print(
    results[
        [
            "city",
            "location",
            "property_type",
            "area_sqft",
            "bedrooms",
            "actual_price",
            "predicted_price",
            "absolute_error",
            "percentage_error"
        ]
    ]
    .sort_values("absolute_error", ascending=False)
    .head(20)
    .to_string(index=False)
)

print("\n========== ERROR BY CITY ==========")

city_error = (
    results
    .groupby("city")
    .agg(
        records=("actual_price", "count"),
        mean_absolute_error=("absolute_error", "mean"),
        median_absolute_error=("absolute_error", "median")
    )
    .sort_values(
        "mean_absolute_error",
        ascending=False
    )
)

print(city_error.to_string())

results.to_csv(
    "data/processed/model_error_analysis.csv",
    index=False
)

print(
    "\nSaved to: "
    "data/processed/model_error_analysis.csv"
)