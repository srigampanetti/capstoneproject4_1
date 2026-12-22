import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy.sparse import hstack
import numpy as np

FILE = "data/processed/baseline_features_imputed.csv"

df = pd.read_csv(FILE, low_memory=False)

print("========== RANDOM FOREST BASELINE ==========")

# -------------------------------------------------
# Separate X and y
# -------------------------------------------------

X = df.drop(columns=["price"])
y = df["price"]

# -------------------------------------------------
# Train / test split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# -------------------------------------------------
# Columns
# -------------------------------------------------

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

# -------------------------------------------------
# One-hot encoding
# -------------------------------------------------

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

# -------------------------------------------------
# Numeric features
# -------------------------------------------------

X_train_num = X_train[numeric_columns].values
X_test_num = X_test[numeric_columns].values

# -------------------------------------------------
# Combine
# -------------------------------------------------

X_train_final = hstack([
    X_train_num,
    X_train_cat
])

X_test_final = hstack([
    X_test_num,
    X_test_cat
])

print("Training shape:", X_train_final.shape)
print("Testing shape:", X_test_final.shape)

# -------------------------------------------------
# Random Forest
# -------------------------------------------------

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

# -------------------------------------------------
# Predictions
# -------------------------------------------------

print("\n========== PREDICTION ==========")

predictions = model.predict(X_test_final)

# -------------------------------------------------
# Evaluation
# -------------------------------------------------

mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

print("\n========== MODEL RESULTS ==========")

print("MAE :", mae)
print("RMSE:", rmse)
print("R²  :", r2)