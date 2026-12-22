import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

INPUT_FILE = "data/processed/baseline_features_imputed.csv"

df = pd.read_csv(INPUT_FILE, low_memory=False)

print("========== ML ENCODING + TRAIN/TEST SPLIT ==========")

# Target
X = df.drop(columns=["price"])
y = df["price"]

print("Total rows:", len(df))
print("Features before encoding:", X.shape[1])

# -------------------------------------------------
# Train / test split
# -------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\n========== TRAIN / TEST SPLIT ==========")

print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# -------------------------------------------------
# Categorical columns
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

# -------------------------------------------------
# Fit encoder ONLY on training data
# -------------------------------------------------

encoder = OneHotEncoder(
    handle_unknown="ignore",
    sparse_output=True
)

X_train_encoded = encoder.fit_transform(
    X_train[categorical_columns]
)

X_test_encoded = encoder.transform(
    X_test[categorical_columns]
)

# -------------------------------------------------
# Numeric columns
# -------------------------------------------------

numeric_columns = [
    "area_sqft",
    "bedrooms",
    "Latitude",
    "Longitude",
    "latitude_missing",
    "longitude_missing"
]

X_train_numeric = X_train[numeric_columns].values
X_test_numeric = X_test[numeric_columns].values

# -------------------------------------------------
# Combine numeric + categorical features
# -------------------------------------------------

from scipy.sparse import hstack

X_train_final = hstack([
    X_train_numeric,
    X_train_encoded
])

X_test_final = hstack([
    X_test_numeric,
    X_test_encoded
])

print("\n========== ENCODED DATA ==========")

print("Training matrix shape:", X_train_final.shape)
print("Testing matrix shape:", X_test_final.shape)

print("Number of encoded categorical features:",
      X_train_encoded.shape[1])

print("\nTarget training shape:", y_train.shape)
print("Target testing shape:", y_test.shape)