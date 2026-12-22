import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from scipy.sparse import hstack
import joblib
import os

def load_and_preprocess_data(input_file="data/processed/baseline_features_imputed.csv"):
    """
    Leakage-safe ML preprocessing pipeline.
    Loads data, splits, and learns parameters ONLY from the training set.
    """
    df = pd.read_csv(input_file, low_memory=False)
    
    print("========== ML PREPROCESSING ==========")
    print(f"Total rows loaded: {len(df)}")
    
    # Target definition
    target = "price"
    
    # -------------------------------------------------
    # 1. Train / Test Split
    # -------------------------------------------------
    X = df.drop(columns=[target])
    y = df[target]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    
    # Keep original X_test for analysis
    X_test_original = X_test.copy()
    
    # -------------------------------------------------
    # 2. Location Normalization (Leakage-safe)
    # -------------------------------------------------
    # Learn frequent locations from TRAIN ONLY
    location_counts = X_train["location"].value_counts()
    valid_locations = location_counts[location_counts >= 20].index
    
    # Transform TRAIN
    train_rare_mask = ~X_train["location"].isin(valid_locations)
    X_train.loc[train_rare_mask, "location"] = "Other"
    
    # Transform TEST
    test_rare_mask = ~X_test["location"].isin(valid_locations)
    X_test.loc[test_rare_mask, "location"] = "Other"
    
    print(f"Rare locations mapped to 'Other' in TRAIN: {train_rare_mask.sum()}")
    print(f"Rare/Unseen locations mapped to 'Other' in TEST: {test_rare_mask.sum()}")
    
    # -------------------------------------------------
    # 3. Coordinate Imputation (Leakage-safe)
    # -------------------------------------------------
    # Learn medians from TRAIN ONLY
    lat_median = X_train["Latitude"].median()
    lon_median = X_train["Longitude"].median()
    
    # Transform TRAIN
    X_train["Latitude"] = X_train["Latitude"].fillna(lat_median)
    X_train["Longitude"] = X_train["Longitude"].fillna(lon_median)
    
    # Transform TEST
    X_test["Latitude"] = X_test["Latitude"].fillna(lat_median)
    X_test["Longitude"] = X_test["Longitude"].fillna(lon_median)
    
    print(f"Latitude median used: {lat_median}")
    print(f"Longitude median used: {lon_median}")
    
    # -------------------------------------------------
    # 4. Feature Grouping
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
    # 5. One-Hot Encoding (Leakage-safe)
    # -------------------------------------------------
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=True)
    
    # Fit & Transform TRAIN
    X_train_cat = encoder.fit_transform(X_train[categorical_columns])
    
    # Transform TEST
    X_test_cat = encoder.transform(X_test[categorical_columns])
    
    # Extract feature names
    cat_feature_names = encoder.get_feature_names_out(categorical_columns)
    all_feature_names = numeric_columns + list(cat_feature_names)
    
    # -------------------------------------------------
    # 6. Final Matrices
    # -------------------------------------------------
    X_train_num = X_train[numeric_columns].values
    X_test_num = X_test[numeric_columns].values
    
    X_train_final = hstack([X_train_num, X_train_cat])
    X_test_final = hstack([X_test_num, X_test_cat])
    
    print(f"Final training matrix shape: {X_train_final.shape}")
    print(f"Final testing matrix shape: {X_test_final.shape}")
    
    # Return everything needed
    return {
        "X_train": X_train_final,
        "X_test": X_test_final,
        "y_train": y_train,
        "y_test": y_test,
        "X_test_original": X_test_original,
        "encoder": encoder,
        "location_mapping": valid_locations,
        "coordinate_medians": {"Latitude": lat_median, "Longitude": lon_median},
        "feature_names": all_feature_names,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns
    }
