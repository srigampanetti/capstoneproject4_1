import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import demo.demo_predict as dp

def test_cli():
    print("Testing demo_predict module loading and prediction pipeline...")
    bundle = dp.load_bundle()
    city_to_locs, loc_coords, coord_medians = dp.load_location_metadata(bundle)
    print(f"Loaded {len(city_to_locs)} cities successfully.")
    
    test_prop = {
        "city": "Bangalore",
        "location": "Whitefield",
        "area_sqft": 1200.0,
        "bedrooms": 2,
        "property_type": "Apartment",
        "furnishing": "Semi-Furnished",
        "Property_status": "Ready to move",
        "Property_building_status": "ACTIVE",
        "ready_to_move": "True",
        "rera_registered": "True",
        "Latitude": 12.9698,
        "Longitude": 77.7500,
        "latitude_missing": 0.0,
        "longitude_missing": 0.0
    }
    
    price = dp.preprocess_and_predict(test_prop, bundle)
    print(f"Predicted price from CLI logic: {price:,.2f}")
    assert price > 100000, "Price prediction failed"
    print("CLI logic test PASSED!")

if __name__ == "__main__":
    test_cli()
