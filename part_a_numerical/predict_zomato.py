import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

DEFAULT_ARTIFACT = Path(__file__).resolve().parents[1] / "models" / "zomato" / "regressor.joblib"
NUMERIC_RANGES = {
    "Delivery_person_Age": (18, 45),
    "Delivery_person_Ratings": (1, 5),
    "Vehicle_condition": (0, 3),
    "multiple_deliveries": (0, 3),
    "Restaurant_latitude": (6, 38),
    "Restaurant_longitude": (68, 98),
    "Delivery_location_latitude": (6, 38),
    "Delivery_location_longitude": (68, 98),
}
CATEGORIES = (
    "Weather_conditions", "Road_traffic_density", "Type_of_order",
    "Type_of_vehicle", "Festival", "City",
)
ORDER_FIELDS = (*NUMERIC_RANGES, "Order_Date", "Time_Orderd", *CATEGORIES)


def load_regressor(artifact_path=DEFAULT_ARTIFACT):
    """Load the selected model together with its fitted preprocessing."""
    bundle = joblib.load(artifact_path)
    if not set(CATEGORIES).issubset(bundle["encoder"].feature_names_in_):
        raise ValueError("Regenerate the Zomato artifact with the current KNN notebook.")
    return bundle


def preprocess_order_inputs(orders, bundle):
    """Convert a table of raw order fields to the training feature order."""
    missing = [column for column in ORDER_FIELDS if column not in orders]
    if missing:
        raise ValueError(f"Missing order fields: {', '.join(missing)}")

    features = pd.DataFrame(index=orders.index)
    for column, (low, high) in NUMERIC_RANGES.items():
        values = pd.to_numeric(orders[column], errors="coerce")
        features[column] = values.where(values.between(low, high))
    # Match the validity rules used during training.
    features["Vehicle_condition"] = features["Vehicle_condition"].where(
    features["Vehicle_condition"].isin([0, 1, 2]),
    )

    features["multiple_deliveries"] = features["multiple_deliveries"].where(
    features["multiple_deliveries"].isin([0, 1, 2, 3]),
    )

    # Match the distance and validity rules in notebook 01.
    lat1, lon1, lat2, lon2 = [
        np.radians(features.pop(column))
        for column in ("Restaurant_latitude", "Restaurant_longitude",
                       "Delivery_location_latitude", "Delivery_location_longitude")
    ]
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    distance = 6371 * 2 * np.arcsin(np.sqrt(a))
    features["distance_km"] = distance.where(distance.between(0, 100))

    dates = pd.to_datetime(orders["Order_Date"], format="%d-%m-%Y", errors="coerce")
    features["day_of_week"] = dates.dt.day_of_week
    order_times = orders["Time_Orderd"].astype("string").str.strip()
    fractional_day = pd.to_numeric(order_times, errors="coerce")
    minutes = (fractional_day * 1440).round()
    fractional_hour = (minutes // 60).where(minutes.between(0, 1439))
    fractional_hour = fractional_hour.mask(fractional_day.eq(1).fillna(False), 0)
    clock_hour = pd.to_datetime(order_times, format="%H:%M", errors="coerce").dt.hour
    features["order_hour"] = fractional_hour.fillna(clock_hour).astype(float)

    encoder = bundle["encoder"]
    for column, known in zip(encoder.feature_names_in_, encoder.categories_):
        if column in CATEGORIES:
            values = orders[column].astype("string").str.strip()
            features[column] = values.where(values.isin(known)).to_numpy(dtype=object, na_value=np.nan)

    for imputer in bundle["imputers"].values():
        columns = list(imputer.feature_names_in_)
        features[columns] = imputer.transform(features[columns])

    hour = features["order_hour"]
    features["is_weekend"] = features["day_of_week"].isin([5, 6]).astype(int)
    features["time_of_day"] = np.select(
        [hour.between(6, 11), hour.between(12, 16), hour.between(17, 20)],
        ["Morning", "Afternoon", "Evening"],
        default="Night",
    )

    scaler = bundle["scaler"]
    numeric = list(scaler.feature_names_in_)
    categorical = list(encoder.feature_names_in_)
    scaled = pd.DataFrame(scaler.transform(features[numeric]), index=features.index, columns=numeric)
    encoded = pd.DataFrame(
        encoder.transform(features[categorical]),
        index=features.index,
        columns=encoder.get_feature_names_out(),
    )
    return pd.concat([scaled, encoded, features[["is_weekend"]]], axis=1).loc[:, bundle["feature_columns"]]


def predict_minutes(bundle, order):
    """Predict delivery minutes for one mapping of raw order fields."""
    features = preprocess_order_inputs(pd.DataFrame([order]), bundle)
    return float(bundle["model"].predict(features)[0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict Zomato delivery time from a JSON order.")
    parser.add_argument("order_file", type=Path, help="Path to a JSON object with raw order fields")
    args = parser.parse_args()
    order = json.loads(args.order_file.read_text(encoding="utf-8"))
    print(predict_minutes(load_regressor(), order))
