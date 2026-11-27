
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from part_a_numerical import predict_zomato


# --------------------------------------------------
# 1. Project paths and saved models
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "zomato"

KNN_PATH = MODEL_DIR / "knn_regressor.joblib"
LINEAR_PATH = MODEL_DIR / "linear_regression.joblib"


# Load each complete model bundle once.
knn_bundle = predict_zomato.load_regressor(KNN_PATH)
linear_bundle = predict_zomato.load_regressor(LINEAR_PATH)


# --------------------------------------------------
# 2. FastAPI application
# --------------------------------------------------

app = FastAPI(
    title="Zomato Delivery Time Prediction API",
    description="Predict delivery time using KNN or Linear Regression.",
    version="1.0.0",
)


# Allow the React development server to communicate
# with this backend.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------
# 3. Request data models
# --------------------------------------------------

class ZomatoOrder(BaseModel):
    Delivery_person_Age: int
    Delivery_person_Ratings: float
    Vehicle_condition: int
    multiple_deliveries: int

    Restaurant_latitude: float
    Restaurant_longitude: float
    Delivery_location_latitude: float
    Delivery_location_longitude: float

    Order_Date: str
    Time_Orderd: str

    Weather_conditions: str
    Road_traffic_density: str
    Type_of_order: str
    Type_of_vehicle: str
    Festival: str
    City: str


class PredictionRequest(BaseModel):
    model: Literal["knn", "linear_regression"]
    order: ZomatoOrder


# --------------------------------------------------
# 4. API endpoints
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Zomato Delivery Prediction API is running"
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "models": ["knn", "linear_regression"],
    }


@app.post("/api/predict")
def predict_delivery(request: PredictionRequest):
    try:
        order = request.order.model_dump()

        if request.model == "knn":
            bundle = knn_bundle
            model_name = "KNN Regressor"
        else:
            bundle = linear_bundle
            model_name = "Linear Regression"

        prediction = predict_zomato.predict_minutes(
            bundle,
            order,
        )

        return {
            "model": model_name,
            "predicted_delivery_time": round(prediction, 2),
            "unit": "minutes",
        }

    except (ValueError, KeyError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error
