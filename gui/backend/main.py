from functools import lru_cache
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from part_a_numerical import predict_zomato

# 1. Project paths and saved models
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models" / "zomato"

KNN_PATH = MODEL_DIR / "knn_regressor.joblib"
LINEAR_PATH = MODEL_DIR / "linear_regression.joblib"

@lru_cache(maxsize=2)
def load_model(model_name: str):
    """Load and cache the requested model bundle."""

    paths = {
        "knn": KNN_PATH,
        "linear_regression": LINEAR_PATH,
    }

    if model_name not in paths:
        raise ValueError(f"Unsupported model: {model_name}")

    return predict_zomato.load_regressor(paths[model_name])

# 2. FastAPI application
app = FastAPI(
    title="Zomato Delivery Time Prediction API",
    description="Predict delivery time using KNN or Linear Regression.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 3. Request data models
class ZomatoOrder(BaseModel):
    Delivery_person_Age: int = Field(ge=18, le=45)
    Delivery_person_Ratings: float = Field(ge=1, le=5)
    Vehicle_condition: int = Field(ge=0, le=2)
    multiple_deliveries: int = Field(ge=0, le=3)

    Restaurant_latitude: float = Field(ge=6, le=38)
    Restaurant_longitude: float = Field(ge=68, le=98)
    Delivery_location_latitude: float = Field(ge=6, le=38)
    Delivery_location_longitude: float = Field(ge=68, le=98)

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

# 4. API endpoints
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
    # Load the selected model.
    try:
        bundle = load_model(request.model)

    except (OSError, EOFError, KeyError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail=f"Could not load the selected model: {error}",
        ) from error

    # Generate the prediction.
    try:
        order = request.order.model_dump()

        prediction = predict_zomato.predict_minutes(
            bundle,
            order,
        )

    except (ValueError, KeyError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    model_names = {
        "knn": "KNN Regressor",
        "linear_regression": "Linear Regression",
    }

    return {
        "model": model_names[request.model],
        "predicted_delivery_time": round(prediction, 2),
        "unit": "minutes",
    }
