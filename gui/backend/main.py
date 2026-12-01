"""Serve the saved Zomato regressor through a local prediction API."""

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from part_a_numerical import predict_zomato

app = FastAPI(title="Zomato delivery time API")


class ZomatoOrder(BaseModel):
    Delivery_person_Age: int = Field(ge=18, le=45)
    Delivery_person_Ratings: float = Field(ge=1, le=5)
    Vehicle_condition: int = Field(ge=0, le=3)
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
    order: ZomatoOrder


@lru_cache(maxsize=1)
def load_model():
    return predict_zomato.load_regressor()


@app.post("/api/predict")
def predict_delivery(request: PredictionRequest):
    try:
        bundle = load_model()
    except (OSError, KeyError, ValueError) as error:
        raise HTTPException(
            status_code=503,
            detail="Generate the current Zomato model using the Part A README.",
        ) from error

    try:
        prediction = predict_zomato.predict_minutes(bundle, request.order.model_dump())
    except (ValueError, KeyError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    return {
        "model": "KNN Regressor",
        "predicted_delivery_time": round(prediction, 2),
        "unit": "minutes",
    }
