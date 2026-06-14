import os
from functools import lru_cache
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from aquaops.models.predict import ModelArtifactError, Predictor

MODEL_PATH = Path(os.getenv("AQUAOPS_MODEL_PATH", "models/model.joblib"))

app = FastAPI(
    title="AquaOps Forecast API",
    description="Urban water-demand forecasting inference service.",
    version="0.1.0",
)


class ForecastRequest(BaseModel):
    zone_id: str = Field(min_length=1)
    temperature_c: float = Field(ge=-50, le=70)
    rainfall_mm: float = Field(ge=0)

    hour: int = Field(ge=0, le=23)
    day_of_week: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    is_weekend: int = Field(ge=0, le=1)

    demand_lag_1: float = Field(ge=0)
    demand_lag_24: float = Field(ge=0)
    demand_lag_48: float = Field(ge=0)
    demand_lag_168: float = Field(ge=0)

    demand_rolling_mean_24: float = Field(ge=0)
    demand_rolling_std_24: float = Field(ge=0)
    demand_rolling_mean_168: float = Field(ge=0)
    demand_rolling_std_168: float = Field(ge=0)


class ForecastResponse(BaseModel):
    predicted_demand_liters: float
    model_cutoff: str | None


@lru_cache
def get_predictor() -> Predictor:
    return Predictor(MODEL_PATH)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/model")
def model_metadata() -> dict[str, object]:
    try:
        predictor = get_predictor()
    except ModelArtifactError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "feature_count": len(predictor.feature_columns),
        "metrics": predictor.metrics,
        "training_cutoff": predictor.cutoff,
    }


@app.post("/predict", response_model=ForecastResponse)
def predict(request: ForecastRequest) -> ForecastResponse:
    try:
        predictor = get_predictor()
        predicted_demand = predictor.predict(request.model_dump())
    except ModelArtifactError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    return ForecastResponse(
        predicted_demand_liters=round(predicted_demand, 2),
        model_cutoff=predictor.cutoff,
    )


def run() -> None:
    uvicorn.run(
        "aquaops.api.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
    )


if __name__ == "__main__":
    run()
