import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from pydantic import AwareDatetime, BaseModel, Field, model_validator

from aquaops.features.build import build_features
from aquaops.models.predict import ModelArtifactError, Predictor

MODEL_PATH = Path(os.getenv("AQUAOPS_MODEL_PATH", "models/model.joblib"))

app = FastAPI(
    title="AquaOps Forecast API",
    description="Urban water-demand forecasting inference service.",
    version="0.1.0",
)


class MonthlyDemand(BaseModel):
    timestamp: AwareDatetime
    demand_liters: float = Field(gt=0)


class ForecastRequest(BaseModel):
    zone_id: str = Field(min_length=1)
    timestamp: AwareDatetime = Field(description="First day of the month to forecast, in UTC.")
    history: list[MonthlyDemand] = Field(
        min_length=12,
        description="Demand for earlier months. Send all available months, as in training.",
    )

    temperature_c: float = Field(ge=-50, le=70)
    temperature_max_c: float = Field(ge=-50, le=70)
    rainfall_mm: float = Field(ge=0)
    evapotranspiration_mm: float = Field(ge=0)
    sunshine_hours: float = Field(ge=0)
    wind_speed_max_kmh: float = Field(ge=0)
    cooling_degree_days: float = Field(ge=0)
    hot_days: int = Field(ge=0, le=31)
    dry_days: int = Field(ge=0, le=31)
    drought_d0_percent: float = Field(ge=0, le=100)
    drought_d1_percent: float = Field(ge=0, le=100)
    drought_d2_percent: float = Field(ge=0, le=100)
    drought_d3_percent: float = Field(ge=0, le=100)
    drought_d4_percent: float = Field(ge=0, le=100)
    drought_severity_index: float = Field(ge=0, le=500)

    @model_validator(mode="after")
    def history_precedes_forecast(self) -> "ForecastRequest":
        if any(row.timestamp >= self.timestamp for row in self.history):
            raise ValueError("History must be earlier than the forecast month.")
        return self

    def features(self) -> dict[str, Any]:
        rows = [{"zone_id": self.zone_id, **row.model_dump()} for row in self.history]
        rows.append(self.model_dump(exclude={"history"}))
        # Lags and windows must match configs/public.yaml, which trained the model.
        featured = build_features(
            pd.DataFrame(rows),
            lags=(1, 3, 6, 12),
            rolling_windows=(3, 6, 12),
            add_monthly_features=True,
        )
        return featured.iloc[-1].to_dict()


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
        predicted_demand = predictor.predict(request.features())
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
