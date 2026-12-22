from typing import Any

import pytest
from fastapi.testclient import TestClient

from aquaops.api import main


class FakePredictor:
    feature_columns = ["zone_id", "temperature_c"]
    metrics = {"mae": 42.0, "rmse": 55.0, "smape": 2.5}
    cutoff = "2025-06-01T00:00:00+00:00"

    def predict(self, features: dict[str, Any]) -> float:
        assert features["zone_id"] == "zone-01"
        return 2_450.75


def valid_request() -> dict[str, Any]:
    return {
        "zone_id": "zone-01",
        "timestamp": "2025-01-01T00:00:00Z",
        "history": [
            {"timestamp": f"2024-{month:02d}-01T00:00:00Z", "demand_liters": 1000.0 * month}
            for month in range(1, 13)
        ],
        "temperature_c": 28.0,
        "temperature_max_c": 34.0,
        "rainfall_mm": 0.0,
        "evapotranspiration_mm": 120.0,
        "sunshine_hours": 250.0,
        "wind_speed_max_kmh": 20.0,
        "cooling_degree_days": 100.0,
        "hot_days": 3,
        "dry_days": 25,
        "drought_d0_percent": 0.0,
        "drought_d1_percent": 0.0,
        "drought_d2_percent": 0.0,
        "drought_d3_percent": 0.0,
        "drought_d4_percent": 0.0,
        "drought_severity_index": 0.0,
    }


def test_health_endpoint() -> None:
    client = TestClient(main.app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_model_metadata(monkeypatch: Any) -> None:
    monkeypatch.setattr(main, "get_predictor", lambda: FakePredictor())
    client = TestClient(main.app)

    response = client.get("/model")

    assert response.status_code == 200
    assert response.json()["feature_count"] == 2
    assert response.json()["metrics"]["smape"] == 2.5


def test_prediction_endpoint(monkeypatch: Any) -> None:
    monkeypatch.setattr(main, "get_predictor", lambda: FakePredictor())
    client = TestClient(main.app)

    response = client.post("/predict", json=valid_request())

    assert response.status_code == 200
    assert response.json() == {
        "predicted_demand_liters": 2450.75,
        "model_cutoff": "2025-06-01T00:00:00+00:00",
    }


def test_request_builds_monthly_features() -> None:
    features = main.ForecastRequest(**valid_request()).features()

    assert features["month"] == 1
    assert features["demand_lag_1"] == 12_000
    assert features["demand_lag_12"] == 1_000
    assert features["demand_rolling_mean_3"] == 11_000


@pytest.mark.parametrize(
    "change",
    [
        lambda request: request.update(hot_days=40),
        lambda request: request["history"].pop(),
        lambda request: request["history"][0].update(demand_liters=-100),
        lambda request: request["history"][0].update(timestamp="2025-02-01T00:00:00Z"),
        lambda request: request["history"][0].update(timestamp="2024-02-01T00:00:00Z"),
    ],
    ids=["hot-days", "short-history", "negative-demand", "future-history", "duplicate-month"],
)
def test_prediction_rejects_invalid_request(monkeypatch: Any, change: Any) -> None:
    monkeypatch.setattr(main, "get_predictor", lambda: FakePredictor())
    request = valid_request()
    change(request)

    response = TestClient(main.app).post("/predict", json=request)

    assert response.status_code == 422
