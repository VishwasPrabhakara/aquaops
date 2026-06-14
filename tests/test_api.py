from typing import Any

from fastapi.testclient import TestClient

from aquaops.api import main


class FakePredictor:
    feature_columns = ["zone_id", "temperature_c"]
    metrics = {"mae": 42.0, "rmse": 55.0, "smape": 2.5}
    cutoff = "2025-06-01T00:00:00+00:00"

    def predict(self, features: dict[str, Any]) -> float:
        assert features["zone_id"] == "zone-01"
        return 2_450.75


def valid_request() -> dict[str, object]:
    return {
        "zone_id": "zone-01",
        "temperature_c": 28.0,
        "rainfall_mm": 0.0,
        "hour": 9,
        "day_of_week": 1,
        "month": 6,
        "is_weekend": 0,
        "demand_lag_1": 2400.0,
        "demand_lag_24": 2350.0,
        "demand_lag_48": 2300.0,
        "demand_lag_168": 2250.0,
        "demand_rolling_mean_24": 2325.0,
        "demand_rolling_std_24": 150.0,
        "demand_rolling_mean_168": 2280.0,
        "demand_rolling_std_168": 175.0,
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


def test_prediction_rejects_invalid_hour(monkeypatch: Any) -> None:
    monkeypatch.setattr(main, "get_predictor", lambda: FakePredictor())
    request = valid_request()
    request["hour"] = 25

    response = TestClient(main.app).post("/predict", json=request)

    assert response.status_code == 422


def test_prediction_rejects_negative_demand(monkeypatch: Any) -> None:
    monkeypatch.setattr(main, "get_predictor", lambda: FakePredictor())
    request = valid_request()
    request["demand_lag_1"] = -100

    response = TestClient(main.app).post("/predict", json=request)

    assert response.status_code == 422
