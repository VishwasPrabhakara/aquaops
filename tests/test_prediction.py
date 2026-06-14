from pathlib import Path

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from aquaops.models.predict import ModelArtifactError, Predictor


def create_artifact(path: Path) -> None:
    features = pd.DataFrame(
        {
            "temperature_c": [20.0, 25.0, 30.0],
            "demand_lag_1": [1_000.0, 1_100.0, 1_200.0],
        }
    )
    target = [1_050.0, 1_150.0, 1_250.0]

    model = DummyRegressor(strategy="mean")
    model.fit(features, target)

    joblib.dump(
        {
            "model": model,
            "feature_columns": list(features.columns),
            "metrics": {"mae": 10.0},
            "cutoff": "2025-01-01T00:00:00+00:00",
        },
        path,
    )


def test_predictor_loads_artifact_and_predicts(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    create_artifact(model_path)

    predictor = Predictor(model_path)
    prediction = predictor.predict(
        {
            "temperature_c": 28.0,
            "demand_lag_1": 1_180.0,
        }
    )

    assert prediction == pytest.approx(1_150.0)
    assert predictor.metrics["mae"] == 10.0


def test_missing_model_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ModelArtifactError, match="not found"):
        Predictor(tmp_path / "missing.joblib")


def test_missing_prediction_feature_is_rejected(tmp_path: Path) -> None:
    model_path = tmp_path / "model.joblib"
    create_artifact(model_path)

    predictor = Predictor(model_path)

    with pytest.raises(ValueError, match="demand_lag_1"):
        predictor.predict({"temperature_c": 25.0})


def test_invalid_artifact_is_rejected(tmp_path: Path) -> None:
    model_path = tmp_path / "invalid.joblib"
    joblib.dump({"metrics": {}}, model_path)

    with pytest.raises(ModelArtifactError, match="required fields"):
        Predictor(model_path)
