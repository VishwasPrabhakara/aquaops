from pathlib import Path

import joblib
import pandas as pd
import pytest

from aquaops.data.ingest import generate_demo_data
from aquaops.features.build import build_features
from aquaops.models.train import (
    EXCLUDED_COLUMNS,
    build_model,
    rolling_origin_backtest,
    save_model,
    temporal_split,
    train_model,
)


def featured_data() -> pd.DataFrame:
    raw = generate_demo_data(days=45, zones=2)
    return build_features(
        raw,
        lags=(1, 24),
        rolling_windows=(24,),
    )


def test_temporal_split_does_not_overlap() -> None:
    dataframe = featured_data()

    train, validation, cutoff = temporal_split(
        dataframe,
        validation_hours=72,
    )

    assert train["timestamp"].max() <= cutoff
    assert validation["timestamp"].min() > cutoff
    assert train["timestamp"].max() < validation["timestamp"].min()


def test_training_returns_metrics() -> None:
    result = train_model(
        featured_data(),
        validation_hours=72,
    )

    assert result.train_rows > 0
    assert result.validation_rows > 0
    assert set(result.metrics) == {"mae", "rmse", "smape", "wape"}
    assert result.metrics["mae"] >= 0
    assert result.metrics["rmse"] >= 0
    assert result.metrics["smape"] >= 0


def test_model_artifact_can_be_saved(tmp_path: Path) -> None:
    dataframe = featured_data()
    result = train_model(dataframe, validation_hours=72)

    feature_columns = [column for column in dataframe.columns if column not in EXCLUDED_COLUMNS]

    output_path = tmp_path / "model.joblib"
    save_model(result, feature_columns, output_path)

    artifact = joblib.load(output_path)

    assert output_path.exists()
    assert artifact["feature_columns"] == feature_columns
    assert set(artifact["metrics"]) == {"mae", "rmse", "smape", "wape"}


def test_rolling_origin_backtest_reports_baselines() -> None:
    dataframe = featured_data()

    result = rolling_origin_backtest(
        dataframe,
        horizon_periods=24,
        windows=2,
        minimum_train_periods=100,
    )

    assert result.fold_metrics is not None
    assert len(result.fold_metrics) == 2
    assert result.baseline_metrics is not None
    assert "lag_1" in result.baseline_metrics
    assert result.windows_won is not None


def test_extra_trees_model_is_supported() -> None:
    dataframe = featured_data()
    feature_columns = [column for column in dataframe.columns if column not in EXCLUDED_COLUMNS]

    model = build_model(
        feature_columns,
        model_name="extra_trees",
        model_parameters={"n_estimators": 10},
    )
    model.fit(dataframe[feature_columns], dataframe["demand_liters"])

    assert len(model.predict(dataframe[feature_columns].head(2))) == 2


def test_unsupported_model_is_rejected() -> None:
    with pytest.raises(ValueError, match="Unsupported model"):
        build_model(["zone_id", "temperature_c"], model_name="neural_magic")


@pytest.mark.parametrize("validation_hours", [0, -1, 100_000])
def test_invalid_temporal_split_is_rejected(
    validation_hours: int,
) -> None:
    with pytest.raises(ValueError):
        temporal_split(
            featured_data(),
            validation_hours=validation_hours,
        )
