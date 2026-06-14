import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from aquaops.data.ingest import generate_demo_data
from aquaops.pipelines import retraining
from aquaops.pipelines.retraining import run_retraining, select_monitoring_windows


def test_monitoring_windows_are_chronological() -> None:
    dataframe = generate_demo_data(days=45, zones=2)

    reference, current = select_monitoring_windows(
        dataframe,
        reference_days=30,
        current_days=7,
    )

    reference_time = pd.to_datetime(reference["timestamp"], utc=True)
    current_time = pd.to_datetime(current["timestamp"], utc=True)

    assert reference_time.max() < current_time.min()
    assert not reference.empty
    assert not current.empty


@pytest.mark.parametrize(
    ("reference_days", "current_days"),
    [(0, 7), (30, 0), (-1, 7)],
)
def test_invalid_monitoring_windows_are_rejected(
    reference_days: int,
    current_days: int,
) -> None:
    with pytest.raises(ValueError, match="positive"):
        select_monitoring_windows(
            generate_demo_data(days=45, zones=1),
            reference_days=reference_days,
            current_days=current_days,
        )


def test_insufficient_history_is_rejected() -> None:
    with pytest.raises(
        ValueError,
        match="Insufficient history",
    ):
        select_monitoring_windows(
            generate_demo_data(days=30, zones=1),
            reference_days=30,
            current_days=7,
        )


def test_empty_monitoring_data_is_rejected() -> None:
    with pytest.raises(ValueError, match="cannot be empty"):
        select_monitoring_windows(
            pd.DataFrame(),
            reference_days=30,
            current_days=7,
        )


def test_missing_timestamp_is_rejected() -> None:
    with pytest.raises(ValueError, match="timestamp column"):
        select_monitoring_windows(
            pd.DataFrame({"demand_liters": [100.0]}),
            reference_days=30,
            current_days=7,
        )


def test_invalid_timestamp_is_rejected() -> None:
    dataframe = generate_demo_data(days=45, zones=1)
    dataframe["timestamp"] = dataframe["timestamp"].astype("object")
    dataframe.loc[0, "timestamp"] = "invalid"

    with pytest.raises(ValueError, match="invalid timestamps"):
        select_monitoring_windows(
            dataframe,
            reference_days=30,
            current_days=7,
        )


def test_retraining_skips_training_without_drift(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    data_path = tmp_path / "water_demand.csv"
    generate_demo_data(days=45, zones=1).to_csv(data_path, index=False)

    config = {
        "data": {"raw_path": str(data_path)},
        "monitoring": {
            "reference_window_days": 30,
            "current_window_days": 7,
            "drift_threshold": 0.2,
        },
    }
    monkeypatch.setattr(retraining, "load_config", lambda _: config)
    monkeypatch.setattr(
        retraining,
        "calculate_drift",
        lambda *args, **kwargs: {
            "drift_detected": False,
            "features": {},
            "threshold": 0.2,
        },
    )
    monkeypatch.chdir(tmp_path)

    result = run_retraining(Path("config.yaml"))

    assert result == {
        "drift_detected": False,
        "retraining_triggered": False,
        "metrics": None,
    }
    assert (
        json.loads((tmp_path / "reports" / "retraining_decision.json").read_text(encoding="utf-8"))
        == result
    )


def test_force_retraining_runs_training(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    data_path = tmp_path / "water_demand.csv"
    generate_demo_data(days=45, zones=1).to_csv(data_path, index=False)

    config = {
        "data": {"raw_path": str(data_path)},
        "monitoring": {
            "reference_window_days": 30,
            "current_window_days": 7,
            "drift_threshold": 0.2,
        },
    }
    expected_metrics = {"mae": 10.0, "rmse": 12.0, "smape": 3.0}

    monkeypatch.setattr(retraining, "load_config", lambda _: config)
    monkeypatch.setattr(
        retraining,
        "calculate_drift",
        lambda *args, **kwargs: {
            "drift_detected": False,
            "features": {},
            "threshold": 0.2,
        },
    )
    monkeypatch.setattr(
        retraining,
        "run_training",
        lambda _: expected_metrics,
    )
    monkeypatch.chdir(tmp_path)

    result = run_retraining(Path("config.yaml"), force=True)

    assert result["retraining_triggered"] is True
    assert result["metrics"] == expected_metrics
