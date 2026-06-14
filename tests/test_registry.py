import json
from pathlib import Path

import pytest

from aquaops.models.registry import (
    load_champion_metrics,
    promote_candidate,
    should_promote,
)


def test_first_qualified_model_is_promoted() -> None:
    assert should_promote(
        {"smape": 10.0},
        None,
        maximum_value=25.0,
    )


def test_better_candidate_is_promoted() -> None:
    assert should_promote(
        {"smape": 8.0},
        {"smape": 10.0},
    )


def test_worse_candidate_is_rejected() -> None:
    assert not should_promote(
        {"smape": 12.0},
        {"smape": 10.0},
    )


def test_quality_gate_rejects_candidate() -> None:
    assert not should_promote(
        {"smape": 30.0},
        None,
        maximum_value=25.0,
    )


def test_baseline_gate_rejects_candidate_without_enough_improvement() -> None:
    assert not should_promote(
        {"smape": 10.0},
        None,
        baseline_metrics={"smape": 10.1},
        minimum_baseline_improvement=0.25,
    )


def test_window_gate_rejects_inconsistent_candidate() -> None:
    assert not should_promote(
        {"smape": 10.0},
        None,
        windows_won=2,
        minimum_windows_won=3,
    )


def test_promotion_copies_model_and_metadata(tmp_path: Path) -> None:
    candidate = tmp_path / "candidate.joblib"
    champion = tmp_path / "production" / "model.joblib"
    metadata = tmp_path / "production" / "metadata.json"

    candidate.write_bytes(b"model-data")

    promote_candidate(
        candidate,
        champion,
        metadata,
        {"mae": 20.0, "smape": 5.0},
    )

    assert champion.read_bytes() == b"model-data"
    assert json.loads(metadata.read_text())["metrics"]["smape"] == 5.0


def test_champion_metrics_can_be_loaded(tmp_path: Path) -> None:
    metadata = tmp_path / "metadata.json"
    metadata.write_text(
        json.dumps({"metrics": {"smape": 4.5}}),
        encoding="utf-8",
    )

    assert load_champion_metrics(metadata) == {"smape": 4.5}


def test_missing_metric_is_rejected() -> None:
    with pytest.raises(ValueError, match="smape"):
        should_promote({"mae": 10.0}, None)
