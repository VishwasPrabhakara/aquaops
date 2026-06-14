import pandas as pd
import pytest

from aquaops.data.validate import (
    DataValidationError,
    validate_dataframe,
)


def valid_dataframe(rows: int = 1_000) -> pd.DataFrame:
    timestamps = pd.date_range(
        "2025-01-01",
        periods=rows,
        freq="h",
        tz="UTC",
    )

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "zone_id": ["zone-a"] * rows,
            "demand_liters": [1_000.0] * rows,
        }
    )


def test_valid_dataframe_returns_report() -> None:
    report = validate_dataframe(valid_dataframe())

    assert report.row_count == 1_000
    assert report.zones == 1
    assert report.missing_target_fraction == 0.0
    assert report.duplicate_fraction == 0.0


def test_missing_required_column_is_rejected() -> None:
    dataframe = valid_dataframe().drop(columns=["zone_id"])

    with pytest.raises(DataValidationError, match="zone_id"):
        validate_dataframe(dataframe)


def test_negative_demand_is_rejected() -> None:
    dataframe = valid_dataframe()
    dataframe.loc[0, "demand_liters"] = -1

    with pytest.raises(DataValidationError, match="negative"):
        validate_dataframe(dataframe)


def test_duplicate_zone_timestamp_is_rejected() -> None:
    dataframe = valid_dataframe()
    dataframe.loc[1, "timestamp"] = dataframe.loc[0, "timestamp"]

    with pytest.raises(DataValidationError, match="Duplicate"):
        validate_dataframe(dataframe)


def test_invalid_timestamp_is_rejected() -> None:
    dataframe = valid_dataframe()
    dataframe.loc[0, "timestamp"] = "invalid"

    with pytest.raises(DataValidationError, match="Timestamp"):
        validate_dataframe(dataframe)
