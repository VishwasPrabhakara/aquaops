from pathlib import Path

import pandas as pd
import pytest

from aquaops.data.ingest import generate_demo_data, save_dataset
from aquaops.data.validate import validate_dataframe


def test_demo_data_is_reproducible() -> None:
    first = generate_demo_data(days=30, zones=2, seed=42)
    second = generate_demo_data(days=30, zones=2, seed=42)

    pd.testing.assert_frame_equal(first, second)


def test_demo_data_has_expected_shape() -> None:
    dataframe = generate_demo_data(days=30, zones=3)

    assert len(dataframe) == 30 * 24 * 3
    assert dataframe["zone_id"].nunique() == 3
    assert (dataframe["demand_liters"] >= 0).all()


def test_demo_data_passes_validation() -> None:
    dataframe = generate_demo_data(days=30, zones=2)

    report = validate_dataframe(dataframe, minimum_rows=1_000)

    assert report.zones == 2


def test_dataset_can_be_saved(tmp_path: Path) -> None:
    output_path = tmp_path / "water_demand.csv"
    dataframe = generate_demo_data(days=30, zones=1)

    save_dataset(dataframe, output_path)

    assert output_path.exists()
    assert len(pd.read_csv(output_path)) == len(dataframe)


@pytest.mark.parametrize(
    ("days", "zones"),
    [(29, 1), (30, 0)],
)
def test_invalid_generation_settings_are_rejected(
    days: int,
    zones: int,
) -> None:
    with pytest.raises(ValueError):
        generate_demo_data(days=days, zones=zones)
