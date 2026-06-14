import numpy as np
import pandas as pd
import pytest

from aquaops.monitoring.drift import (
    calculate_drift,
    population_stability_index,
)


def test_identical_distributions_have_no_drift() -> None:
    values = pd.Series(np.arange(100, dtype=float))

    assert population_stability_index(values, values) == pytest.approx(0.0)


def test_shifted_distribution_detects_drift() -> None:
    reference = pd.DataFrame({"temperature_c": np.arange(100)})
    current = pd.DataFrame({"temperature_c": np.arange(100) + 500})

    report = calculate_drift(
        reference,
        current,
        ["temperature_c"],
        threshold=0.2,
    )

    assert report["drift_detected"] is True
    assert report["features"]["temperature_c"]["drift_detected"] is True


def test_constant_distribution_is_supported() -> None:
    values = pd.Series([10.0] * 100)

    assert population_stability_index(values, values) == 0.0


def test_missing_column_is_rejected() -> None:
    dataframe = pd.DataFrame({"demand_liters": [100.0, 200.0]})

    with pytest.raises(ValueError, match="temperature_c"):
        calculate_drift(
            dataframe,
            dataframe,
            ["temperature_c"],
        )
