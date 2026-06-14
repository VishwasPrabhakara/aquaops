import pytest

from aquaops.evaluation.metrics import (
    mean_absolute_error,
    regression_metrics,
    root_mean_squared_error,
    symmetric_mean_absolute_percentage_error,
    weighted_absolute_percentage_error,
)


def test_mean_absolute_error() -> None:
    result = mean_absolute_error([10, 20, 30], [12, 18, 33])

    assert result == pytest.approx(7 / 3)


def test_root_mean_squared_error() -> None:
    result = root_mean_squared_error([10, 20, 30], [12, 18, 33])

    assert result == pytest.approx((17 / 3) ** 0.5)


def test_smape_handles_zero_values() -> None:
    result = symmetric_mean_absolute_percentage_error(
        [0, 100],
        [0, 110],
    )

    assert result == pytest.approx(100 / 21)


def test_regression_metrics_returns_expected_keys() -> None:
    result = regression_metrics([10, 20], [12, 18])

    assert set(result) == {"mae", "rmse", "smape", "wape"}


def test_weighted_absolute_percentage_error() -> None:
    result = weighted_absolute_percentage_error([100, 300], [90, 330])

    assert result == pytest.approx(10.0)


@pytest.mark.parametrize(
    ("actual", "predicted", "message"),
    [
        ([], [], "empty"),
        ([1, 2], [1], "equal lengths"),
        ([1, float("nan")], [1, 2], "finite"),
    ],
)
def test_invalid_metric_inputs_are_rejected(
    actual: list[float],
    predicted: list[float],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        mean_absolute_error(actual, predicted)
