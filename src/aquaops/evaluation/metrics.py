from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray


def _as_arrays(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    actual_array = np.asarray(list(actual), dtype=np.float64)
    predicted_array = np.asarray(list(predicted), dtype=np.float64)

    if actual_array.ndim != 1 or predicted_array.ndim != 1:
        raise ValueError("Metric inputs must be one-dimensional.")

    if actual_array.size == 0:
        raise ValueError("Metric inputs cannot be empty.")

    if actual_array.shape != predicted_array.shape:
        raise ValueError("Actual and predicted values must have equal lengths.")

    if not np.isfinite(actual_array).all() or not np.isfinite(predicted_array).all():
        raise ValueError("Metric inputs must contain only finite values.")

    return actual_array, predicted_array


def mean_absolute_error(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> float:
    actual_array, predicted_array = _as_arrays(actual, predicted)
    return float(np.mean(np.abs(actual_array - predicted_array)))


def root_mean_squared_error(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> float:
    actual_array, predicted_array = _as_arrays(actual, predicted)
    squared_error = np.square(actual_array - predicted_array)
    return float(np.sqrt(np.mean(squared_error)))


def symmetric_mean_absolute_percentage_error(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> float:
    actual_array, predicted_array = _as_arrays(actual, predicted)

    denominator = np.abs(actual_array) + np.abs(predicted_array)
    numerator = 2.0 * np.abs(predicted_array - actual_array)

    percentage_error = np.divide(
        numerator,
        denominator,
        out=np.zeros_like(numerator),
        where=denominator != 0,
    )

    return float(np.mean(percentage_error) * 100.0)


def weighted_absolute_percentage_error(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> float:
    actual_array, predicted_array = _as_arrays(actual, predicted)
    denominator = np.abs(actual_array).sum()

    if denominator == 0:
        return 0.0

    return float(np.abs(actual_array - predicted_array).sum() / denominator * 100.0)


def regression_metrics(
    actual: Iterable[float],
    predicted: Iterable[float],
) -> dict[str, float]:
    actual_array, predicted_array = _as_arrays(actual, predicted)

    return {
        "mae": mean_absolute_error(actual_array, predicted_array),
        "rmse": root_mean_squared_error(actual_array, predicted_array),
        "smape": symmetric_mean_absolute_percentage_error(
            actual_array,
            predicted_array,
        ),
        "wape": weighted_absolute_percentage_error(
            actual_array,
            predicted_array,
        ),
    }
