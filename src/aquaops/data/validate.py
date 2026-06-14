from dataclasses import dataclass

import pandas as pd


class DataValidationError(ValueError):
    """Raised when input data violates the expected contract."""


@dataclass(frozen=True)
class ValidationReport:
    row_count: int
    missing_target_fraction: float
    duplicate_fraction: float
    zones: int


REQUIRED_COLUMNS = {
    "timestamp",
    "zone_id",
    "demand_liters",
}


def validate_dataframe(
    dataframe: pd.DataFrame,
    *,
    minimum_rows: int = 1_000,
    maximum_missing_target_fraction: float = 0.0,
    maximum_duplicate_fraction: float = 0.0,
) -> ValidationReport:
    missing_columns = REQUIRED_COLUMNS.difference(dataframe.columns)

    if missing_columns:
        columns = ", ".join(sorted(missing_columns))
        raise DataValidationError(f"Missing required columns: {columns}")

    if len(dataframe) < minimum_rows:
        raise DataValidationError(
            f"Expected at least {minimum_rows} rows; received {len(dataframe)}."
        )

    parsed_timestamps = pd.to_datetime(dataframe["timestamp"], errors="coerce", utc=True)

    if parsed_timestamps.isna().any():
        raise DataValidationError("Timestamp column contains invalid values.")

    demand = pd.to_numeric(dataframe["demand_liters"], errors="coerce")
    missing_target_fraction = float(demand.isna().mean())

    if missing_target_fraction > maximum_missing_target_fraction:
        raise DataValidationError(
            "Missing target fraction "
            f"{missing_target_fraction:.4f} exceeds "
            f"{maximum_missing_target_fraction:.4f}."
        )

    if (demand.dropna() < 0).any():
        raise DataValidationError("Demand values cannot be negative.")

    if dataframe["zone_id"].isna().any():
        raise DataValidationError("Zone identifiers cannot be missing.")

    duplicate_fraction = float(dataframe.duplicated(subset=["timestamp", "zone_id"]).mean())

    if duplicate_fraction > maximum_duplicate_fraction:
        raise DataValidationError(
            f"Duplicate fraction {duplicate_fraction:.4f} exceeds {maximum_duplicate_fraction:.4f}."
        )

    return ValidationReport(
        row_count=len(dataframe),
        missing_target_fraction=missing_target_fraction,
        duplicate_fraction=duplicate_fraction,
        zones=int(dataframe["zone_id"].nunique()),
    )
