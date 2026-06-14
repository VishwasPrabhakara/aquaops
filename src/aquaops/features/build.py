from collections.abc import Sequence

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = {
    "timestamp",
    "zone_id",
    "demand_liters",
    "temperature_c",
    "rainfall_mm",
}


def build_features(
    dataframe: pd.DataFrame,
    *,
    lags: Sequence[int] = (1, 24, 48, 168),
    rolling_windows: Sequence[int] = (24, 168),
    add_monthly_features: bool = False,
) -> pd.DataFrame:
    missing_columns = REQUIRED_COLUMNS.difference(dataframe.columns)

    if missing_columns:
        columns = ", ".join(sorted(missing_columns))
        raise ValueError(f"Missing feature columns: {columns}")

    if not lags or any(lag <= 0 for lag in lags):
        raise ValueError("Lags must contain positive integers.")

    if not rolling_windows or any(window <= 1 for window in rolling_windows):
        raise ValueError("Rolling windows must be greater than one.")

    featured = dataframe.copy()
    featured["timestamp"] = pd.to_datetime(
        featured["timestamp"],
        errors="raise",
        utc=True,
    )

    featured = featured.sort_values(
        ["zone_id", "timestamp"],
    ).reset_index(drop=True)

    duplicate_mask = featured.duplicated(
        subset=["zone_id", "timestamp"],
        keep=False,
    )
    if duplicate_mask.any():
        raise ValueError("Duplicate zone and timestamp combinations detected.")

    featured["hour"] = featured["timestamp"].dt.hour
    featured["day_of_week"] = featured["timestamp"].dt.dayofweek
    featured["month"] = featured["timestamp"].dt.month
    featured["is_weekend"] = (featured["day_of_week"] >= 5).astype("int8")

    if add_monthly_features:
        month_angle = 2.0 * np.pi * featured["month"] / 12.0
        featured["month_sin"] = np.sin(month_angle)
        featured["month_cos"] = np.cos(month_angle)

    grouped_target = featured.groupby(
        "zone_id",
        sort=False,
    )["demand_liters"]

    for lag in lags:
        featured[f"demand_lag_{lag}"] = grouped_target.shift(lag)

    # Shift before rolling so the current target never enters its own features.
    shifted_target = grouped_target.shift(1)
    shifted_groups = shifted_target.groupby(
        featured["zone_id"],
        sort=False,
    )

    if add_monthly_features:
        featured["demand_expanding_mean"] = shifted_groups.transform(
            lambda series: series.expanding(min_periods=12).mean()
        )

    for window in rolling_windows:
        featured[f"demand_rolling_mean_{window}"] = (
            shifted_groups.rolling(window=window, min_periods=window)
            .mean()
            .reset_index(level=0, drop=True)
        )

        featured[f"demand_rolling_std_{window}"] = (
            shifted_groups.rolling(window=window, min_periods=window)
            .std()
            .reset_index(level=0, drop=True)
        )

    if add_monthly_features and 1 in lags and 12 in lags:
        denominator = featured["demand_lag_12"].replace(0, np.nan)
        featured["demand_year_over_year_change"] = (
            featured["demand_lag_1"] - featured["demand_lag_12"]
        ) / denominator
        featured["demand_lag_1_to_mean"] = featured["demand_lag_1"] / featured[
            "demand_expanding_mean"
        ].replace(0, np.nan)

    generated_columns = [
        column
        for column in featured.columns
        if column.startswith("demand_lag_")
        or column.startswith("demand_rolling_")
        or column.startswith("demand_expanding_")
        or column.startswith("demand_year_")
    ]

    return featured.dropna(subset=generated_columns).reset_index(drop=True)


def select_stable_zones(
    dataframe: pd.DataFrame,
    *,
    minimum_months: int = 120,
    minimum_mean_demand_liters: float = 1_000_000.0,
    require_latest_month: bool = True,
) -> pd.DataFrame:
    if minimum_months <= 0:
        raise ValueError("Minimum months must be positive.")

    data = dataframe.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="raise", utc=True)
    data["demand_liters"] = pd.to_numeric(data["demand_liters"], errors="raise")

    zone_summary = data.groupby("zone_id").agg(
        observations=("timestamp", "size"),
        latest_timestamp=("timestamp", "max"),
        mean_demand_liters=("demand_liters", "mean"),
    )

    keep = (zone_summary["observations"] >= minimum_months) & (
        zone_summary["mean_demand_liters"] >= minimum_mean_demand_liters
    )

    if require_latest_month:
        keep &= zone_summary["latest_timestamp"] == data["timestamp"].max()

    stable_zones = zone_summary.index[keep]
    selected = data[data["zone_id"].isin(stable_zones) & (data["demand_liters"] > 0)].copy()

    if selected.empty:
        raise ValueError("Stable-zone filtering removed every row.")

    return selected.sort_values(["zone_id", "timestamp"]).reset_index(drop=True)
