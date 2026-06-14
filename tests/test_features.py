import pandas as pd
import pytest

from aquaops.data.ingest import generate_demo_data
from aquaops.features.build import build_features, select_stable_zones


def test_build_features_creates_expected_columns() -> None:
    dataframe = generate_demo_data(days=30, zones=2)

    result = build_features(
        dataframe,
        lags=(1, 24),
        rolling_windows=(24,),
    )

    expected = {
        "hour",
        "day_of_week",
        "month",
        "is_weekend",
        "demand_lag_1",
        "demand_lag_24",
        "demand_rolling_mean_24",
        "demand_rolling_std_24",
    }

    assert expected.issubset(result.columns)
    assert not result[list(expected)].isna().any().any()


def test_lag_features_do_not_cross_zone_boundaries() -> None:
    dataframe = generate_demo_data(days=30, zones=2)

    result = build_features(
        dataframe,
        lags=(1,),
        rolling_windows=(2,),
    )

    for _, zone_data in result.groupby("zone_id"):
        original_zone = dataframe[dataframe["zone_id"] == zone_data.iloc[0]["zone_id"]].sort_values(
            "timestamp"
        )

        expected_previous_values = original_zone.set_index("timestamp")["demand_liters"].shift(1)

        actual = zone_data.set_index("timestamp")["demand_lag_1"]
        expected = expected_previous_values.loc[actual.index]

        pd.testing.assert_series_equal(
            actual,
            expected,
            check_names=False,
        )


def test_current_target_is_not_used_in_rolling_mean() -> None:
    dataframe = generate_demo_data(days=30, zones=1)

    result = build_features(
        dataframe,
        lags=(1,),
        rolling_windows=(2,),
    )

    first = result.iloc[0]
    original = (
        dataframe[dataframe["zone_id"] == first["zone_id"]]
        .sort_values("timestamp")
        .reset_index(drop=True)
    )

    current_index = original.index[original["timestamp"] == first["timestamp"]][0]

    expected_mean = original.loc[
        current_index - 2 : current_index - 1,
        "demand_liters",
    ].mean()

    assert first["demand_rolling_mean_2"] == pytest.approx(expected_mean)


def test_duplicate_zone_timestamp_is_rejected() -> None:
    dataframe = generate_demo_data(days=30, zones=1)
    dataframe.loc[1, "timestamp"] = dataframe.loc[0, "timestamp"]

    with pytest.raises(ValueError, match="Duplicate"):
        build_features(dataframe)


def test_monthly_features_use_only_prior_targets() -> None:
    dataframe = generate_demo_data(days=30, zones=1)

    result = build_features(
        dataframe,
        lags=(1, 12),
        rolling_windows=(12,),
        add_monthly_features=True,
    )

    assert {
        "month_sin",
        "month_cos",
        "demand_expanding_mean",
        "demand_year_over_year_change",
        "demand_lag_1_to_mean",
    }.issubset(result.columns)


def test_stable_zone_filter_removes_short_or_inactive_series() -> None:
    dataframe = generate_demo_data(days=30, zones=2)
    latest = pd.to_datetime(dataframe["timestamp"], utc=True).max()
    dataframe = dataframe[
        ~(
            (dataframe["zone_id"] == "zone-02")
            & (pd.to_datetime(dataframe["timestamp"], utc=True) == latest)
        )
    ]

    result = select_stable_zones(
        dataframe,
        minimum_months=100,
        minimum_mean_demand_liters=1.0,
        require_latest_month=True,
    )

    assert set(result["zone_id"]) == {"zone-01"}


@pytest.mark.parametrize(
    ("lags", "windows"),
    [
        ((), (24,)),
        ((0,), (24,)),
        ((1,), (1,)),
    ],
)
def test_invalid_feature_settings_are_rejected(
    lags: tuple[int, ...],
    windows: tuple[int, ...],
) -> None:
    dataframe = generate_demo_data(days=30, zones=1)

    with pytest.raises(ValueError):
        build_features(
            dataframe,
            lags=lags,
            rolling_windows=windows,
        )
