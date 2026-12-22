from typing import Any

import httpx
import pandas as pd
import pytest

from aquaops.data.public import (
    PublicDataError,
    align_census_to_monthly_data,
    build_public_dataset,
    download_annual_census,
    download_austin_consumption,
    download_monthly_drought,
    download_monthly_weather,
    drop_partial_months,
    normalize_austin_consumption,
)


def austin_source_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Year": [2024, 2024, 2024],
            "Month": [1, 1, 2],
            "Zip Code": ["78701", "78701", "78702"],
            "Customer Class": ["Single Family", "Multi Family", "Single Family"],
            "Total Gallons": ["1,000", "500", "2,000"],
        }
    )


def test_austin_records_are_aggregated_by_month_and_zip() -> None:
    result = normalize_austin_consumption(austin_source_data())

    assert len(result) == 2
    january = result[
        (result["timestamp"] == pd.Timestamp("2024-01-01", tz="UTC"))
        & (result["zone_id"] == "78701")
    ].iloc[0]
    assert january["demand_liters"] == pytest.approx(1_500 * 3.785411784)


def test_live_austin_schema_is_supported() -> None:
    source = pd.DataFrame(
        {
            "year_month": ["201201", "201201", "201202"],
            "postal_code": ["78613", "78613", "78617"],
            "customer_class": [
                "Irrigation - Multi-Family",
                "Multi-Family",
                "Residential",
            ],
            "total_gallons": ["11000.000000", "23000.000000", "19856100.000000"],
        }
    )

    result = normalize_austin_consumption(source)

    assert len(result) == 2
    assert result.iloc[0]["timestamp"] == pd.Timestamp("2012-01-01", tz="UTC")
    assert result.iloc[0]["zone_id"] == "78613"
    assert result.iloc[0]["demand_liters"] == pytest.approx(34_000 * 3.785411784)


def test_partly_published_months_are_dropped() -> None:
    months = pd.date_range("2023-01-01", periods=24, freq="MS", tz="UTC")
    data = pd.DataFrame(
        [(month, zone, 100.0) for month in months for zone in ("78701", "78702", "78703")],
        columns=["timestamp", "zone_id", "demand_liters"],
    )
    pd.testing.assert_frame_equal(drop_partial_months(data), data)

    partial = data["timestamp"] == months[-1]
    data.loc[partial, "demand_liters"] = [5.0, 20.0, 100.0]

    assert drop_partial_months(data)["timestamp"].max() == months[-2]


def test_unknown_austin_schema_is_rejected() -> None:
    with pytest.raises(PublicDataError, match="Expected one of"):
        normalize_austin_consumption(pd.DataFrame({"unknown": [1]}))


def test_austin_html_outage_page_is_rejected() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<!DOCTYPE html><title>Site Currently Unavailable</title>",
        )
    )

    with (
        httpx.Client(transport=transport) as client,
        pytest.raises(PublicDataError, match="outage page"),
    ):
        download_austin_consumption(client=client)


def test_austin_csv_download_returns_metadata() -> None:
    csv_content = austin_source_data().to_csv(index=False)
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/csv"},
            text=csv_content,
        )
    )

    with httpx.Client(transport=transport) as client:
        dataframe, metadata = download_austin_consumption(client=client)

    assert len(dataframe) == 2
    assert metadata["dataset_id"] == "sxk7-7k6z"
    assert metadata["source_rows"] == 3


def test_daily_weather_is_aggregated_monthly() -> None:
    payload: dict[str, Any] = {
        "daily": {
            "time": ["2024-01-01", "2024-01-02", "2024-02-01"],
            "temperature_2m_mean": [10.0, 20.0, 30.0],
            "temperature_2m_max": [15.0, 35.0, 34.0],
            "precipitation_sum": [1.0, 2.0, 4.0],
            "et0_fao_evapotranspiration": [1.0, 2.0, 4.0],
            "sunshine_duration": [3_600.0, 7_200.0, 10_800.0],
            "wind_speed_10m_max": [10.0, 20.0, 30.0],
        }
    }
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))

    with httpx.Client(transport=transport) as client:
        weather = download_monthly_weather(
            pd.Timestamp("2024-01-01", tz="UTC"),
            pd.Timestamp("2024-02-29", tz="UTC"),
            client=client,
        )

    assert len(weather) == 2
    assert weather.iloc[0]["temperature_c"] == 15.0
    assert weather.iloc[0]["rainfall_mm"] == 3.0
    assert weather.iloc[0]["evapotranspiration_mm"] == 3.0
    assert weather.iloc[0]["sunshine_hours"] == 3.0
    assert weather.iloc[0]["hot_days"] == 1
    assert weather.iloc[0]["dry_days"] == 0


def test_public_dataset_requires_overlapping_periods() -> None:
    consumption = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2024-01-01", tz="UTC")],
            "zone_id": ["78701"],
            "demand_liters": [1_000.0],
        }
    )
    weather = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2025-01-01", tz="UTC")],
            "temperature_c": [20.0],
            "rainfall_mm": [0.0],
        }
    )

    with pytest.raises(PublicDataError, match="do not overlap"):
        build_public_dataset(consumption, weather)


def test_public_dataset_has_training_contract() -> None:
    consumption = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2024-01-01", tz="UTC")],
            "zone_id": ["78701"],
            "demand_liters": [1_000.0],
        }
    )
    weather = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2024-01-01", tz="UTC")],
            "temperature_c": [20.0],
            "temperature_max_c": [25.0],
            "rainfall_mm": [5.0],
            "evapotranspiration_mm": [3.0],
            "sunshine_hours": [8.0],
            "wind_speed_max_kmh": [15.0],
            "cooling_degree_days": [2.0],
            "hot_days": [0],
            "dry_days": [0],
        }
    )

    result = build_public_dataset(consumption, weather)

    assert list(result.columns) == [
        "timestamp",
        "zone_id",
        "temperature_c",
        "temperature_max_c",
        "rainfall_mm",
        "evapotranspiration_mm",
        "sunshine_hours",
        "wind_speed_max_kmh",
        "cooling_degree_days",
        "hot_days",
        "dry_days",
        "demand_liters",
    ]


def test_weekly_drought_is_aggregated_monthly() -> None:
    payload = [
        {
            "mapDate": "2024-01-02T00:00:00",
            "d0": 50.0,
            "d1": 40.0,
            "d2": 30.0,
            "d3": 20.0,
            "d4": 10.0,
        },
        {
            "mapDate": "2024-01-09T00:00:00",
            "d0": 70.0,
            "d1": 50.0,
            "d2": 30.0,
            "d3": 10.0,
            "d4": 0.0,
        },
    ]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))

    with httpx.Client(transport=transport) as client:
        result = download_monthly_drought(
            pd.Timestamp("2024-01-01", tz="UTC"),
            pd.Timestamp("2024-01-31", tz="UTC"),
            client=client,
        )

    assert result.iloc[0]["drought_d0_percent"] == 60.0
    assert result.iloc[0]["drought_severity_index"] == 155.0


def test_census_records_are_normalized() -> None:
    payload = [
        [
            "B01003_001E",
            "B25001_001E",
            "B25003_001E",
            "B19013_001E",
            "B25002_001E",
            "B25002_003E",
            "zip code tabulation area",
        ],
        ["1000", "500", "450", "75000", "500", "50", "78701"],
    ]
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json=payload))

    with httpx.Client(transport=transport) as client:
        result = download_annual_census(
            2022,
            2022,
            api_key="test-key",
            client=client,
        )

    assert result.iloc[0]["population"] == 1000
    assert result.iloc[0]["vacancy_rate"] == pytest.approx(0.1)


def test_census_html_error_reports_failing_year() -> None:
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            headers={"content-type": "text/html"},
            text="<html><head><title>Invalid Key</title></head></html>",
        )
    )

    with (
        httpx.Client(transport=transport) as client,
        pytest.raises(PublicDataError, match="ACS 2022.*Invalid Key"),
    ):
        download_annual_census(
            2022,
            2022,
            api_key=" bad-key ",
            client=client,
        )


def test_census_alignment_uses_two_year_publication_lag() -> None:
    monthly = pd.DataFrame(
        {
            "timestamp": [pd.Timestamp("2024-06-01", tz="UTC")],
            "zone_id": ["78701"],
        }
    )
    census = pd.DataFrame(
        {
            "acs_year": [2022],
            "zone_id": ["78701"],
            "population": [1000],
            "housing_units": [500],
            "occupied_housing_units": [450],
            "median_household_income": [75000],
            "vacancy_rate": [0.1],
        }
    )

    result = align_census_to_monthly_data(monthly, census)

    assert result.iloc[0]["acs_year"] == 2022
    assert result.iloc[0]["population"] == 1000


def test_census_alignment_does_not_backfill_future_releases() -> None:
    monthly = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2012-06-01", tz="UTC"),
                pd.Timestamp("2013-06-01", tz="UTC"),
            ],
            "zone_id": ["78701", "78701"],
        }
    )
    census = pd.DataFrame(
        {
            "acs_year": [2011],
            "zone_id": ["78701"],
            "population": [1000],
            "housing_units": [500],
            "occupied_housing_units": [450],
            "median_household_income": [75000],
            "vacancy_rate": [0.1],
        }
    )

    result = align_census_to_monthly_data(monthly, census)

    assert list(result["timestamp"]) == [pd.Timestamp("2013-06-01", tz="UTC")]
