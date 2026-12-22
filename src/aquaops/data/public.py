import argparse
import io
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

AUSTIN_DATASET_ID = "sxk7-7k6z"
AUSTIN_CSV_URL = (
    f"https://data.austintexas.gov/api/views/{AUSTIN_DATASET_ID}/rows.csv?accessType=DOWNLOAD"
)
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
USDM_URL = (
    "https://usdmdataservices.unl.edu/api/CountyStatistics/"
    "GetDroughtSeverityStatisticsByAreaPercent"
)
TRAVIS_COUNTY_FIPS = "48453"
CENSUS_ACS_URL = "https://api.census.gov/data/{year}/acs/acs5"
CENSUS_VARIABLES = {
    "B01003_001E": "population",
    "B25001_001E": "housing_units",
    "B25003_001E": "occupied_housing_units",
    "B19013_001E": "median_household_income",
    "B25002_001E": "housing_occupancy_total",
    "B25002_003E": "vacant_housing_units",
}
AUSTIN_LATITUDE = 30.2672
AUSTIN_LONGITUDE = -97.7431


class PublicDataError(RuntimeError):
    """Raised when a public source is unavailable or has an unexpected schema."""


def normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def find_column(columns: list[str], aliases: set[str]) -> str:
    normalized = {normalized_name(column): column for column in columns}
    for alias in aliases:
        if alias in normalized:
            return normalized[alias]
    raise PublicDataError(f"Expected one of {sorted(aliases)}; received {sorted(normalized)}.")


def parse_monthly_timestamp(dataframe: pd.DataFrame) -> pd.Series:
    columns = list(dataframe.columns)
    normalized = {normalized_name(column): column for column in columns}

    if "year_month" in normalized:
        values = (
            dataframe[normalized["year_month"]]
            .astype(str)
            .str.strip()
            .str.replace(r"\.0$", "", regex=True)
        )
        parsed = pd.to_datetime(values, format="%Y%m", errors="coerce", utc=True)
        if parsed.notna().any():
            return parsed

    for alias in {"timestamp", "date", "month_date", "billing_month"}:
        if alias in normalized:
            parsed = pd.to_datetime(dataframe[normalized[alias]], errors="coerce", utc=True)
            if parsed.notna().any():
                return parsed.dt.strftime("%Y-%m-01").pipe(pd.to_datetime, utc=True)

    year_column = find_column(columns, {"year", "calendar_year"})
    month_column = find_column(columns, {"month", "calendar_month", "month_number"})
    combined = (
        dataframe[year_column].astype(str).str.strip()
        + "-"
        + dataframe[month_column].astype(str).str.strip()
        + "-01"
    )
    parsed = pd.to_datetime(combined, errors="coerce", utc=True)
    if parsed.isna().all():
        raise PublicDataError("Austin dataset contains no parseable monthly dates.")
    return parsed


def normalize_austin_consumption(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        raise PublicDataError("Austin water dataset is empty.")

    columns = list(dataframe.columns)
    zip_column = find_column(
        columns,
        {"zip_code", "zipcode", "zip", "postal_code", "customer_zip_code"},
    )
    gallons_column = find_column(
        columns,
        {
            "total_gallons",
            "consumption_gallons",
            "water_consumption_gallons",
            "gallons",
            "total_consumption",
        },
    )

    normalized = pd.DataFrame(
        {
            "timestamp": parse_monthly_timestamp(dataframe),
            "zone_id": dataframe[zip_column].astype(str).str.extract(r"(\d{5})")[0],
            "demand_liters": (
                pd.to_numeric(
                    dataframe[gallons_column].astype(str).str.replace(",", ""),
                    errors="coerce",
                )
                * 3.785411784
            ),
        }
    ).dropna()

    normalized = (
        normalized.groupby(["timestamp", "zone_id"], as_index=False)["demand_liters"]
        .sum()
        .sort_values(["timestamp", "zone_id"])
        .reset_index(drop=True)
    )

    if normalized.empty:
        raise PublicDataError("Austin records could not be normalized.")
    return normalized


def drop_partial_months(consumption: pd.DataFrame) -> pd.DataFrame:
    """Remove trailing months that the utility has only partly published.

    A month counts as partial when the typical zone reports under half of its demand
    from a year earlier. Such a month looks like a collapse in demand, not missing data.
    """
    monthly = consumption.pivot(index="timestamp", columns="zone_id", values="demand_liters")
    while len(monthly) > 12:
        latest = monthly.index[-1]
        year_ago = latest - pd.DateOffset(years=1)
        if year_ago not in monthly.index:
            break
        if (monthly.loc[latest] / monthly.loc[year_ago]).median() >= 0.5:
            break
        monthly = monthly.iloc[:-1]
    kept = consumption["timestamp"] <= monthly.index[-1]
    return consumption[kept].reset_index(drop=True)


def download_austin_consumption(
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 60.0,
    retries: int = 3,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    owns_client = client is None
    active_client = client or httpx.Client(
        timeout=timeout_seconds,
        follow_redirects=True,
        headers={"User-Agent": "AquaOps/0.1 public-data portfolio"},
    )

    last_error: httpx.HTTPError | None = None
    response: httpx.Response | None = None
    try:
        for attempt in range(retries):
            try:
                response = active_client.get(AUSTIN_CSV_URL)
                response.raise_for_status()
                break
            except httpx.HTTPError as error:
                last_error = error
                if attempt < retries - 1:
                    time.sleep(2**attempt)
        else:
            raise PublicDataError(
                f"City of Austin download failed after {retries} attempts: {last_error}"
            ) from last_error
    finally:
        if owns_client:
            active_client.close()

    if response is None:
        raise PublicDataError("City of Austin download returned no response.")

    content_type = response.headers.get("content-type", "").lower()
    if "html" in content_type or response.text.lstrip().lower().startswith("<!doctype html"):
        raise PublicDataError("City of Austin portal returned an HTML outage page.")

    raw = pd.read_csv(io.StringIO(response.text))
    metadata = {
        "dataset_id": AUSTIN_DATASET_ID,
        "source_url": AUSTIN_CSV_URL,
        "retrieved_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "source_rows": len(raw),
        "source_columns": list(raw.columns),
    }
    return drop_partial_months(normalize_austin_consumption(raw)), metadata


def download_monthly_weather(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 60.0,
) -> pd.DataFrame:
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds)
    params = {
        "latitude": AUSTIN_LATITUDE,
        "longitude": AUSTIN_LONGITUDE,
        "start_date": start.strftime("%Y-%m-%d"),
        "end_date": end.strftime("%Y-%m-%d"),
        "daily": (
            "temperature_2m_mean,temperature_2m_max,precipitation_sum,"
            "et0_fao_evapotranspiration,sunshine_duration,wind_speed_10m_max"
        ),
        "timezone": "UTC",
    }

    try:
        response = active_client.get(OPEN_METEO_URL, params=params)
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise PublicDataError(f"Open-Meteo download failed: {error}") from error
    finally:
        if owns_client:
            active_client.close()

    daily = payload.get("daily", {})
    weather = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(daily.get("time", []), errors="coerce", utc=True),
            "temperature_c": pd.to_numeric(
                pd.Series(daily.get("temperature_2m_mean", [])), errors="coerce"
            ),
            "rainfall_mm": pd.to_numeric(
                pd.Series(daily.get("precipitation_sum", [])), errors="coerce"
            ),
            "temperature_max_c": pd.to_numeric(
                pd.Series(daily.get("temperature_2m_max", [])), errors="coerce"
            ),
            "evapotranspiration_mm": pd.to_numeric(
                pd.Series(daily.get("et0_fao_evapotranspiration", [])),
                errors="coerce",
            ),
            "sunshine_seconds": pd.to_numeric(
                pd.Series(daily.get("sunshine_duration", [])), errors="coerce"
            ),
            "wind_speed_max_kmh": pd.to_numeric(
                pd.Series(daily.get("wind_speed_10m_max", [])), errors="coerce"
            ),
        }
    ).dropna(subset=["timestamp"])

    if weather.empty:
        raise PublicDataError("Open-Meteo returned no usable weather records.")

    weather["timestamp"] = pd.to_datetime(
        weather["timestamp"].dt.strftime("%Y-%m-01"),
        utc=True,
    )
    weather["cooling_degree_days"] = (weather["temperature_c"] - 18.0).clip(lower=0)
    weather["hot_day"] = (weather["temperature_max_c"] >= 32.0).astype("int8")
    weather["dry_day"] = (weather["rainfall_mm"] < 1.0).astype("int8")
    return (
        weather.groupby("timestamp", as_index=False)
        .agg(
            temperature_c=("temperature_c", "mean"),
            temperature_max_c=("temperature_max_c", "mean"),
            rainfall_mm=("rainfall_mm", "sum"),
            evapotranspiration_mm=("evapotranspiration_mm", "sum"),
            sunshine_hours=("sunshine_seconds", lambda values: values.sum() / 3600.0),
            wind_speed_max_kmh=("wind_speed_max_kmh", "mean"),
            cooling_degree_days=("cooling_degree_days", "sum"),
            hot_days=("hot_day", "sum"),
            dry_days=("dry_day", "sum"),
        )
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def download_monthly_drought(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    client: httpx.Client | None = None,
    timeout_seconds: float = 60.0,
) -> pd.DataFrame:
    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds)
    records: list[dict[str, Any]] = []
    chunk_start = start.normalize()

    try:
        while chunk_start <= end:
            chunk_end = min(chunk_start + pd.DateOffset(years=1) - pd.Timedelta(days=1), end)
            params = {
                "aoi": TRAVIS_COUNTY_FIPS,
                "startdate": f"{chunk_start.month}/{chunk_start.day}/{chunk_start.year}",
                "enddate": f"{chunk_end.month}/{chunk_end.day}/{chunk_end.year}",
                "statisticsType": "1",
            }
            response = active_client.get(USDM_URL, params=params)
            response.raise_for_status()
            content_type = response.headers.get("content-type", "").lower()
            if "csv" in content_type:
                chunk = pd.read_csv(io.StringIO(response.text))
                records.extend(chunk.to_dict(orient="records"))
            else:
                payload = response.json()
                if not isinstance(payload, list):
                    raise PublicDataError("U.S. Drought Monitor returned an invalid response.")
                records.extend(payload)
            chunk_start = chunk_end + pd.Timedelta(days=1)
    except (httpx.HTTPError, ValueError) as error:
        raise PublicDataError(f"U.S. Drought Monitor download failed: {error}") from error
    finally:
        if owns_client:
            active_client.close()

    drought = pd.DataFrame(records)
    drought = drought.rename(
        columns={column: normalized_name(column) for column in drought.columns}
    )
    required = {"mapDate", "d0", "d1", "d2", "d3", "d4"}
    required = {normalized_name(column) for column in required}
    if drought.empty or not required.issubset(drought.columns):
        raise PublicDataError("U.S. Drought Monitor returned no usable records.")

    map_dates = drought["mapdate"].astype(str).str.replace(r"\.0$", "", regex=True)
    drought["timestamp"] = pd.to_datetime(
        map_dates,
        format="%Y%m%d",
        errors="coerce",
        utc=True,
    )
    missing_dates = drought["timestamp"].isna()
    drought.loc[missing_dates, "timestamp"] = pd.to_datetime(
        map_dates[missing_dates],
        errors="coerce",
        utc=True,
    )
    drought["timestamp"] = pd.to_datetime(
        drought["timestamp"].dt.strftime("%Y-%m-01"),
        utc=True,
    )
    drought_columns = ["d0", "d1", "d2", "d3", "d4"]
    drought[drought_columns] = drought[drought_columns].apply(pd.to_numeric, errors="coerce")
    monthly = drought.groupby("timestamp", as_index=False)[drought_columns].mean()
    monthly = monthly.rename(
        columns={column: f"drought_{column}_percent" for column in drought_columns}
    )
    severity_columns = [f"drought_{column}_percent" for column in drought_columns]
    monthly["drought_severity_index"] = monthly[severity_columns].sum(axis=1)
    return monthly.sort_values("timestamp").reset_index(drop=True)


def download_annual_census(
    start_year: int,
    end_year: int,
    *,
    api_key: str,
    client: httpx.Client | None = None,
    timeout_seconds: float = 60.0,
) -> pd.DataFrame:
    api_key = api_key.strip().strip("\"'")
    if not api_key:
        raise PublicDataError("CENSUS_API_KEY is required for ACS enrichment.")
    if start_year > end_year:
        raise PublicDataError("Census start year must not exceed end year.")

    owns_client = client is None
    active_client = client or httpx.Client(timeout=timeout_seconds, follow_redirects=True)
    frames: list[pd.DataFrame] = []

    try:
        for year in range(start_year, end_year + 1):
            response = active_client.get(
                CENSUS_ACS_URL.format(year=year),
                params={
                    "get": ",".join(CENSUS_VARIABLES),
                    "for": "zip code tabulation area:*",
                    "key": api_key,
                },
            )
            if response.is_error:
                preview = " ".join(response.text.split())[:200]
                raise PublicDataError(
                    f"Census ACS {year} request failed with HTTP {response.status_code}: {preview}"
                )
            content_type = response.headers.get("content-type", "").lower()
            response_text = response.text.lstrip()
            if "html" in content_type or response_text.lower().startswith("<html"):
                title_match = re.search(
                    r"<title>\s*(.*?)\s*</title>",
                    response.text,
                    flags=re.IGNORECASE | re.DOTALL,
                )
                message = title_match.group(1).strip() if title_match else "HTML error page"
                raise PublicDataError(f"Census ACS {year} rejected the request: {message}.")

            try:
                payload = response.json()
            except ValueError as error:
                preview = " ".join(response.text.split())[:160]
                raise PublicDataError(
                    f"Census ACS {year} returned non-JSON content: {preview}"
                ) from error
            if not isinstance(payload, list) or len(payload) < 2:
                raise PublicDataError(f"Census ACS returned no usable records for {year}.")

            frame = pd.DataFrame(payload[1:], columns=payload[0])
            frame = frame.rename(
                columns={
                    **CENSUS_VARIABLES,
                    "zip code tabulation area": "zone_id",
                }
            )
            frame["acs_year"] = year
            frames.append(frame)
    except (httpx.HTTPError, ValueError) as error:
        raise PublicDataError(f"Census ACS download failed: {error}") from error
    finally:
        if owns_client:
            active_client.close()

    census = pd.concat(frames, ignore_index=True)
    numeric_columns = list(CENSUS_VARIABLES.values())
    census[numeric_columns] = census[numeric_columns].apply(pd.to_numeric, errors="coerce")
    census["zone_id"] = census["zone_id"].astype(str).str.zfill(5)
    census["vacancy_rate"] = census["vacant_housing_units"] / census[
        "housing_occupancy_total"
    ].replace(0, pd.NA)
    return census[
        [
            "acs_year",
            "zone_id",
            "population",
            "housing_units",
            "occupied_housing_units",
            "median_household_income",
            "vacancy_rate",
        ]
    ].dropna()


def align_census_to_monthly_data(
    dataframe: pd.DataFrame,
    census: pd.DataFrame,
    *,
    publication_lag_years: int = 2,
) -> pd.DataFrame:
    if publication_lag_years < 1:
        raise ValueError("Census publication lag must be at least one year.")

    aligned = dataframe.copy()
    timestamps = pd.to_datetime(aligned["timestamp"], errors="raise", utc=True)
    aligned["acs_year"] = timestamps.dt.year - publication_lag_years
    aligned = aligned.merge(census, on=["acs_year", "zone_id"], how="left")

    census_columns = [
        "population",
        "housing_units",
        "occupied_housing_units",
        "median_household_income",
        "vacancy_rate",
    ]
    missing_fraction = aligned[census_columns].isna().all(axis=1).mean()
    if missing_fraction >= 1.0:
        raise PublicDataError("Census ACS records do not overlap the Austin ZIP codes.")

    aligned[census_columns] = aligned[census_columns].astype("float64")
    aligned[census_columns] = aligned.groupby("zone_id")[census_columns].ffill()
    aligned = aligned.dropna(subset=census_columns)
    return aligned


def build_public_dataset(
    consumption: pd.DataFrame,
    weather: pd.DataFrame,
    drought: pd.DataFrame | None = None,
    census: pd.DataFrame | None = None,
) -> pd.DataFrame:
    merged = consumption.merge(weather, on="timestamp", how="inner")
    if drought is not None:
        merged = merged.merge(drought, on="timestamp", how="inner")
    if census is not None:
        merged = align_census_to_monthly_data(merged, census)
    if merged.empty:
        raise PublicDataError("Public source periods do not overlap.")
    drought_columns = (
        [
            "drought_d0_percent",
            "drought_d1_percent",
            "drought_d2_percent",
            "drought_d3_percent",
            "drought_d4_percent",
            "drought_severity_index",
        ]
        if drought is not None
        else []
    )
    census_columns = (
        [
            "acs_year",
            "population",
            "housing_units",
            "occupied_housing_units",
            "median_household_income",
            "vacancy_rate",
        ]
        if census is not None
        else []
    )
    return (
        merged[
            [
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
                *drought_columns,
                *census_columns,
                "demand_liters",
            ]
        ]
        .sort_values(["timestamp", "zone_id"])
        .reset_index(drop=True)
    )


def ingest_public_data(
    output_path: Path,
    metadata_path: Path,
) -> pd.DataFrame:
    consumption, metadata = download_austin_consumption()
    weather = download_monthly_weather(
        consumption["timestamp"].min(),
        consumption["timestamp"].max() + pd.offsets.MonthEnd(1),
    )
    drought = download_monthly_drought(
        consumption["timestamp"].min(),
        consumption["timestamp"].max() + pd.offsets.MonthEnd(1),
    )
    census_api_key = os.getenv("CENSUS_API_KEY")
    census = None
    if census_api_key:
        census = download_annual_census(
            max(2011, consumption["timestamp"].min().year - 2),
            consumption["timestamp"].max().year - 2,
            api_key=census_api_key,
        )
    dataset = build_public_dataset(consumption, weather, drought, census)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    metadata.update(
        {
            "normalized_rows": len(dataset),
            "zones": int(dataset["zone_id"].nunique()),
            "start": dataset["timestamp"].min().isoformat(),
            "end": dataset["timestamp"].max().isoformat(),
            "weather_source": OPEN_METEO_URL,
            "weather_variables": [
                "temperature_2m_mean",
                "temperature_2m_max",
                "precipitation_sum",
                "et0_fao_evapotranspiration",
                "sunshine_duration",
                "wind_speed_10m_max",
            ],
            "drought_source": USDM_URL,
            "drought_area": {
                "name": "Travis County, Texas",
                "fips": TRAVIS_COUNTY_FIPS,
            },
            "census_source": CENSUS_ACS_URL if census is not None else None,
            "census_enriched": census is not None,
            "census_publication_lag_years": 2 if census is not None else None,
            "census_variables": CENSUS_VARIABLES if census is not None else None,
            "synthetic": False,
        }
    )
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download observed Austin water consumption and historical weather."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/public/austin_water_demand.csv"),
    )
    parser.add_argument(
        "--metadata",
        type=Path,
        default=Path("data/public/provenance.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        dataset = ingest_public_data(args.output, args.metadata)
    except PublicDataError as error:
        raise SystemExit(f"Observed-data ingestion failed: {error}") from None
    print(
        f"Created {len(dataset):,} observed rows across "
        f"{dataset['zone_id'].nunique()} ZIP-code zones at {args.output}"
    )


if __name__ == "__main__":
    main()
