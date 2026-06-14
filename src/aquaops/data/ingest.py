import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_demo_data(
    *,
    days: int = 180,
    zones: int = 4,
    seed: int = 42,
) -> pd.DataFrame:
    if days < 30:
        raise ValueError("At least 30 days are required.")

    if zones < 1:
        raise ValueError("At least one zone is required.")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(
        "2025-01-01",
        periods=days * 24,
        freq="h",
        tz="UTC",
    )

    records: list[pd.DataFrame] = []

    for zone_number in range(1, zones + 1):
        hour = timestamps.hour.to_numpy()
        day_of_week = timestamps.dayofweek.to_numpy()
        day_number = np.arange(len(timestamps))

        temperature = (
            25
            + 7 * np.sin(2 * np.pi * hour / 24)
            + 3 * np.sin(2 * np.pi * day_number / (24 * 90))
            + rng.normal(0, 1.5, len(timestamps))
        )

        rainfall = np.where(
            rng.random(len(timestamps)) < 0.08,
            rng.gamma(shape=2.0, scale=2.0, size=len(timestamps)),
            0.0,
        )

        morning_peak = 350 * np.exp(-0.5 * ((hour - 7) / 2) ** 2)
        evening_peak = 450 * np.exp(-0.5 * ((hour - 19) / 2.5) ** 2)
        weekend_effect = np.where(day_of_week >= 5, -120, 0)
        zone_effect = zone_number * 180

        demand = (
            1_500
            + zone_effect
            + morning_peak
            + evening_peak
            + temperature * 18
            - rainfall * 12
            + weekend_effect
            + rng.normal(0, 65, len(timestamps))
        )

        records.append(
            pd.DataFrame(
                {
                    "timestamp": timestamps,
                    "zone_id": f"zone-{zone_number:02d}",
                    "temperature_c": temperature.round(2),
                    "rainfall_mm": rainfall.round(2),
                    "demand_liters": np.maximum(demand, 0).round(2),
                }
            )
        )

    return (
        pd.concat(records, ignore_index=True)
        .sort_values(["timestamp", "zone_id"])
        .reset_index(drop=True)
    )


def save_dataset(dataframe: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_path, index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate the reproducible AquaOps demonstration dataset."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/water_demand.csv"),
    )
    parser.add_argument("--days", type=int, default=180)
    parser.add_argument("--zones", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataframe = generate_demo_data(
        days=args.days,
        zones=args.zones,
        seed=args.seed,
    )
    save_dataset(dataframe, args.output)

    print(
        f"Created {len(dataframe):,} rows across "
        f"{dataframe['zone_id'].nunique()} zones at {args.output}"
    )


if __name__ == "__main__":
    main()
