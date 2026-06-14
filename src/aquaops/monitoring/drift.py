import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def population_stability_index(
    reference: pd.Series,
    current: pd.Series,
    *,
    bins: int = 10,
    epsilon: float = 1e-6,
) -> float:
    reference_values = reference.dropna().to_numpy(dtype=float)
    current_values = current.dropna().to_numpy(dtype=float)

    if reference_values.size == 0 or current_values.size == 0:
        raise ValueError("Reference and current data cannot be empty.")

    if bins < 2:
        raise ValueError("At least two bins are required.")

    boundaries = np.unique(np.quantile(reference_values, np.linspace(0, 1, bins + 1)))

    if boundaries.size < 2:
        return 0.0

    boundaries[0] = -np.inf
    boundaries[-1] = np.inf

    reference_counts, _ = np.histogram(reference_values, bins=boundaries)
    current_counts, _ = np.histogram(current_values, bins=boundaries)

    reference_ratio = reference_counts / reference_counts.sum()
    current_ratio = current_counts / current_counts.sum()

    reference_ratio = np.clip(reference_ratio, epsilon, None)
    current_ratio = np.clip(current_ratio, epsilon, None)

    return float(
        np.sum((current_ratio - reference_ratio) * np.log(current_ratio / reference_ratio))
    )


def calculate_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    columns: list[str],
    *,
    threshold: float = 0.2,
) -> dict[str, object]:
    results: dict[str, dict[str, object]] = {}

    for column in columns:
        if column not in reference or column not in current:
            raise ValueError(f"Missing drift column: {column}")

        score = population_stability_index(
            reference[column],
            current[column],
        )

        results[column] = {
            "psi": round(score, 6),
            "drift_detected": score >= threshold,
        }

    return {
        "threshold": threshold,
        "drift_detected": any(result["drift_detected"] for result in results.values()),
        "features": results,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate an AquaOps drift report.")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("data/raw/water_demand.csv"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/drift_report.json"),
    )
    parser.add_argument("--reference-days", type=int, default=30)
    parser.add_argument("--current-days", type=int, default=7)
    parser.add_argument("--threshold", type=float, default=0.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = pd.read_csv(args.data)
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)

    latest = data["timestamp"].max()
    current_start = latest - pd.Timedelta(days=args.current_days)
    reference_start = current_start - pd.Timedelta(days=args.reference_days)

    reference = data[(data["timestamp"] >= reference_start) & (data["timestamp"] < current_start)]
    current = data[data["timestamp"] >= current_start]

    report = calculate_drift(
        reference,
        current,
        ["demand_liters", "temperature_c", "rainfall_mm"],
        threshold=args.threshold,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Drift detected: {report['drift_detected']}")
    print(f"Report saved to {args.output}")


if __name__ == "__main__":
    main()
