import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from aquaops.monitoring.drift import calculate_drift
from aquaops.pipelines.training import load_config, run_training


def select_monitoring_windows(
    dataframe: pd.DataFrame,
    *,
    reference_days: int,
    current_days: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if reference_days <= 0 or current_days <= 0:
        raise ValueError("Monitoring windows must be positive.")

    if dataframe.empty:
        raise ValueError("Monitoring data cannot be empty.")

    if "timestamp" not in dataframe.columns:
        raise ValueError("Monitoring data must contain a timestamp column.")

    data = dataframe.copy()
    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        errors="coerce",
        utc=True,
    )

    if data["timestamp"].isna().any():
        raise ValueError("Monitoring data contains invalid timestamps.")

    data = data.sort_values("timestamp").reset_index(drop=True)

    earliest = data["timestamp"].min()
    latest = data["timestamp"].max()

    required_history = pd.Timedelta(days=reference_days + current_days)
    available_history = latest - earliest

    if available_history < required_history:
        raise ValueError(
            "Insufficient history for the requested monitoring windows. "
            f"Required {required_history}, available {available_history}."
        )

    current_start = latest - pd.Timedelta(days=current_days)
    reference_start = current_start - pd.Timedelta(days=reference_days)

    reference = data[
        (data["timestamp"] >= reference_start) & (data["timestamp"] < current_start)
    ].copy()

    current = data[data["timestamp"] >= current_start].copy()

    if reference.empty or current.empty:
        raise ValueError("Monitoring windows produced an empty dataset.")

    if reference["timestamp"].max() >= current["timestamp"].min():
        raise ValueError("Reference and current monitoring windows overlap.")

    return reference, current


def run_retraining(
    config_path: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    config = load_config(config_path)

    data_path = Path(config["data"]["raw_path"])
    monitoring_config = config["monitoring"]

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    data = pd.read_csv(data_path)

    reference, current = select_monitoring_windows(
        data,
        reference_days=int(monitoring_config["reference_window_days"]),
        current_days=int(monitoring_config["current_window_days"]),
    )

    drift_report = calculate_drift(
        reference,
        current,
        [
            "demand_liters",
            "temperature_c",
            "rainfall_mm",
        ],
        threshold=float(monitoring_config["drift_threshold"]),
    )

    reports_directory = Path("reports")
    reports_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    drift_path = reports_directory / "drift_report.json"
    drift_path.write_text(
        json.dumps(drift_report, indent=2),
        encoding="utf-8",
    )

    should_retrain = force or bool(drift_report["drift_detected"])

    result: dict[str, Any] = {
        "drift_detected": bool(drift_report["drift_detected"]),
        "retraining_triggered": should_retrain,
        "metrics": None,
    }

    if should_retrain:
        result["metrics"] = run_training(config_path)

    decision_path = reports_directory / "retraining_decision.json"
    decision_path.write_text(
        json.dumps(result, indent=2),
        encoding="utf-8",
    )

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Evaluate data drift and conditionally retrain AquaOps.")
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help=("Retrain even when drift is not detected."),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    result = run_retraining(
        args.config,
        force=args.force,
    )

    print(f"Drift detected: {result['drift_detected']}")
    print(f"Retraining triggered: {result['retraining_triggered']}")

    metrics = result["metrics"]

    if isinstance(metrics, dict):
        for name, value in metrics.items():
            print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
