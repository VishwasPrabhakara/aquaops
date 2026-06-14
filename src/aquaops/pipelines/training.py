import argparse
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd
import yaml

from aquaops.data.validate import validate_dataframe
from aquaops.features.build import build_features, select_stable_zones
from aquaops.models.registry import (
    load_champion_metrics,
    promote_candidate,
    should_promote,
)
from aquaops.models.train import (
    EXCLUDED_COLUMNS,
    rolling_origin_backtest,
    save_model,
    train_model,
)


def load_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open(encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError("Configuration must contain a YAML mapping.")

    return config


def run_training(config_path: Path) -> dict[str, float]:
    config = load_config(config_path)

    data_config = config["data"]
    feature_config = config["features"]
    model_config = config["model"]
    evaluation_config = config["evaluation"]
    mlflow_config = config["mlflow"]

    raw_path = Path(data_config["raw_path"])
    if not raw_path.exists():
        raise FileNotFoundError(f"Dataset not found: {raw_path}. Run aquaops-ingest first.")

    raw_data = pd.read_csv(raw_path)

    report = validate_dataframe(
        raw_data,
        minimum_rows=data_config["validation"]["minimum_rows"],
        maximum_missing_target_fraction=data_config["validation"][
            "maximum_missing_target_fraction"
        ],
        maximum_duplicate_fraction=data_config["validation"]["maximum_duplicate_fraction"],
    )

    filtering_config = data_config.get("filtering")
    if filtering_config:
        raw_data = select_stable_zones(
            raw_data,
            minimum_months=filtering_config["minimum_months"],
            minimum_mean_demand_liters=filtering_config["minimum_mean_demand_liters"],
            require_latest_month=filtering_config["require_latest_month"],
        )

    featured_data = build_features(
        raw_data,
        lags=feature_config["lags"],
        rolling_windows=feature_config["rolling_windows"],
        add_monthly_features=feature_config.get("add_monthly_features", False),
    )

    processed_path = Path(data_config["processed_path"])
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    featured_data.to_parquet(processed_path, index=False)

    mlflow.set_tracking_uri(mlflow_config["tracking_uri"])
    mlflow.set_experiment(mlflow_config["experiment_name"])

    with mlflow.start_run():
        if "backtest" in evaluation_config:
            backtest_config = evaluation_config["backtest"]
            result = rolling_origin_backtest(
                featured_data,
                horizon_periods=backtest_config["horizon_periods"],
                windows=backtest_config["windows"],
                minimum_train_periods=backtest_config["minimum_train_periods"],
                model_name=model_config["name"],
                model_parameters=model_config.get("parameters"),
                random_seed=config["project"]["random_seed"],
            )
            validation_description = (
                f"{backtest_config['windows']}x{backtest_config['horizon_periods']}"
            )
        else:
            validation_hours = (
                evaluation_config["forecast_horizon_hours"]
                * evaluation_config["validation_windows"]
            )
            result = train_model(
                featured_data,
                validation_hours=validation_hours,
                model_name=model_config["name"],
                model_parameters=model_config.get("parameters"),
                random_seed=config["project"]["random_seed"],
            )
            validation_description = f"{validation_hours} hours"

        feature_columns = [
            column for column in featured_data.columns if column not in EXCLUDED_COLUMNS
        ]

        candidate_path = Path(model_config["candidate_path"])
        champion_path = Path(model_config["artifact_path"])
        metadata_path = Path(model_config["metadata_path"])

        save_model(result, feature_columns, candidate_path)

        champion_metrics = load_champion_metrics(metadata_path)
        baseline_smape = None
        best_baseline_name = None
        if result.baseline_metrics:
            best_baseline_name, best_baseline = min(
                result.baseline_metrics.items(),
                key=lambda item: item[1]["smape"],
            )
            baseline_smape = best_baseline["smape"]

        quality_gate = evaluation_config["quality_gate"]
        promoted = should_promote(
            result.metrics,
            champion_metrics,
            maximum_value=quality_gate["maximum_smape"],
            baseline_metrics=({"smape": baseline_smape} if baseline_smape is not None else None),
            minimum_baseline_improvement=quality_gate.get(
                "minimum_baseline_smape_improvement",
                0.0,
            ),
            windows_won=result.windows_won,
            minimum_windows_won=quality_gate.get("minimum_windows_won", 0),
        )

        if promoted:
            promote_candidate(
                candidate_path,
                champion_path,
                metadata_path,
                result.metrics,
                evaluation={
                    "baseline_metrics": result.baseline_metrics,
                    "fold_metrics": result.fold_metrics,
                    "windows_won": result.windows_won,
                    "best_baseline": best_baseline_name,
                },
            )

        mlflow.log_param("promoted_to_champion", promoted)

        mlflow.log_params(
            {
                "model": model_config["name"],
                "validation": validation_description,
                "feature_count": len(feature_columns),
                "train_rows": result.train_rows,
                "validation_rows": result.validation_rows,
                "source_zones": report.zones,
                "selected_zones": int(featured_data["zone_id"].nunique()),
                "lags": ",".join(map(str, feature_config["lags"])),
                "rolling_windows": ",".join(map(str, feature_config["rolling_windows"])),
            }
        )
        mlflow.log_metrics(result.metrics)
        if baseline_smape is not None:
            mlflow.log_metric("best_baseline_smape", baseline_smape)
        if result.windows_won is not None:
            mlflow.log_metric("backtest_windows_won", result.windows_won)
        mlflow.log_artifact(str(candidate_path), artifact_path="candidate")
        mlflow.log_artifact(str(config_path), artifact_path="configuration")

        maximum_smape = quality_gate["maximum_smape"]
        if result.metrics["smape"] > maximum_smape:
            raise RuntimeError(
                f"Model sMAPE {result.metrics['smape']:.2f}% exceeds "
                f"quality gate {maximum_smape:.2f}%."
            )

    return result.metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the AquaOps training pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/base.yaml"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = run_training(args.config)

    print("Training completed successfully")
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")


if __name__ == "__main__":
    main()
