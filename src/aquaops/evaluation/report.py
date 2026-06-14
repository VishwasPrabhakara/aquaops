import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from aquaops.features.build import build_features, select_stable_zones
from aquaops.models.train import EXCLUDED_COLUMNS, TARGET_COLUMN, build_model


def save_figure(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=180, bbox_inches="tight")
    plt.close()


def generate_report(config_path: Path, output_dir: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    raw = pd.read_csv(config["data"]["raw_path"])
    filtering = config["data"]["filtering"]
    raw = select_stable_zones(
        raw,
        minimum_months=filtering["minimum_months"],
        minimum_mean_demand_liters=filtering["minimum_mean_demand_liters"],
        require_latest_month=filtering["require_latest_month"],
    )
    features = build_features(
        raw,
        lags=config["features"]["lags"],
        rolling_windows=config["features"]["rolling_windows"],
        add_monthly_features=config["features"]["add_monthly_features"],
    )
    features["timestamp"] = pd.to_datetime(features["timestamp"], utc=True)
    features = features.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)

    feature_columns = [column for column in features.columns if column not in EXCLUDED_COLUMNS]
    periods = pd.Index(features["timestamp"].drop_duplicates().sort_values())
    backtest = config["evaluation"]["backtest"]
    horizon = backtest["horizon_periods"]
    windows = backtest["windows"]
    predictions: list[pd.DataFrame] = []

    for window in range(windows):
        validation_index = len(periods) - horizon * (windows - window)
        train_periods = periods[:validation_index]
        validation_periods = periods[validation_index : validation_index + horizon]
        train = features[features["timestamp"].isin(train_periods)]
        validation = features[features["timestamp"].isin(validation_periods)].copy()
        model = build_model(
            feature_columns,
            model_name=config["model"]["name"],
            model_parameters=config["model"]["parameters"],
            random_seed=config["project"]["random_seed"],
        )
        model.fit(train[feature_columns], train[TARGET_COLUMN])
        validation["prediction"] = np.maximum(
            model.predict(validation[feature_columns]),
            0.0,
        )
        validation["window"] = window + 1
        predictions.append(validation)

    evaluated = pd.concat(predictions, ignore_index=True)
    evaluated["absolute_error"] = (evaluated[TARGET_COLUMN] - evaluated["prediction"]).abs()

    monthly = evaluated.groupby("timestamp", as_index=False)[[TARGET_COLUMN, "prediction"]].sum()
    plt.figure(figsize=(10, 5))
    plt.plot(monthly["timestamp"], monthly[TARGET_COLUMN], label="Actual", linewidth=2)
    plt.plot(monthly["timestamp"], monthly["prediction"], label="Predicted", linewidth=2)
    plt.title("Backtest: Actual vs Predicted Monthly Demand")
    plt.ylabel("Demand (liters)")
    plt.legend()
    save_figure(output_dir / "actual-vs-predicted.png")

    model_smape = (
        200
        * evaluated["absolute_error"]
        / (evaluated[TARGET_COLUMN].abs() + evaluated["prediction"].abs())
    ).mean()
    baseline_scores = {"Extra Trees": model_smape}
    for label, column in (
        ("Lag-1", "demand_lag_1"),
        ("Lag-12", "demand_lag_12"),
        ("Rolling-12", "demand_rolling_mean_12"),
    ):
        baseline_scores[label] = (
            200
            * (evaluated[TARGET_COLUMN] - evaluated[column]).abs()
            / (evaluated[TARGET_COLUMN].abs() + evaluated[column].abs())
        ).mean()
    plt.figure(figsize=(8, 5))
    plt.bar(list(baseline_scores), list(baseline_scores.values()))
    plt.ylabel("sMAPE (%)")
    plt.title("Model vs Forecast Baselines")
    save_figure(output_dir / "baseline-comparison.png")

    zone_error = evaluated.groupby("zone_id")["absolute_error"].mean().sort_values(ascending=False)
    plt.figure(figsize=(11, 5))
    zone_error.plot(kind="bar")
    plt.ylabel("Mean absolute error (liters)")
    plt.title("Forecast Error by ZIP Code")
    save_figure(output_dir / "error-by-zip.png")

    window_scores = evaluated.groupby("window").apply(
        lambda frame: (
            200 * frame["absolute_error"] / (frame[TARGET_COLUMN].abs() + frame["prediction"].abs())
        ).mean(),
        include_groups=False,
    )
    plt.figure(figsize=(7, 5))
    window_scores.plot(kind="bar")
    plt.ylabel("sMAPE (%)")
    plt.title("Rolling Backtest Performance")
    save_figure(output_dir / "backtest-windows.png")

    artifact = joblib.load(config["model"]["artifact_path"])
    fitted_pipeline = artifact["model"].regressor_
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    regressor = fitted_pipeline.named_steps["regressor"]
    names = preprocessor.get_feature_names_out()
    importance = pd.Series(regressor.feature_importances_, index=names).nlargest(15)
    plt.figure(figsize=(9, 6))
    importance.sort_values().plot(kind="barh")
    plt.xlabel("Feature importance")
    plt.title("Champion Model: Top 15 Features")
    save_figure(output_dir / "feature-importance.png")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate AquaOps evaluation charts.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/public.yaml"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("reports/figures"),
    )
    args = parser.parse_args()
    generate_report(args.config, args.output)
    print(f"Generated evaluation charts in {args.output}")


if __name__ == "__main__":
    main()
