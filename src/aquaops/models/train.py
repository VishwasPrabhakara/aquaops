from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from aquaops.evaluation.metrics import regression_metrics

TARGET_COLUMN = "demand_liters"
EXCLUDED_COLUMNS = {"timestamp", TARGET_COLUMN}


@dataclass(frozen=True)
class TrainingResult:
    model: Any
    metrics: dict[str, float]
    train_rows: int
    validation_rows: int
    cutoff: pd.Timestamp
    baseline_metrics: dict[str, dict[str, float]] | None = None
    fold_metrics: list[dict[str, float]] | None = None
    windows_won: int | None = None


def temporal_split(
    dataframe: pd.DataFrame,
    *,
    validation_hours: int = 24 * 14,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    if validation_hours <= 0:
        raise ValueError("Validation hours must be positive.")

    data = dataframe.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values("timestamp").reset_index(drop=True)

    latest_timestamp = data["timestamp"].max()
    cutoff = latest_timestamp - pd.Timedelta(hours=validation_hours)

    train = data[data["timestamp"] <= cutoff].copy()
    validation = data[data["timestamp"] > cutoff].copy()

    if train.empty or validation.empty:
        raise ValueError("Temporal split produced an empty partition.")

    if train["timestamp"].max() >= validation["timestamp"].min():
        raise ValueError("Training and validation periods overlap.")

    return train, validation, cutoff


def _log1p_nonnegative(values):
    # Module-level (not a lambda) so saved models stay picklable.
    return np.log1p(np.clip(values, 0, None))


def build_model(
    feature_columns: list[str],
    *,
    model_name: str = "lightgbm",
    model_parameters: dict[str, Any] | None = None,
    random_seed: int = 42,
) -> TransformedTargetRegressor:
    categorical_columns = [column for column in feature_columns if column == "zone_id"]
    numeric_columns = [column for column in feature_columns if column not in categorical_columns]
    encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

    if model_name == "torch_mlp":
        # Neural networks need scaled inputs. Volume features span orders of magnitude
        # across zones, so they go to log space, matching the log1p target.
        volume_columns = [
            column
            for column in numeric_columns
            if column.startswith(("demand_lag_", "demand_rolling_", "demand_expanding_"))
        ]
        other_columns = [column for column in numeric_columns if column not in volume_columns]
        log_scale = Pipeline(
            steps=[
                ("log", FunctionTransformer(_log1p_nonnegative)),
                ("scale", StandardScaler()),
            ]
        )
        transformers = [
            ("categorical", encoder, categorical_columns),
            ("volume", log_scale, volume_columns),
            ("numeric", StandardScaler(), other_columns),
        ]
    else:
        transformers = [
            ("categorical", encoder, categorical_columns),
            ("numeric", "passthrough", numeric_columns),
        ]

    preprocessor = ColumnTransformer(transformers=transformers)

    parameters = dict(model_parameters or {})
    parameters.pop("random_state", None)

    if model_name == "lightgbm":
        defaults: dict[str, Any] = {
            "objective": "regression_l1",
            "n_estimators": 300,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "verbosity": -1,
        }
        defaults.update(parameters)
        regressor = LGBMRegressor(
            **defaults,
            random_state=random_seed,
        )
    elif model_name == "extra_trees":
        defaults = {
            "n_estimators": 300,
            "min_samples_leaf": 3,
            "max_features": 0.8,
            "n_jobs": -1,
        }
        defaults.update(parameters)
        regressor = ExtraTreesRegressor(
            **defaults,
            random_state=random_seed,
        )
    elif model_name == "torch_mlp":
        from aquaops.models.torch_mlp import TorchMLPRegressor

        if "hidden_sizes" in parameters:
            parameters["hidden_sizes"] = tuple(parameters["hidden_sizes"])
        regressor = TorchMLPRegressor(**parameters, random_state=random_seed)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
        check_inverse=False,
    )


def train_model(
    dataframe: pd.DataFrame,
    *,
    validation_hours: int = 24 * 14,
    model_name: str = "lightgbm",
    model_parameters: dict[str, Any] | None = None,
    random_seed: int = 42,
) -> TrainingResult:
    train, validation, cutoff = temporal_split(
        dataframe,
        validation_hours=validation_hours,
    )

    feature_columns = [column for column in dataframe.columns if column not in EXCLUDED_COLUMNS]

    model = build_model(
        feature_columns,
        model_name=model_name,
        model_parameters=model_parameters,
        random_seed=random_seed,
    )

    model.fit(
        train[feature_columns],
        train[TARGET_COLUMN],
    )

    predictions = model.predict(validation[feature_columns])
    metrics = regression_metrics(
        validation[TARGET_COLUMN],
        predictions,
    )

    return TrainingResult(
        model=model,
        metrics=metrics,
        train_rows=len(train),
        validation_rows=len(validation),
        cutoff=cutoff,
    )


def rolling_origin_backtest(
    dataframe: pd.DataFrame,
    *,
    horizon_periods: int = 6,
    windows: int = 4,
    minimum_train_periods: int = 60,
    model_name: str = "lightgbm",
    model_parameters: dict[str, Any] | None = None,
    random_seed: int = 42,
) -> TrainingResult:
    if horizon_periods <= 0 or windows <= 0 or minimum_train_periods <= 0:
        raise ValueError("Backtest settings must be positive.")

    data = dataframe.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], utc=True)
    data = data.sort_values(["timestamp", "zone_id"]).reset_index(drop=True)
    periods = pd.Index(data["timestamp"].drop_duplicates().sort_values())
    required_periods = minimum_train_periods + horizon_periods * windows

    if len(periods) < required_periods:
        raise ValueError(
            f"Backtest requires at least {required_periods} periods; received {len(periods)}."
        )

    feature_columns = [column for column in data.columns if column not in EXCLUDED_COLUMNS]
    model_actual: list[float] = []
    model_predicted: list[float] = []
    baseline_actual: list[float] = []
    baseline_predictions: dict[str, list[float]] = {
        "lag_1": [],
        "seasonal_lag_12": [],
        "rolling_mean_12": [],
    }
    fold_metrics: list[dict[str, float]] = []
    windows_won = 0
    first_validation_start = periods[-horizon_periods * windows]

    for window in range(windows):
        validation_start_index = len(periods) - horizon_periods * (windows - window)
        validation_periods = periods[
            validation_start_index : validation_start_index + horizon_periods
        ]
        train_periods = periods[:validation_start_index]

        train = data[data["timestamp"].isin(train_periods)]
        validation = data[data["timestamp"].isin(validation_periods)]
        model = build_model(
            feature_columns,
            model_name=model_name,
            model_parameters=model_parameters,
            random_seed=random_seed,
        )
        model.fit(train[feature_columns], train[TARGET_COLUMN])
        predictions = np.maximum(model.predict(validation[feature_columns]), 0.0)
        actual = validation[TARGET_COLUMN].to_numpy(dtype=float)

        fold_model_metrics = regression_metrics(actual, predictions)
        fold_baseline_smape: list[float] = []

        for name, column in (
            ("lag_1", "demand_lag_1"),
            ("seasonal_lag_12", "demand_lag_12"),
            ("rolling_mean_12", "demand_rolling_mean_12"),
        ):
            if column not in validation:
                continue
            baseline_prediction = validation[column].to_numpy(dtype=float)
            baseline_predictions[name].extend(baseline_prediction.tolist())
            fold_baseline_smape.append(regression_metrics(actual, baseline_prediction)["smape"])

        if fold_baseline_smape and fold_model_metrics["smape"] < min(fold_baseline_smape):
            windows_won += 1

        fold_metrics.append(
            {
                "window": float(window + 1),
                **fold_model_metrics,
                "best_baseline_smape": min(fold_baseline_smape),
            }
        )
        model_actual.extend(actual.tolist())
        model_predicted.extend(predictions.tolist())
        baseline_actual.extend(actual.tolist())

    metrics = regression_metrics(model_actual, model_predicted)
    baseline_metrics = {
        name: regression_metrics(baseline_actual, predictions)
        for name, predictions in baseline_predictions.items()
        if predictions
    }

    final_model = build_model(
        feature_columns,
        model_name=model_name,
        model_parameters=model_parameters,
        random_seed=random_seed,
    )
    final_model.fit(data[feature_columns], data[TARGET_COLUMN])

    return TrainingResult(
        model=final_model,
        metrics=metrics,
        train_rows=len(data),
        validation_rows=len(model_actual),
        cutoff=first_validation_start,
        baseline_metrics=baseline_metrics,
        fold_metrics=fold_metrics,
        windows_won=windows_won,
    )


def save_model(
    result: TrainingResult,
    feature_columns: list[str],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact = {
        "model": result.model,
        "feature_columns": feature_columns,
        "metrics": result.metrics,
        "cutoff": result.cutoff.isoformat(),
        "baseline_metrics": result.baseline_metrics,
        "fold_metrics": result.fold_metrics,
        "windows_won": result.windows_won,
    }

    joblib.dump(artifact, output_path)
