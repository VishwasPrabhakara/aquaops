from pathlib import Path
from typing import Any

import joblib
import pandas as pd


class ModelArtifactError(RuntimeError):
    """Raised when a trained model artifact is missing or invalid."""


class Predictor:
    def __init__(self, model_path: Path) -> None:
        if not model_path.exists():
            raise ModelArtifactError(f"Model artifact not found: {model_path}")

        artifact: dict[str, Any] = joblib.load(model_path)

        if "model" not in artifact or "feature_columns" not in artifact:
            raise ModelArtifactError("Model artifact is missing required fields.")

        self.model = artifact["model"]
        self.feature_columns: list[str] = artifact["feature_columns"]
        self.metrics: dict[str, float] = artifact.get("metrics", {})
        self.cutoff: str | None = artifact.get("cutoff")

    def predict(self, features: dict[str, Any]) -> float:
        missing = set(self.feature_columns).difference(features)

        if missing:
            columns = ", ".join(sorted(missing))
            raise ValueError(f"Missing prediction features: {columns}")

        dataframe = pd.DataFrame([{column: features[column] for column in self.feature_columns}])

        prediction = float(self.model.predict(dataframe)[0])

        if prediction < 0:
            return 0.0

        return prediction
