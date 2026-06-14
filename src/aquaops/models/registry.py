import json
import shutil
from pathlib import Path
from typing import Any


def should_promote(
    candidate_metrics: dict[str, float],
    champion_metrics: dict[str, float] | None,
    *,
    metric: str = "smape",
    maximum_value: float = 25.0,
    baseline_metrics: dict[str, float] | None = None,
    minimum_baseline_improvement: float = 0.0,
    windows_won: int | None = None,
    minimum_windows_won: int = 0,
) -> bool:
    candidate = candidate_metrics.get(metric)

    if candidate is None:
        raise ValueError(f"Candidate metric is missing: {metric}")

    if candidate > maximum_value:
        return False

    if baseline_metrics is not None:
        baseline = baseline_metrics.get(metric)
        if baseline is None:
            raise ValueError(f"Baseline metric is missing: {metric}")
        if candidate > baseline - minimum_baseline_improvement:
            return False

    if windows_won is not None and windows_won < minimum_windows_won:
        return False

    if champion_metrics is None:
        return True

    champion = champion_metrics.get(metric)
    if champion is None:
        raise ValueError(f"Champion metric is missing: {metric}")

    return candidate < champion


def promote_candidate(
    candidate_path: Path,
    champion_path: Path,
    metadata_path: Path,
    candidate_metrics: dict[str, float],
    *,
    evaluation: dict[str, Any] | None = None,
) -> None:
    if not candidate_path.exists():
        raise FileNotFoundError(f"Candidate model not found: {candidate_path}")

    champion_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(candidate_path, champion_path)

    metadata: dict[str, Any] = {
        "model_path": str(champion_path),
        "metrics": candidate_metrics,
    }
    if evaluation is not None:
        metadata["evaluation"] = evaluation

    metadata_path.write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )


def load_champion_metrics(
    metadata_path: Path,
) -> dict[str, float] | None:
    if not metadata_path.exists():
        return None

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metrics = metadata.get("metrics")

    if not isinstance(metrics, dict):
        raise ValueError("Champion metadata contains invalid metrics.")

    return {str(key): float(value) for key, value in metrics.items()}
