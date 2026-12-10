# AquaOps

Production-style MLOps platform for multi-zone urban water-demand forecasting,
controlled model promotion, drift monitoring, and containerized inference.

## Data Modes

| Mode | Purpose | Source |
|---|---|---|
| Observed | Portfolio evaluation and monthly ZIP-code forecasting | City of Austin residential water consumption plus Open-Meteo weather |
| Synthetic | Deterministic tests, CI, demos, and offline development | Seeded AquaOps generator |

The application never silently substitutes synthetic records when a public
source fails. Every observed-data run writes a provenance file containing the
source URL, retrieval time, source schema, date range, row count, and an
explicit `synthetic: false` marker.

## Observed Dataset

The public pipeline uses:

- [Austin Water Residential Water Consumption](https://catalog.data.gov/dataset/austin-water-residential-water-consumption)
- [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- [U.S. Drought Monitor REST Services](https://droughtmonitor.unl.edu/DmData/DataDownload/WebServiceInfo.aspx)

Austin records are monthly and grouped by ZIP code and customer class.
AquaOps aggregates customer classes into monthly ZIP-code demand, converts
gallons to liters, and joins temperature, precipitation, evapotranspiration,
sunshine, wind, heat-pressure, dry-day, and Travis County drought indicators.

```powershell
aquaops-ingest-public
aquaops-train --config configs/public.yaml
```

If the City of Austin portal is unavailable, ingestion exits with a clear
error. It does not generate replacement observations.

## MLOps Workflow

```mermaid
flowchart LR
    Sources["Observed or synthetic data"] --> Validation
    Validation --> Features["Leakage-safe lag and rolling features"]
    Features --> Training["Log-target tree ensemble rolling backtest"]
    Training --> MLflow
    Training --> Baselines["Lag-1, lag-12, rolling-12 baselines"]
    Baselines --> Gate["Quality and baseline gate"]
    Training --> Gate
    Gate --> Registry["Candidate/champion promotion"]
    Registry --> API["FastAPI inference"]
    Registry --> Dashboard["Streamlit monitoring"]
    Sources --> Drift["PSI drift monitoring"]
    Drift --> Retraining["Conditional retraining"]
```

## Capabilities

- Rolling-origin temporal backtesting
- Stable-zone cohort filtering for observed data
- Per-zone lag, shifted rolling, expanding, and seasonal features
- Configurable log-target LightGBM and Extra Trees training
- MAE, RMSE, sMAPE, and WAPE evaluation
- Lag-1, seasonal lag-12, and rolling-12 baseline comparison
- MLflow experiment tracking
- Candidate/champion promotion gated on quality and baseline wins
- DVC data and pipeline reproducibility
- PSI-based drift detection
- Conditional and scheduled retraining
- FastAPI prediction and model metadata endpoints
- Streamlit demand, model, drift, and promotion dashboard
- Dockerized API and dashboard
- GitHub Actions tests, image builds, and manual observed-data training

## Observed-Data Results

The current Austin evaluation uses four rolling-origin windows of six months
each. The stable cohort requires at least 120 monthly observations, activity in
the latest source month, and mean demand above one million liters. This selects
44 of 49 ZIP-code zones across January 2012 through October 2025.

| Model | MAE (liters) | RMSE (liters) | sMAPE | WAPE |
|---|---:|---:|---:|---:|
| Extra Trees | 17,772,561 | 48,549,497 | **11.84%** | **9.46%** |
| Lag-1 persistence | 22,007,883 | 50,849,861 | 13.60% | 11.71% |
| Seasonal lag-12 | 22,753,495 | 53,750,073 | 15.27% | 12.11% |
| Rolling mean-12 | 28,863,314 | 50,565,195 | 17.98% | 15.36% |

The candidate beat the best baseline in three of four windows and passed the
promotion gate. The latest window remains difficult at 25.53% sMAPE; this is
reported explicitly rather than hidden by the aggregate score. See
[`docs/observed-evaluation.md`](docs/observed-evaluation.md) for the fold-level
results.

## Neural Network Comparison (PyTorch)

A PyTorch feed-forward network (`src/aquaops/models/torch_mlp.py`) runs through the
same pipeline, rolling-origin backtest and quality gate as the tree model, so all
models are compared on identical features, folds and metrics.

| Model (same 4 x 6-month backtest) | sMAPE | WAPE |
|---|---:|---:|
| **Extra Trees (champion)** | **11.84%** | **9.46%** |
| Naive lag-1 baseline | 13.60% | 11.71% |
| PyTorch MLP (64-32, dropout, AdamW, early stopping) | 14.41% | 11.92% |

- The first MLP run scored 49% sMAPE. Two scaling fixes brought it to 14.4%:
  log-transforming demand features that differ ~1000x between zones, and
  standardising the log-demand target so the optimiser could reach it.
- It still did not beat the naive baseline or Extra Trees on 7,271 monthly rows,
  so the quality gate kept the tree model. On small tabular data like this,
  tree ensembles are the stronger choice.
- Reproduce: `pip install torch --index-url https://download.pytorch.org/whl/cpu`,
  then `python -m aquaops.pipelines.training --config configs/public_torch.yaml`
  (writes to `models/public_torch/`, never to the champion).

## Local Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,dashboard,mlops]"
```

## Deterministic Pipeline

```powershell
dvc repro
dvc status
```

This path uses generated data so CI is reproducible and independent of
third-party uptime.

## Verification

```powershell
ruff check src tests dashboard
ruff format --check src tests dashboard
pytest
docker compose build
```

## Run Services

```powershell
docker compose up
```

- API documentation: `http://localhost:8000/docs`
- Monitoring dashboard: `http://localhost:8501`
- MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Repository Layout

```text
configs/        Synthetic and observed-data configurations
dashboard/      Streamlit monitoring application
data/           DVC-managed/generated data, excluded from Git
models/         Candidate and champion artifacts, excluded from Git
reports/        Drift and retraining outputs
src/aquaops/    Ingestion, validation, features, models, API and pipelines
tests/          Unit and integration tests
```

## Limitations

- Observed Austin demand is monthly, not hourly.
- ZIP-code aggregates are operational zones, not individual households.
- Synthetic data is used for CI only and is clearly identified.
- Public ingestion depends on external source availability.
- The model lost to the best baseline in one of four backtest windows.
- Leakage-safe Census ACS features were tested but rejected because aggregate
  sMAPE worsened from 11.84% to 11.98%.

## License

MIT. Source datasets retain their original terms and attribution.
