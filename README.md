# AquaOps

Production-style MLOps platform for multi-zone urban water-demand forecasting,
controlled model promotion, drift monitoring, and containerized inference.

**Live on Azure:** [dashboard](https://aquaops-dashboard.wittyfield-8b01272e.centralindia.azurecontainerapps.io) |
[API docs](https://aquaops-api.wittyfield-8b01272e.centralindia.azurecontainerapps.io/docs)
(both sleep when idle, so the first visit can be slow)

**Result:** 7.06% sMAPE across 45 zones, against 9.03% for the best baseline,
which it beat in all four backtest windows.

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
- Conditional retraining when drift is detected
- FastAPI prediction and model metadata endpoints
- Streamlit demand, model, drift, and promotion dashboard
- Dockerized API and dashboard, deployed to Azure Container Apps with Terraform
- GitHub Actions tests, image builds, and manual observed-data training

## Observed-Data Results

The current Austin evaluation uses four rolling-origin windows of six months
each. The stable cohort requires at least 120 monthly observations, activity in
the latest source month, and mean demand above one million liters. This selects
45 of 49 ZIP-code zones across January 2012 through September 2025.

| Model | MAE (liters) | RMSE (liters) | sMAPE | WAPE |
|---|---:|---:|---:|---:|
| Extra Trees | 11,230,330 | 18,272,421 | **7.06%** | **5.88%** |
| Lag-1 persistence | 15,827,291 | 25,273,741 | 9.03% | 8.28% |
| Seasonal lag-12 | 15,755,075 | 27,666,762 | 10.51% | 8.25% |
| Rolling mean-12 | 23,214,710 | 34,525,845 | 13.48% | 12.15% |

The candidate beat the best baseline in all four windows and passed the
promotion gate. Earlier versions of this page reported 11.84% sMAPE: the source
had only partly published October 2025, and that month was scored as if it were
complete. Partly published months are now dropped during ingestion. See
[`docs/observed-evaluation.md`](docs/observed-evaluation.md) for the fold-level
results.

## Neural Network Comparison (PyTorch)

A PyTorch feed-forward network (`src/aquaops/models/torch_mlp.py`) runs through the
same pipeline, rolling-origin backtest and quality gate as the tree model, so all
models are compared on identical features, folds and metrics.

| Model (same 4 x 6-month backtest) | sMAPE | WAPE |
|---|---:|---:|
| **Extra Trees (champion)** | **7.06%** | **5.88%** |
| Naive lag-1 baseline | 9.03% | 8.28% |
| PyTorch MLP (64-32, dropout, AdamW, early stopping) | 10.12% | 8.49% |

- The first MLP run scored 49% sMAPE. Two scaling fixes brought it to 14.4% on
  the original data, and 10.1% once the partial month was removed:
  log-transforming demand features that differ ~1000x between zones, and
  standardising the log-demand target so the optimiser could reach it.
- It still did not beat the naive baseline or Extra Trees on 7,392 monthly rows,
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

## Azure Deployment

`azure/main.tf` creates a container registry, a managed identity that pulls the
images without a password, a Log Analytics workspace with a daily limit, and two
Container Apps. Each app runs zero copies when idle and never more than one.

`Dockerfile.azure` packs the trained model and data into the images, because the
cloud has no local folders to mount. `POST /predict` takes a zone's monthly
history and the month's weather, and the server builds the features with the same
code that training uses.

## Repository Layout

```text
azure/          Terraform for the Azure deployment
configs/        Synthetic and observed-data configurations
dashboard/      Streamlit monitoring application
data/           DVC-managed/generated data, excluded from Git
models/         Candidate and champion artifacts, excluded from Git
reports/        Drift and retraining outputs
src/aquaops/    Ingestion, validation, features, models, API and pipelines
tests/          Unit and integration tests
```

## Limitations

- Retraining does not run on a schedule at present. A monthly job on Azure is planned.
- The Azure deployment runs on a free trial, so the live links may stop working.
- Observed Austin demand is monthly, not hourly.
- ZIP-code aggregates are operational zones, not individual households.
- Synthetic data is used for CI only and is clearly identified.
- Public ingestion depends on external source availability.
- Leakage-safe Census ACS features were tested but rejected because aggregate
  sMAPE worsened from 11.84% to 11.98% (measured before the partial month was removed).

## License

MIT. Source datasets retain their original terms and attribution.
