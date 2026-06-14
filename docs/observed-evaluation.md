# Observed Austin Evaluation

## Protocol

- Source: City of Austin residential water consumption joined with Open-Meteo.
- External context: Open-Meteo heat, evapotranspiration, sunshine, wind, and
  dry-day indicators plus weekly Travis County U.S. Drought Monitor coverage.
- Unit of analysis: monthly demand in liters by ZIP code.
- Cohort: zones with at least 120 observations, presence in the latest source
  month, positive observations, and mean demand of at least 1,000,000 liters.
  The rule selects 44 of 49 zones and 7,271 source rows.
- Validation: four rolling-origin windows, each covering six months.
- Model: Extra Trees trained on `log1p(demand_liters)`.
- Baselines: previous month, same month in the previous year, and trailing
  12-month mean.
- Promotion: aggregate sMAPE no higher than 25%, at least 0.25 percentage
  points better than the best baseline, and wins in at least three windows.

## Aggregate Results

| Model | MAE (liters) | RMSE (liters) | sMAPE | WAPE |
|---|---:|---:|---:|---:|
| Extra Trees | 17,772,561 | 48,549,497 | 11.84% | 9.46% |
| Lag-1 persistence | 22,007,883 | 50,849,861 | 13.60% | 11.71% |
| Seasonal lag-12 | 22,753,495 | 53,750,073 | 15.27% | 12.11% |
| Rolling mean-12 | 28,863,314 | 50,565,195 | 17.98% | 15.36% |

## Fold Results

| Window | Model sMAPE | Best baseline sMAPE | Model won |
|---:|---:|---:|:---:|
| 1 | 5.40% | 7.09% | Yes |
| 2 | 7.83% | 6.79% | No |
| 3 | 8.60% | 11.63% | Yes |
| 4 | 25.53% | 26.46% | Yes |

The model passed the promotion rule, but the fourth window shows substantial
error. Weather and lag features do not fully explain abrupt ZIP-level demand
changes, and the public dataset does not expose household counts, restrictions,
tariff changes, or infrastructure events that could explain those shifts.

## Model Selection

The same four backtest windows were used to compare model families. The
previous LightGBM candidate scored 12.60% sMAPE. Extra Trees scored 11.98% and
was selected. CatBoost scored 12.56% in an exploratory run and was rejected
because it was slower and did not improve the primary metric. Residual-target
boosting also failed to beat Extra Trees.

Richer climate variables reduced Extra Trees to 11.93% sMAPE. Adding official
weekly drought coverage reduced it further to 11.84%, while MAE and WAPE also
improved. RMSE increased slightly, so the external-data gain is useful but
modest rather than universal across every metric.

An additional leakage-safe Census ACS experiment used population, housing
units, occupied housing, median household income, and vacancy rate with a
two-year publication lag. It scored 11.98% sMAPE, 9.58% WAPE, and 17.997
million liters MAE. Because every primary aggregate metric was worse than the
climate-and-drought champion, the promotion gate rejected it and Census
features remain an optional research path rather than part of the champion.
