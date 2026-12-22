# Observed Austin Evaluation

## Protocol

- Source: City of Austin residential water consumption joined with Open-Meteo.
- External context: Open-Meteo heat, evapotranspiration, sunshine, wind, and
  dry-day indicators plus weekly Travis County U.S. Drought Monitor coverage.
- Unit of analysis: monthly demand in liters by ZIP code.
- Cohort: zones with at least 120 observations, presence in the latest source
  month, positive observations, and mean demand of at least 1,000,000 liters.
  The rule selects 45 of 49 zones and 7,392 source rows.
- Validation: four rolling-origin windows, each covering six months.
- Model: Extra Trees trained on `log1p(demand_liters)`.
- Baselines: previous month, same month in the previous year, and trailing
  12-month mean.
- Promotion: aggregate sMAPE no higher than 25%, at least 0.25 percentage
  points better than the best baseline, and wins in at least three windows.

## Aggregate Results

| Model | MAE (liters) | RMSE (liters) | sMAPE | WAPE |
|---|---:|---:|---:|---:|
| Extra Trees | 11,230,330 | 18,272,421 | 7.06% | 5.88% |
| Lag-1 persistence | 15,827,291 | 25,273,741 | 9.03% | 8.28% |
| Seasonal lag-12 | 15,755,075 | 27,666,762 | 10.51% | 8.25% |
| Rolling mean-12 | 23,214,710 | 34,525,845 | 13.48% | 12.15% |

## Fold Results

| Window | Model sMAPE | Best baseline sMAPE | Model won |
|---:|---:|---:|:---:|
| 1 | 6.59% | 8.02% | Yes |
| 2 | 7.01% | 7.57% | Yes |
| 3 | 8.67% | 9.12% | Yes |
| 4 | 5.95% | 8.46% | Yes |

## Correction: a partly published month

The first evaluation scored 11.84% sMAPE, with 25.53% in the last window. The
cause was the data: October 2025 held 2.46 billion liters against 10.61 billion a
year earlier, and 30 of 45 zones reported under 30% of their previous October.
The source had not finished publishing it. `drop_partial_months` now removes a
trailing month when the typical zone reports under half of its demand from a year
earlier.

## Model Selection

These comparisons were run before the partial month was removed, so their scores
are comparable with each other but not with the table above.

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
