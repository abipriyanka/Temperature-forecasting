# Chennai temperature forecasting

A comparative time series study of monthly mean temperature in Chennai, India, based on the original 1990–2022 daily-temperature project. The main question is whether more complex statistical or machine-learning forecasts can improve on simple seasonal benchmarks over a 12-month horizon.

This revision fixes an important preprocessing error in the original study: selecting month-end readings with `asfreq` is not equivalent to averaging daily temperatures over a month. It also separates model selection, uncertainty calibration and final testing.

## Results at a glance

The complete analysis was run on the original supplied CSV: 11,894 daily records, of which 11,867 contain average temperature, covering January 1990 to July 2022. All 391 study months passed the 80% coverage threshold. July 2022 is partial (25 of 31 days).

SARIMA (1,1,1)(1,1,1,12) had the lowest tuning MAE of 0.437°C. Fifteen of the 16 candidate configurations completed all five tuning folds; one SARIMA configuration was excluded after a convergence failure.

![Validation mean absolute error](results/validation_mae.png)

| Independent holdout metric | SARIMA | Seasonal naïve |
|---|---:|---:|
| MAE (°C) | 0.799 | 0.896 |
| RMSE (°C) | 1.075 | 1.092 |
| Seasonal MASE | 1.170 | 1.308 |
| Mean bias (°C) | +0.661 | +0.691 |
| Empirical interval coverage | 66.7% | 70.8% |
| Mean interval width (°C) | 2.180 | 2.467 |

The selected model reduced holdout MAE by 10.8% versus seasonal naïve, but both models overestimated temperatures and the nominal 90% intervals undercovered substantially. The improvement is modest; forecast uncertainty is not reliably calibrated. All seven local unit tests passed.

![Training seasonal profile](results/seasonal_profile.png)

## Research design

- Aggregate daily `tavg` (°C) to monthly means. Flag months with less than 80% observed-day coverage; do not score those months as observed values.
- Explore training-only seasonal profiles, robust STL decomposition, ADF/KPSS tests and ACF/PACF of the level and actual differences.
- Compare 16 prespecified configurations across seasonal naïve, climatology, ETS, ARIMA, SARIMA, lagged ridge regression and gradient boosting. The two machine-learning families use calendar harmonics, lagged observations and trailing-window statistics, with recursive predictions for a fixed forecast origin.
- Select on pooled validation MAE over five expanding-window annual origins, each predicting 12 months. Use four later origins to calibrate empirical intervals; reserve the final two origins for testing the selected model against seasonal naïve. The second holdout origin can use newly available observations from the first year, not its future observations.
- Report MAE, RMSE, seasonal MASE, bias, interval coverage and width, plus errors by forecast horizon. Finally refit the selected model on the available history for a 12-month forecast.

The actual timeline is:

| Phase | Dates | Purpose |
|---|---|---|
| Initial training | Jan 1990 – Jul 2011 | Exploratory diagnostics and first fit |
| Tuning | Aug 2011 – Jul 2016 | Compare candidate settings |
| Calibration | Aug 2016 – Jul 2020 | Estimate interval radius |
| Holdout | Aug 2020 – Jul 2022 | Evaluate locked model and baseline |

Each fold forecasts 12 months from its origin. Exact dates are in [run metadata](results/run_metadata.json).

## Repository structure

```text
chennai-temperature-forecasting-advanced/
├── README.md
├── requirements.txt
├── .gitignore
├── .github/workflows/tests.yml
├── data/README.md
├── docs/METHODOLOGY.md
├── docs/RESULTS.md
├── temperature_forecasting/
│   ├── __init__.py
│   ├── data.py
│   ├── models.py
│   ├── evaluation.py
│   ├── run.py
│   └── demo.py
├── tests/test_forecasting.py
└── results/                  # verified summary metrics and plots
```

## Getting started

Python 3.11 or 3.12 is recommended. Open a terminal in the repository root.

```bash
python -m venv .venv
```

Activate on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS/Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Place the original `Chennai_1990_2022_Madras.csv` in `data/`. The input must contain `time` and `tavg` columns; dates may use DD-MM-YYYY or ISO YYYY-MM-DD. See [data notes](data/README.md) for provenance requirements. Run:

```bash
python -m temperature_forecasting.run --data data/Chennai_1990_2022_Madras.csv --output outputs/chennai --data-label "Original Chennai dataset"
```

The default run compares all 16 configurations. Add `--quick` for a smaller seven-model run. The model is selected independently in each run; quick-mode results should not be represented as a full comparison. To change the coverage threshold, use `--coverage 0.9` (choose before examining model results).

### Reproduce a smoke test without the dataset

```bash
python -m temperature_forecasting.demo --output data/synthetic.csv
python -m temperature_forecasting.run --data data/synthetic.csv --output outputs/synthetic --quick --data-label "SYNTHETIC - NOT CHENNAI OBSERVATIONS"
python -m unittest discover -s tests -v
```

Synthetic observations are for software verification only, not evidence about Chennai.

## Outputs

Published summary tables and plots are in `results/`. Raw source data and observation-level outputs are not included because the redistribution licence is unverified. The full run generates all of the following locally.

| File | Contents |
|---|---|
| `monthly_quality.csv` | Observed days, calendar days, coverage and eligible months |
| `history.png`, `seasonal_profile.png`, `stl.png` | Initial-training exploratory plots |
| `stationarity.csv`, `acf_pacf_*.png` | Unit-root/stationarity diagnostics and dependence plots |
| `tuning_metrics.csv`, `tuning_predictions.csv` | Candidate ranking and validation forecasts |
| `fit_log.csv` | Warnings and failed model fits |
| `calibration_predictions.csv` | Predictions used to calibrate intervals |
| `holdout_metrics.csv`, `holdout_by_horizon.csv` | Independent rolling-origin test results |
| `holdout_forecasts.png`, `holdout_predictions.csv` | Actuals, predictions and intervals |
| `future_forecast.csv` | Twelve monthly point and interval forecasts after the final observed study month |
| `residual_ljung_box.csv`, `residual_acf.png` | Residual checks when the final fitted model exposes residuals |
| `run_metadata.json` | Data fingerprint, exact dates, selected model and calibration radius |

## Findings and limitations

The original exploratory report described a pronounced annual cycle, with average temperatures highest in May and lowest in January. These are historical descriptive observations, not new model results. A non-seasonal ARIMA forecast flattened across the original test period, while the seasonal model captured recurring fluctuations. The revised analysis confirms that seasonal SARIMA modestly outperforms the seasonal naïve benchmark on the held-out period.

Monthly means are not daily extremes, and an estimated interval is not a weather warning. The analysis is univariate, so it does not account directly for monsoon conditions, humidity, urbanisation or climate drivers. A short holdout limits precision in the estimated error and coverage. Calibrated intervals pool absolute errors across horizons and depend on historical error stability; temporal dependence prevents a distribution-free coverage guarantee. A more complex model is not necessarily better than climatology.

See [methodology](docs/METHODOLOGY.md) and [empirical results](docs/RESULTS.md).

## References

- Hyndman, R.J. and Athanasopoulos, G. *Forecasting: Principles and Practice*, 3rd ed. [OTexts](https://otexts.com/fpp3/).
- Cleveland et al. (1990). STL: A Seasonal-Trend Decomposition Procedure Based on Loess. *Journal of Official Statistics*, 6(1), 3–73.
- Hyndman and Koehler (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting*, 22(4), 679–688. [DOI](https://doi.org/10.1016/j.ijforecast.2006.03.001).

Original project by Abi Priyanka. Dataset attribution and redistribution permissions must be confirmed before publication of raw data.
