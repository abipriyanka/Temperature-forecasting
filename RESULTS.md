# Empirical results

## Data quality

The full pipeline ran on 11,894 supplied daily rows (1 January 1990–25 July 2022). There were 27 missing daily mean temperatures. All 391 calendar months met the 80% coverage rule; no monthly imputation was needed. July 2022 had only 25/31 observed days and may not represent its full-month mean.

## Model selection

Five expanding-window validation folds (August 2011–July 2016) provided 60 scored months per eligible model. Fifteen configurations completed every fold. SARIMA (1,0,0)(1,0,0,12) failed to converge at the July 2014 origin and was excluded. SARIMA (1,1,1)(1,1,1,12) won on pooled MAE (0.43746°C); additive seasonal ETS and ridge with alpha 10 were close (0.46210 and 0.46247°C). Nonseasonal ARIMA was substantially less accurate. See the [full ranking](../results/tuning_metrics.csv).

## Holdout performance

August 2020–July 2022: two annual origins, 24 observed targets per model.

| Metric | SARIMA | Seasonal naïve |
|---|---:|---:|
| MAE (°C) | 0.7991 | 0.8961 |
| RMSE (°C) | 1.0751 | 1.0917 |
| MASE | 1.1696 | 1.3080 |
| Bias (°C) | +0.6606 | +0.6908 |
| Coverage | 66.7% | 70.8% |
| Mean interval width (°C) | 2.1799 | 2.4667 |

SARIMA reduced MAE by 10.8% and RMSE by 1.5% compared with seasonal naïve. Both had MASE greater than one and positive bias. The nominal 90% intervals covered only 16 of 24 months for SARIMA and 17 of 24 for seasonal naïve. These results argue for caution rather than a claim of reliable uncertainty quantification. The sample is small; no statistical significance of the improvement is claimed.

## Diagnostics and limitations

The initial-window level ADF p-value was 0.00768; the KPSS p-value was above the tabulated upper bound of 0.10. These provide evidence against a conventional unit root, not proof of seasonal stationarity. See [stationarity results](../results/stationarity.csv) and [residual checks](../results/residual_ljung_box.csv).

The final model was refitted on the entire study history and forecast August 2022–July 2023. This is an unverified historical forecast, not current weather information. All seven unit tests passed. Exact source provenance and redistribution rights remain unverified; the public package includes aggregate results rather than raw data or observation-level forecasts. Run the pipeline locally to recreate the detailed outputs.
