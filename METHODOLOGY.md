# Methodology and modelling decisions

## Observation and target

The target is the mean of observed daily average temperatures in a calendar month, measured in Celsius. Duplicate or invalid dates cause an explicit error. The loader checks data completeness against the number of calendar days (including leap days). Low-coverage boundary months are removed; low-coverage interior months are kept as missing so the monthly time axis remains regular. A month passing the threshold can still be biased if missing days are systematically hotter or colder.

Training gaps are filled using preceding observed values for the same calendar month where available, otherwise the previous observed mean. No validation target is imputed for scoring. The climatological baseline uses observed data only. The statistical and lag-based models fit on the filled training series, so substantial imputation may distort their estimates. The default 80% coverage threshold is a design assumption, not a meteorological standard.

## Diagnostics

ADF tests a unit-root null; KPSS tests a level-stationary null under its default specification. Rejection of one does not automatically prove the opposite model or establish the absence of seasonal roots. Tests are descriptive and may disagree. We use STL with period 12 and additive seasonal structure, which is appropriate for Celsius (an interval scale). ACF/PACF use actual first and seasonal differences, not truncated observations. Diagnostic plots are based on the initial training window only.

## Candidates

| Family | Prespecified candidates |
|---|---|
| Seasonal naïve | Repeat the previous 12 monthly values |
| Climatology | All-history and trailing five-year calendar-month means |
| ETS | Additive seasonal level; additive damped trend with additive seasonality |
| ARIMA | (1,0,0), (1,1,1), (2,1,0) |
| SARIMA | (1,0,0)(1,0,0,12); (1,0,0)(0,1,1,12); (0,1,1)(0,1,1,12); (1,1,1)(1,1,1,12) |
| Ridge | Regularisation alpha 1 or 10; standardized features |
| Gradient boosting | Maximum depth 2 or 3; Huber loss, fixed seed |

Features are sine/cosine calendar harmonics, lags 1, 2, 3, 6, 12, 13 and 24, trailing 3/12-month means and 12-month standard deviation. The current target is excluded from its features. At inference, multi-step lag features use the model's prior predictions when observed values are not yet available. The candidate grid is modest to limit overfitting and runtime, not an exhaustive order search. Nonconvergent statistical fits are excluded rather than silently accepted.

## Validation and model selection

The last 132 study months are split into five annual tuning blocks, four calibration blocks and two holdout blocks. Each block starts with an expanding training window of observations available before the origin. There must be at least 60 initial months. Every tuning candidate must successfully complete every tuning fold; missing observed targets are omitted consistently. The minimum pooled MAE selects one candidate. Its configuration is locked before calibration and holdout evaluation. Only that model and seasonal naïve are taken forward. Re-evaluating all candidates on holdout to choose a new winner would compromise the test.

## Metrics

Let e = forecast minus actual. MAE is mean absolute error, RMSE is square root of mean squared error, and bias is mean signed error (positive = too warm). Seasonal MASE divides each absolute error by the mean absolute 12-month difference among observed training pairs at that origin. A value below 1 indicates improvement relative to the training seasonal-naïve error scale; direct holdout baseline comparison is also reported. If the scale is zero or unavailable, MASE is undefined for that fold. All point error measures except MASE are in Celsius. MAPE is omitted because Celsius has an arbitrary zero.

Intervals use the conservative empirical 90th percentile of pooled absolute errors on the separate calibration blocks, with rank ceil((n+1)*0.9) capped at n. Each point forecast is expanded by that fixed radius in both directions. Report actual holdout coverage and average width. This is conformal-style calibration, not a claim of exact conformal validity for dependent time series; pooling also obscures horizon-specific uncertainty. Four blocks yield at most 48 calibration errors.

Residual checks at seasonal lags 12 and 24 are descriptive; the reported Ljung–Box p-values are unadjusted for estimated model parameters. Initial residuals are omitted to reduce initialization effects, and the diagnostics are calculated on the filled training series. A lack of significance does not prove independent residuals.

## Reproducibility

The run records the input SHA-256, selected configuration, coverage threshold and forecast origins. No external predictors or future weather observations are used. Dependencies are pinned to the locally tested versions. The demonstration generator uses a fixed seed and fictional data. The full run against the supplied CSV was completed; see [results](RESULTS.md).
