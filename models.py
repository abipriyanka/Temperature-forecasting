"""Forecast candidates with a common interface."""
from dataclasses import dataclass
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX

from .data import fill_training


@dataclass(frozen=True)
class Candidate:
    name: str
    family: str
    order: tuple = ()
    seasonal: tuple = ()
    option: object = None


CANDIDATES = (
    Candidate('seasonal_naive', 'Seasonal naive'),
    Candidate('climatology_all', 'Climatology'),
    Candidate('climatology_5y', 'Climatology', option=60),
    Candidate('ets_seasonal', 'ETS'),
    Candidate('ets_damped', 'ETS', option=True),
    Candidate('arima_100', 'ARIMA', (1, 0, 0)),
    Candidate('arima_111', 'ARIMA', (1, 1, 1)),
    Candidate('arima_210', 'ARIMA', (2, 1, 0)),
    Candidate('sarima_100_100', 'SARIMA', (1, 0, 0), (1, 0, 0, 12)),
    Candidate('sarima_100_011', 'SARIMA', (1, 0, 0), (0, 1, 1, 12)),
    Candidate('sarima_011_011', 'SARIMA', (0, 1, 1), (0, 1, 1, 12)),
    Candidate('sarima_111_111', 'SARIMA', (1, 1, 1), (1, 1, 1, 12)),
    Candidate('ridge_1', 'Lagged ridge', option=1.0),
    Candidate('ridge_10', 'Lagged ridge', option=10.0),
    Candidate('gbr_shallow', 'Gradient boosting', option=2),
    Candidate('gbr_deeper', 'Gradient boosting', option=3),
)


def future_index(train, horizon):
    return pd.date_range(train.index[-1] + pd.offsets.MonthBegin(), periods=horizon, freq='MS')


def features(history, month):
    """Features for a single target month; history ends before that month."""
    h = np.asarray(history)
    angle = 2 * np.pi * (month - 1) / 12
    return [np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle),
            *[h[-lag] for lag in (1, 2, 3, 6, 12, 13, 24)],
            h[-3:].mean(), h[-12:].mean(), h[-12:].std()]


def recursive_ml(train, idx, candidate):
    values = train.to_numpy()
    x = [features(values[:i], train.index[i].month) for i in range(24, len(train))]
    if candidate.family == 'Lagged ridge':
        model = make_pipeline(StandardScaler(), Ridge(alpha=candidate.option))
    else:
        model = GradientBoostingRegressor(n_estimators=100, learning_rate=.04,
                                          max_depth=candidate.option, min_samples_leaf=8,
                                          random_state=42, loss='huber')
    model.fit(x, values[24:])
    history = list(values)
    predictions = []
    # After the first step, use predicted values rather than the withheld actuals.
    for date in idx:
        pred = float(model.predict([features(history, date.month)])[0])
        history.append(pred)
        predictions.append(pred)
    return predictions


def forecast(train, horizon, candidate):
    observed = train.dropna()
    train = fill_training(train)
    idx = future_index(train, horizon)
    fit = None
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        family = candidate.family
        if family == 'Seasonal naive':
            values = np.resize(train.iloc[-12:].to_numpy(), horizon)
        elif family == 'Climatology':
            # Exclude imputed values from calendar averages.
            sample = observed.loc[train.index[-candidate.option]:] if candidate.option else observed
            values = sample.groupby(sample.index.month).mean().reindex(idx.month).to_numpy()
        elif family == 'ETS':
            fit = ExponentialSmoothing(train, trend='add' if candidate.option else None,
                                       damped_trend=bool(candidate.option), seasonal='add',
                                       seasonal_periods=12).fit()
            if not fit.mle_retvals.get('success', True):
                raise RuntimeError('ETS optimisation did not converge.')
            values = fit.forecast(horizon)
        elif family in ('ARIMA', 'SARIMA'):
            if family == 'ARIMA':
                fit = ARIMA(train, order=candidate.order).fit(method_kwargs={'maxiter': 150})
            else:
                fit = SARIMAX(train, order=candidate.order, seasonal_order=candidate.seasonal,
                              trend='c' if candidate.order[1] == candidate.seasonal[1] == 0 else None).fit(disp=False, maxiter=150)
            if not fit.mle_retvals.get('converged', True):
                raise RuntimeError('Likelihood optimisation did not converge.')
            values = fit.get_forecast(horizon).predicted_mean
        elif family in ('Lagged ridge', 'Gradient boosting'):
            values = recursive_ml(train, idx, candidate)
        else:
            raise ValueError(f'Unknown model family: {family}')
    result = pd.Series(np.asarray(values, dtype=float), index=idx, name='forecast_c')
    if len(result) != horizon or not np.isfinite(result).all():
        raise RuntimeError('Forecast contains invalid values.')
    return result, fit, '; '.join(dict.fromkeys(str(w.message) for w in caught))
