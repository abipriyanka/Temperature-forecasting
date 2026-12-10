"""Chronological model selection and independent interval calibration."""
import numpy as np
import pandas as pd

from .models import forecast


def split_origins(n, tuning_folds=5, calibration_folds=4, holdout_folds=2):
    first = n - 12 * (tuning_folds + calibration_folds + holdout_folds)
    if first < 60:
        raise ValueError('Not enough months: need at least 60 months before the first origin.')
    origins = list(range(first, n, 12))
    return {'tuning': origins[:tuning_folds],
            'calibration': origins[tuning_folds:tuning_folds + calibration_folds],
            'holdout': origins[-holdout_folds:]}


def evaluate(y, origins, candidates, stage):
    frames, logs = [], []
    for candidate in candidates:
        for i in origins:
            train, actual = y.iloc[:i], y.iloc[i:i + 12]
            log = {'stage': stage, 'candidate': candidate.name, 'origin': train.index[-1]}
            try:
                pred, _, warning = forecast(train, len(actual), candidate)
                if not pred.index.equals(actual.index):
                    raise ValueError('Dates do not align.')
                # Scale only on observed pairs from the training period.
                scale = train.diff(12).abs().mean()
                frame = pd.DataFrame({'date': actual.index, 'origin': train.index[-1],
                                      'stage': stage, 'candidate': candidate.name, 'family': candidate.family,
                                      'horizon': np.arange(1, len(actual) + 1),
                                      'actual_c': actual.to_numpy(), 'forecast_c': pred.to_numpy(),
                                      'mase_scale': scale})
                frames.append(frame)
                logs.append({**log, 'status': 'ok', 'detail': warning})
            except (ValueError, RuntimeError, np.linalg.LinAlgError, FloatingPointError) as exc:
                logs.append({**log, 'status': 'failed', 'detail': str(exc)})
    if not frames:
        raise RuntimeError(f'All models failed in {stage}.')
    return pd.concat(frames, ignore_index=True), pd.DataFrame(logs)


def metrics(rows, keys):
    scored = rows.dropna(subset=['actual_c']).copy()
    error = scored.actual_c - scored.forecast_c
    scored['abs_error'] = error.abs()
    scored['sq_error'] = error ** 2
    scored['scaled_error'] = error.abs() / scored.mase_scale.where(scored.mase_scale > 0)
    if 'lower_c' in scored:
        scored['covered'] = np.where(scored.lower_c.notna(),
                                    scored.actual_c.between(scored.lower_c, scored.upper_c), np.nan)
        scored['width'] = scored.upper_c - scored.lower_c
    else:
        scored['covered'] = np.nan
        scored['width'] = np.nan
    out = scored.groupby(keys, as_index=False).agg(MAE=('abs_error', 'mean'), MSE=('sq_error', 'mean'),
                  MASE=('scaled_error', 'mean'), bias=('actual_c', 'size'), n=('actual_c', 'size'),
                  coverage=('covered', 'mean'), mean_interval_width=('width', 'mean'))
    # Positive bias means predictions are too warm on average.
    scored['error'] = -error
    out = out.drop(columns='bias').merge(scored.groupby(keys, as_index=False).error.mean().rename(columns={'error':'bias'}), on=keys)
    out['RMSE'] = np.sqrt(out.pop('MSE'))
    return out.sort_values('MAE').reset_index(drop=True)


def complete_candidates(logs, origins):
    ok = logs[logs.status == 'ok'].groupby('candidate').origin.nunique()
    return set(ok[ok == len(origins)].index)


def calibrate(rows, alpha=.10):
    """Empirical symmetric intervals, pooled across horizons to reduce noise."""
    errors = (rows.actual_c - rows.forecast_c).abs().dropna().to_numpy()
    if len(errors) < 20:
        raise ValueError('At least 20 observed calibration errors are required.')
    # Conservative finite-sample quantile; serial dependence means no formal guarantee.
    rank = min(len(errors), int(np.ceil((len(errors) + 1) * (1 - alpha))))
    return float(np.sort(errors)[rank - 1])


def attach_intervals(rows, radius):
    result = rows.copy()
    result['lower_c'] = result.forecast_c - radius
    result['upper_c'] = result.forecast_c + radius
    return result
