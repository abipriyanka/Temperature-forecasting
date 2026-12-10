"""Read daily observations and build an auditable monthly series."""
from pathlib import Path

import numpy as np
import pandas as pd


def load_monthly(path: Path, min_coverage: float = 0.80):
    if not 0 < min_coverage <= 1:
        raise ValueError('Coverage must be between 0 and 1.')
    raw = pd.read_csv(path, usecols=['time', 'tavg'])
    dates = raw.time.astype(str).str.strip()
    iso = dates.str.fullmatch(r'\d{4}-\d{2}-\d{2}')
    parsed = pd.to_datetime(dates.where(iso), format='%Y-%m-%d', errors='coerce')
    parsed = parsed.fillna(pd.to_datetime(dates.where(~iso), format='%d-%m-%Y', errors='coerce'))
    if parsed.isna().any() or parsed.duplicated().any():
        raise ValueError('Invalid or duplicate dates. Check the source file first.')
    temp = pd.to_numeric(raw.tavg, errors='coerce')
    if (raw.tavg.notna() & temp.isna()).any() or not np.isfinite(temp.dropna()).all():
        raise ValueError('Non-numeric or infinite temperature values.')
    daily = pd.Series(temp.to_numpy(), index=parsed, name='tavg').sort_index()
    if daily.empty:
        raise ValueError('The input file is empty.')

    # asfreq would only pick a single day. Resample averages all observed days.
    grouped = daily.resample('MS')
    audit = pd.DataFrame({'mean_c': grouped.mean(), 'observed_days': grouped.count(),
                          'source_rows': grouped.size()})
    audit['calendar_days'] = audit.index.days_in_month
    audit['coverage'] = audit.observed_days / audit.calendar_days
    audit['eligible'] = audit.coverage >= min_coverage
    eligible = audit.index[audit.eligible]
    if not len(eligible):
        raise ValueError('No months meet the coverage threshold.')
    # Partial boundary months are excluded; interior gaps remain visible for scoring.
    monthly = audit.loc[eligible[0]:eligible[-1], 'mean_c'].where(audit.eligible).asfreq('MS')
    audit['in_study'] = audit.index.isin(monthly.index)
    return monthly.rename('temperature_c'), audit


def fill_training(train: pd.Series) -> pd.Series:
    """Fill gaps using only earlier observations, never future values."""
    filled = train.copy()
    for i in np.flatnonzero(train.isna().to_numpy()):
        history = train.iloc[:i].dropna()
        same_month = history[history.index.month == train.index[i].month]
        # Prefer past observations from the same calendar month.
        if history.empty:
            raise ValueError('Cannot fill a leading gap without prior observations.')
        filled.iloc[i] = same_month.mean() if not same_month.empty else history.mean()
    return filled
