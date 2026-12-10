"""Run the forecasting study with a local daily temperature CSV."""
import argparse
import hashlib
import json
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.stats.diagnostic import acorr_ljungbox
from .data import load_monthly, fill_training
from .models import CANDIDATES, forecast
from .evaluation import split_origins, evaluate, metrics, complete_candidates, calibrate, attach_intervals


def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches='tight')
    plt.close(fig)


def diagnostics(train, out):
    y = fill_training(train)
    fig, ax = plt.subplots(figsize=(10, 4))
    train.plot(ax=ax, label='Monthly mean', linewidth=.8)
    train.rolling(12).mean().plot(ax=ax, label='12-month mean')
    ax.set(ylabel='Temperature (°C)', xlabel='', title='Training history')
    ax.legend(); save(fig, out/'history.png')
    fig, ax = plt.subplots(figsize=(8, 4))
    train.groupby(train.index.month).mean().plot(ax=ax, marker='o')
    ax.set(title='Training seasonal profile', ylabel='Temperature (°C)', xlabel='Calendar month', xticks=range(1,13))
    save(fig, out/'seasonal_profile.png')
    fig = STL(y, period=12, robust=True).fit().plot()
    fig.set_size_inches(10, 7); save(fig, out/'stl.png')
    checks = []
    # ADF and KPSS have opposite null hypotheses. Neither directly tests seasonal unit roots.
    for name, s in [('level',y), ('first_difference',y.diff().dropna()), ('seasonal_difference',y.diff(12).dropna())]:
        for label, test in [('ADF',adfuller),('KPSS',kpss)]:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter('always')
                try:
                    r = test(s)
                    checks.append(dict(series=name,test=label,statistic=r[0],p_value=r[1],lags=r[2],note='; '.join(str(w.message) for w in caught)))
                except ValueError as exc:
                    checks.append(dict(series=name,test=label,note=str(exc)))
        fig, axes = plt.subplots(2,1,figsize=(9,6))
        lags = min(36,len(s)//2-1)
        plot_acf(s,lags=lags,ax=axes[0]); plot_pacf(s,lags=lags,ax=axes[1],method='ywm')
        fig.suptitle(name.replace('_',' ').title()); save(fig,out/f'acf_pacf_{name}.png')
    pd.DataFrame(checks).to_csv(out/'stationarity.csv',index=False)


def run(path, out, coverage=.8, quick=False, data_label='unverified input'):
    path, out = Path(path), Path(out)
    out.mkdir(parents=True,exist_ok=True)
    y,audit = load_monthly(path,coverage)
    audit.to_csv(out/'monthly_quality.csv',index_label='month')
    origins = split_origins(len(y))
    candidates = list(CANDIDATES)
    if quick:
        candidates = [c for c in candidates if c.name in ('seasonal_naive','climatology_all','ets_seasonal','arima_111','sarima_100_100','ridge_1','gbr_shallow')]
    diagnostics(y.iloc[:origins['tuning'][0]],out)
    tune,logs = evaluate(y,origins['tuning'],candidates,'tuning')
    logs.to_csv(out/'fit_log.csv',index=False)
    eligible = complete_candidates(logs,origins['tuning'])
    board = metrics(tune[tune.candidate.isin(eligible)],['candidate','family'])
    if board.empty:
        raise RuntimeError('No model completed every tuning fold.')
    board.to_csv(out/'tuning_metrics.csv',index=False)
    tune.to_csv(out/'tuning_predictions.csv',index=False)
    winner = board.iloc[0].candidate
    selected = next(c for c in candidates if c.name == winner)
    baseline = next(c for c in candidates if c.name == 'seasonal_naive')
    # Lock the winner before interval calibration and final testing.
    locked = list({c.name:c for c in [selected,baseline]}.values())
    cal,cl = evaluate(y,origins['calibration'],locked,'calibration')
    pd.concat([logs,cl]).to_csv(out/'fit_log.csv',index=False)
    if complete_candidates(cl,origins['calibration']) != {c.name for c in locked}:
        raise RuntimeError('A locked model failed calibration; see fit_log.csv.')
    radii = {c.name:calibrate(cal[cal.candidate==c.name]) for c in locked}
    test,tl = evaluate(y,origins['holdout'],locked,'holdout')
    pd.concat([logs,cl,tl]).to_csv(out/'fit_log.csv',index=False)
    if complete_candidates(tl,origins['holdout']) != {c.name for c in locked}:
        raise RuntimeError('A locked model failed holdout; see fit_log.csv.')
    test = pd.concat([attach_intervals(test[test.candidate==c.name],radii[c.name]) for c in locked],ignore_index=True)
    cal.to_csv(out/'calibration_predictions.csv',index=False)
    test.to_csv(out/'holdout_predictions.csv',index=False)
    metrics(test,['candidate','family']).to_csv(out/'holdout_metrics.csv',index=False)
    metrics(test,['candidate','horizon']).to_csv(out/'holdout_by_horizon.csv',index=False)
    chosen = test[test.candidate==winner].sort_values('date')
    fig,ax = plt.subplots(figsize=(10,4))
    ax.plot(chosen.date,chosen.actual_c,label='Observed',color='black')
    ax.plot(chosen.date,chosen.forecast_c,label=winner)
    ax.fill_between(chosen.date,chosen.lower_c,chosen.upper_c,alpha=.18,label='Calibrated interval')
    base = test[test.candidate=='seasonal_naive'].sort_values('date')
    ax.plot(base.date,base.forecast_c,linestyle='--',label='Seasonal naive')
    ax.set(title='Holdout: forecasts at annual origins',ylabel='Temperature (°C)'); ax.legend()
    save(fig,out/'holdout_forecasts.png')
    # Refit only after scoring. The future forecast is not a new test result.
    pred,fit,warning = forecast(y,12,selected)
    attach_intervals(pd.DataFrame({'date':pred.index,'forecast_c':pred.to_numpy()}),radii[winner]).to_csv(out/'future_forecast.csv',index=False)
    if fit is not None:
        resid = np.asarray(fit.resid).reshape(-1)[max(12,int(getattr(fit,'loglikelihood_burn',0))):]
        resid = resid[np.isfinite(resid)]
        if len(resid)>48:
            acorr_ljungbox(resid,lags=[12,24],return_df=True).to_csv(out/'residual_ljung_box.csv')
            fig,ax=plt.subplots(figsize=(9,3)); plot_acf(resid,lags=36,ax=ax); save(fig,out/'residual_acf.png')
    meta = dict(data_label=data_label,source_file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),first_month=str(y.index[0].date()),last_month=str(y.index[-1].date()),months=len(y),missing_months=int(y.isna().sum()),coverage_threshold=coverage,selected_model=winner,selection_metric='MAE',interval_nominal_coverage=.90,interval_radius_c=radii,quick_mode=quick,origins={k:[str(y.index[i-1].date()) for i in v] for k,v in origins.items()},final_fit_warning=warning)
    (out/'run_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    print('Selected on tuning folds:',winner)
    return meta


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True); p.add_argument('--output',type=Path,required=True)
    p.add_argument('--coverage',type=float,default=.8); p.add_argument('--quick',action='store_true')
    p.add_argument('--data-label',default='unverified input')
    a=p.parse_args(); run(a.data,a.output,a.coverage,a.quick,a.data_label)

if __name__=='__main__':
    main()
