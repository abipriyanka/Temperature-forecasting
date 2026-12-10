"""Generate fictional daily temperatures for reproducibility checks only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    rng=np.random.default_rng(42)
    dates=pd.date_range('1990-01-01','2022-12-31',freq='D')
    months=(dates.year-1990)*12+dates.month-1
    temp=28.5+3.1*np.cos(2*np.pi*(dates.dayofyear-145)/365.25)+.002*months+rng.normal(0,.55,396)[months]+rng.normal(0,.7,len(dates))
    df=pd.DataFrame({'time':dates.strftime('%d-%m-%Y'),'tavg':temp})
    df.loc[rng.choice(len(df),80,replace=False),'tavg']=np.nan
    a.output.parent.mkdir(parents=True,exist_ok=True); df.to_csv(a.output,index=False)
