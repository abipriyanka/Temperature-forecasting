import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from temperature_forecasting.data import load_monthly, fill_training
from temperature_forecasting.models import CANDIDATES, forecast
from temperature_forecasting.evaluation import split_origins, evaluate, calibrate, metrics

class TestForecasting(unittest.TestCase):
    def test_monthly_mean(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'daily.csv'
            pd.DataFrame({'time':pd.date_range('2020-01-01',periods=31),'tavg':np.arange(31)}).to_csv(p,index=False)
            y,audit=load_monthly(p)
            self.assertEqual(y.iloc[0],15)
            self.assertEqual(audit.coverage.iloc[0],1)

    def test_causal_fill(self):
        y=pd.Series([10.,np.nan,100.],index=pd.date_range('2020-01-01',periods=3,freq='MS'))
        self.assertEqual(fill_training(y).iloc[1],10)

    def test_disjoint_origins(self):
        o=split_origins(396); all_origins=sum(o.values(),[])
        self.assertTrue(all(np.diff(all_origins)==12))
        self.assertEqual(all_origins[-1]+12,396)

    def test_seasonal_naive(self):
        y=pd.Series(np.arange(60.),index=pd.date_range('2000-01-01',periods=60,freq='MS'))
        pred,_,_=forecast(y,24,CANDIDATES[0])
        np.testing.assert_equal(pred.to_numpy(),np.tile(y.iloc[-12:].to_numpy(),2))

    def test_no_holdout_leakage(self):
        y=pd.Series(np.arange(84.),index=pd.date_range('2000-01-01',periods=84,freq='MS'))
        a,_=evaluate(y,[72],[CANDIDATES[0]],'test'); y.iloc[72:]+=1000
        b,_=evaluate(y,[72],[CANDIDATES[0]],'test')
        np.testing.assert_equal(a.forecast_c.to_numpy(),b.forecast_c.to_numpy())

    def test_metrics(self):
        rows=pd.DataFrame({'candidate':['x']*2,'actual_c':[10.,12.],'forecast_c':[11.,14.],'mase_scale':[2.,2.]})
        m=metrics(rows,['candidate']).iloc[0]
        self.assertAlmostEqual(m.MAE,1.5); self.assertAlmostEqual(m.RMSE,np.sqrt(2.5)); self.assertAlmostEqual(m.MASE,.75)

    def test_calibration(self):
        rows=pd.DataFrame({'actual_c':np.arange(1,31),'forecast_c':0.})
        self.assertEqual(calibrate(rows),28.)
