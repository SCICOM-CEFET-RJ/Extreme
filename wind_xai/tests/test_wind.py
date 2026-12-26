import unittest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from run import features, split
from explain import explain


class WindTests(unittest.TestCase):
    def test_temporal_gap_and_right_boundary(self):
        dates = pd.date_range('2016-12-01', periods=80, tz='UTC')
        a = pd.DataFrame(dict(Timestamp=dates, next_event=dates+pd.Timedelta(days=7)))
        train, test = split(a, 7, dates.max())
        self.assertEqual(train.Timestamp.max(), dates[23])
        self.assertEqual(test.Timestamp.min(), dates[31])
        self.assertEqual(test.Timestamp.max(), dates[-8])
        self.assertTrue(test.y.all())

    def test_causality(self):
        a = pd.DataFrame({'Turbine_ID':['A','A','B','B'], 'Timestamp':[1,2,1,2],
                          'power':[10.,20.,30.,40.]})
        b = features(a,['power'])['combined']
        self.assertEqual(b.loc[0,'fleet_power'], -10)
        self.assertEqual(b.loc[3,'mean7_power'], 35)
        a.loc[1,'power'] = 500
        pd.testing.assert_frame_equal(b.loc[[0,2]],features(a,['power'])['combined'].loc[[0,2]])

    def test_shapley(self):
        x = np.random.default_rng(4).normal(size=(60,6))
        for model in [RandomForestClassifier(n_estimators=8,random_state=1), LogisticRegression()]:
            model.fit(x[:50],x[:50,0]>0)
            for widths in [[1]*6,[2,2,2]]:
                phi, base = explain(model,x[:50],x[50:],widths)
                self.assertTrue(np.isfinite(phi).all())
