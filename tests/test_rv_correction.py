import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

import config
from utils.rv_correction import calibrate


class CorrectionTest(unittest.TestCase):
    def test_monthly_availability_and_raw_history(self):
        index = pd.to_datetime(['2025-01-30 12:00','2025-01-31 12:00','2025-02-01 00:00',
                                '2025-02-28 12:00','2025-03-01 00:00'])
        history = pd.DataFrame({'actual':[.5,.9,.8,2.,.5], 'predicted':.4},index=index)
        context = pd.DataFrame({'rv_1':.5,'rv_30':.5,'rv_7':.5},index=index)
        context.loc[index[0]-pd.Timedelta(days=2)] = .01
        context["target"] = history.actual
        context.loc[context.index.min(),"target"] = .01
        with patch.dict(config.RV_CORRECTION,enabled=True,min_samples=1,method='mean',strength=1.0):
            validation, _ = calibrate(history.iloc[:2],context,'Validation')
            test, log = calibrate(history.iloc[2:],context,'Test',validation)
            np.testing.assert_allclose(validation.predicted, .4)
            np.testing.assert_allclose(test.predicted,[.5,.5,.4+(.1+.5+.4)/3])
            self.assertEqual([r['N'] for r in log if r['N']], [1,3])
            with patch.dict(config.RV_CORRECTION,min_samples=4):
                unchanged, _ = calibrate(history,context,'Validation')
                np.testing.assert_allclose(unchanged.predicted,.4)
