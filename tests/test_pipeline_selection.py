from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch
import importlib.util

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

import config
from utils import tuning_selection as selection
from utils.forecast_metrics import stage_tables
from utils.prediction_history import prediction_rows
from utils.rv_correction import calibrate
from volatility import volest


class PipelineRegressionTest(TestCase):
    def test_explicit_ols_test_exports_only_requested_specifications(self):
        import main
        from openpyxl import load_workbook

        index = pd.date_range(main.TEST_START, periods=2, freq='h')
        frame = pd.DataFrame({'target': .5, 'rv_1': .5, 'rv_7': .5, 'rv_30': .5}, index=index)
        measured = pd.DataFrame({'actual': .5, 'predicted': .48, 'har': .5, 'naive': .5}, index=index)
        experiments = ['HAD', 'HAD-HOUR']

        def fake_run(estimator, **kwargs):
            estimator.correction_log = []
            estimator.fitted_features = ['rv_1']
            estimator.trained_until = index[-1]
            return pd.DataFrame(), measured

        def fake_prepare_features(*args, **kwargs):
            return frame

        with TemporaryDirectory() as temp, patch.multiple(
            main, EXPERIMENT_ROOT=Path(temp), EXPERIMENT_SUFFIX='', REPORT_SUFFIX='_results',
            SYMBOLS=['BTC'], ALGORITHMS_TEST={'BTC': ['OLS']}, OLS_TEST_EXPERIMENTS=experiments,
        ), patch('utils.prediction_history.EXPERIMENT_SUFFIX', ''), \
                patch.object(main, 'Data'), patch.object(main, 'prepare_features', fake_prepare_features), \
                patch.object(main.VolatilityEstimator, 'run', autospec=True, side_effect=fake_run) as run, \
                patch.object(main, 'load_best_selection', side_effect=AssertionError):
            root = Path(temp)
            main.run_test('60')
            self.assertEqual([call.kwargs['selected_experiment'] for call in run.call_args_list], experiments)
            forecasts = pd.read_csv(root / 'data/predictions/BTC_60_test.csv')
            self.assertEqual(set(zip(forecasts.model, forecasts.features)), {('OLS', f) for f in experiments})
            self.assertEqual({p.stem for p in (root / 'models').glob('*.joblib')},
                             {f'BTC_60_OLS_{f}' for f in experiments})
            book = load_workbook(root / 'reports/BTC_60_results.xlsx')
            try:
                self.assertIn('OLS_HAD-HOUR', [cell.value for cell in book['Predictions'][1]])
                self.assertEqual({(r[0], r[1]) for r in list(book['Error metrics'].values)[1:]},
                                 {('OLS', f) for f in experiments})
            finally:
                book.close()

    def test_feature_and_parameter_selection_use_same_constraints(self):
        rows = [{'Features':name,'MAE (pp)':mae,'RMSE (pp)':mae,'Bias (pp)':0.,
                 'Median AE (pp)':mae,'QLIKE':loss} for name,mae,loss in [('a',1.,.4),('b',2.,.01)]]
        with patch.object(config,'TUNING_MODE','multicriteria'):
            winner = selection.choose(rows,'multicriteria','OLS','params')
            for source in ('validation_csv','tuning'):
                saved = selection.select_specification('OLS',[(r,{}) for r in rows],source)
                self.assertEqual(winner['Features'],saved['features'])
                self.assertEqual(saved['features'],'a')
                self.assertEqual(saved['specifications']['b']['QLIKE'],.01)

    def test_dynamic_floor_and_paired_sample(self):
        times = pd.date_range('2025-01-28',periods=6,freq='12h')
        context = pd.DataFrame({'target':[.4,.3,.05,.6,.02,.1]},index=times)
        observed = pd.DataFrame({'actual':context.target,'predicted':-1.,'naive':.3}).iloc[2:]
        with patch.dict(config.RV_CORRECTION,enabled=False):
            result,_ = calibrate(observed,context,'Validation')
        np.testing.assert_allclose(result.rv_floor,[.4,.3,.05,.05])
        np.testing.assert_allclose(result.predicted,result.rv_floor)
        from io import StringIO
        frame = prediction_rows(result,stage='validation',model='OLS',features='HAR')
        tables = stage_tables(StringIO(frame.to_csv(index=False)),['OLS'],'Validation')
        self.assertEqual(list(tables['Correction_Comparison'].N),[4,4])
        self.assertEqual(tables['Error metrics'].iloc[0]['Raw clipped N'],4)
        self.assertAlmostEqual(frame.qlike.mean(),tables['Error metrics'].iloc[0].QLIKE)

    def test_raw_cache_independent_of_stage_and_correction(self):
        dates = pd.date_range('2025-01-01',periods=10,freq='D')
        frame = pd.DataFrame({'target':np.linspace(.2,.6,10),'rv_1':np.linspace(.1,.7,10)},index=dates)
        spec=('2025-01',7,7,10)
        with TemporaryDirectory() as temp, patch.object(config,'ROOT',Path(temp)):
            args=(frame,Ridge(),{'demo':['rv_1']},'demo',True)
            volest._fold_initializer(*args)
            expected=volest._validation_fold_job(spec)[1]['demo']
            volest._fold_initializer(*args,cache=('BTC','60','Ridge','test-schema'))
            saved=volest._validation_fold_job(spec)[1]['demo']
            pd.testing.assert_frame_equal(expected,saved)
            with patch.dict(config.RV_CORRECTION,strength=.13), patch.object(volest,'_fit_model',side_effect=AssertionError):
                received=volest._test_fold_job(spec)[1]
                pd.testing.assert_frame_equal(saved,received[saved.columns])
            with patch.object(volest,'_fit_model',wraps=volest._fit_model) as fit:
                frame.iloc[0,0] += .01
                volest._validation_fold_job(spec)
                self.assertEqual(fit.call_count,1)

    def test_monthly_workers_return_all_folds(self):
        dates = pd.date_range('2025-01-01',periods=12,freq='D')
        frame = pd.DataFrame({'target':np.linspace(.2,.6,12),'rv_1':np.linspace(.1,.7,12)},index=dates)
        folds = [('first',4,5,8),('second',7,8,12)]
        results = list(volest._execute_folds(frame,Ridge(),{'HAR':['rv_1']},folds,
            selected_experiment=None,collect_predictions=True,workers=2,test_stage=False,
            sym='BTC',algorithm='Ridge'))
        self.assertEqual(sorted(month for month,_ in results),['first','second'])

    def test_negative_corrected_forecast_is_bounded_again(self):
        times = pd.date_range('2025-01-29', periods=5, freq='D')
        ctx = pd.DataFrame({'target':[.1,.11,.11,.11,.11],'rv_1':.3,'rv_30':.3},index=times)
        history = pd.DataFrame({'actual':ctx.target,'predicted':[1.,1.,1.,.2,.2]},index=times).iloc[1:]
        with patch.dict(config.RV_CORRECTION,enabled=True,min_samples=1,strength=1.,method='mean'):
            result,_ = calibrate(history,ctx,'Validation')
        feb = result.loc['2025-02-01']
        self.assertLess(feb.corrected_unbounded,0)
        self.assertAlmostEqual(feb.predicted,.1)
        self.assertAlmostEqual(feb.raw_prediction,.2)

    def test_entrypoint_without_live(self):
        import main
        self.assertTrue(callable(main.run_test))
        self.assertIsNone(importlib.util.find_spec('live'))
