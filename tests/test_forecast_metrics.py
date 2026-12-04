import unittest
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from utils.forecast_metrics import (
    DIAGNOSTICS, METRICS, PERCENTILES, THRESHOLDS,
    comparison, skill_scores, stage_tables, flat_metrics, compare_baseline, MAIN_METRICS,
    CALENDAR, DISTRIBUTION, TARGET,
)


class QualityReportTest(unittest.TestCase):
    def data(self, stage, models):
        start = '2026-02-01' if stage == 'Test' else '2025-01-01'
        rows = []
        for features, forecasts in models.items():
            for i, pred in enumerate(forecasts):
                origin = pd.Timestamp(start, tz='UTC') + pd.Timedelta(hours=i)
                rows.append(dict(model='OLS', features=features, stage=stage.lower(),
                                 forecast_time=origin, target_time=origin + pd.Timedelta(days=1),
                                 target_rv=.5, prediction=pred))
        return pd.DataFrame(rows)

    def test_fixed_baseline_requires_matching_sample_and_compares_absolute_bias(self):
        from utils.forecast_metrics import KEY
        key = dict(zip(KEY, ('OLS', 'HAR', 'Validation')))
        summary = pd.DataFrame([{**key, TARGET: 'rv', 'N': 2, **dict(zip(MAIN_METRICS, [1., 2., .1, .5]))}])
        diag = pd.DataFrame([{**key, 'Sample ID': 'same'}])
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'control.xlsx'
            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                summary.assign(**{'Bias (pp)': -1.}).to_excel(writer, sheet_name=METRICS, index=False)
                diag.to_excel(writer, sheet_name=DIAGNOSTICS, index=False)
            compared = compare_baseline(summary, diag, path)
            self.assertEqual(compared.Metric.tolist(), MAIN_METRICS)
            self.assertEqual(compared.iloc[-1][['Baseline','Current','Change','Change (%)']].tolist(),
                             [-1., .5, -.5, -50.])
            self.assertTrue(compare_baseline(summary, diag.assign(**{'Sample ID':'other'}), path).empty)

    @patch('config.TEST_START', '2026-01-01')
    def test_pooled_errors_invalid_pairs_and_skill(self):
        frame = self.data('Validation', {'HAR': [.4, .6, .7, .8, 0],
                                         'HAR-X': [.4, .5, .6, .5, np.inf]})
        tables = stage_tables(StringIO(frame.to_csv(index=False)), ['OLS'], 'Validation')
        m = tables[METRICS].set_index('Features')
        r = m.loc['HAR-X']
        self.assertEqual(r.N, 4)
        self.assertAlmostEqual(r['Median AE (pp)'], 5)
        self.assertAlmostEqual(r['MAE (pp)'], 5)
        self.assertAlmostEqual(r['NMAE (%)'], 10)
        self.assertAlmostEqual(r['Bias (pp)'], 0)
        self.assertAlmostEqual(r['RMSE (pp)'], np.sqrt(50))
        ratio = (.5 / np.array([.4,.5,.6,.5]))**2
        self.assertAlmostEqual(r.QLIKE, (ratio-np.log(ratio)-1).mean())
        self.assertAlmostEqual(tables[PERCENTILES].iloc[1]['P50 (pp)'], 5)
        self.assertEqual(tables[THRESHOLDS].iloc[1]['AE ≤ 10 pp (%)'], 100)
        diag = tables[DIAGNOSTICS]
        self.assertEqual(diag['Nonfinite pairs'].sum(), 1)
        self.assertEqual(diag['Nonpositive pairs (finite)'].sum(), 1)
        skills = skill_scores(tables[METRICS],diag)
        self.assertAlmostEqual(skills.iloc[0]['MAE (pp) skill (%)'], 100*(1-5/17.5))
        frame.loc[0,'prediction'] = -1
        frame.loc[4,'prediction'] = .5
        changed = stage_tables(StringIO(frame.to_csv(index=False)), ['OLS'], 'Validation')
        self.assertIn('unmatched', skill_scores(changed[METRICS],changed[DIAGNOSTICS]).iloc[0].Status)

    @patch('config.TEST_START', '2026-01-01')
    def test_stage_boundary_and_zero_baselines(self):
        frame = self.data('Test', {'HAR-X': [.5,.5]})
        tables = stage_tables(StringIO(frame.to_csv(index=False)), ['OLS'], 'Test')
        self.assertIn('No HAR', skill_scores(tables[METRICS],tables[DIAGNOSTICS]).iloc[0].Status)
        self.assertTrue(comparison(tables[METRICS]).empty)
        both = pd.concat([tables[METRICS],tables[METRICS].assign(Stage='Validation')])
        diff = comparison(both).set_index('Metric')
        self.assertTrue(np.isnan(diff.loc['Bias (pp)','Change (%)']))
        self.assertEqual(diff.loc['MAE (pp)','Expected Test MAE (pp)'],0)
        frame['stage'] = 'validation'
        with self.assertRaisesRegex(ValueError, 'test boundary'):
            stage_tables(StringIO(frame.to_csv(index=False)), ['OLS'], 'Validation')

    @patch('config.TEST_START', '2026-01-01')
    @patch('config.TARGET_TRANSFORM', 'rv', create=True)
    def test_excel_pipeline(self):
        from reporting import export_validation_algorithm, finalize_validation_overview, export_test_report
        from openpyxl import load_workbook

        with TemporaryDirectory() as tmp:
            val = self.data('Validation', {'HAR': [.3, .4], 'HAR-X': [.49, .51]})
            val_path = Path(tmp) / 'validation.csv'
            val.to_csv(val_path, index=False)
            # The legacy QLIKE ordering deliberately disagrees with validation MAE.
            summary = pd.DataFrame({'Model': ['HAR', 'HAR-X'], 'RMSE': [.15, .01], 'QLIKE': [.1, .2]})
            path = export_validation_algorithm('BTC', 'OLS', summary, tmp)
            finalize_validation_overview('BTC', ['OLS'], tmp, predictions_csv=val_path)
            self.assertEqual(pd.read_excel(path, sheet_name=METRICS).iloc[0].Features, 'HAR-X')
            test = self.data('Test', {'HAR-X': [.48, .54]})
            test_path = Path(tmp) / 'test.csv'
            test.to_csv(test_path, index=False)
            measured = test.set_index('forecast_time')[['prediction', 'target_rv']].rename(
                columns={'prediction': 'predicted', 'target_rv': 'actual'}).assign(har=.5, naive=.5)
            export_test_report('BTC', {'OLS': (summary.tail(1), measured)}, tmp,
                               selected_names=['OLS'], predictions_csv=test_path)
            book = load_workbook(path)
            self.assertEqual(book.sheetnames[0], METRICS)
            self.assertNotIn('OLS', book.sheetnames)
            self.assertNotIn('Validation by day', book.sheetnames)
            calendar = pd.read_excel(path,sheet_name=CALENDAR)
            self.assertEqual(set(calendar.Stage), {'Validation','Test'})
            self.assertEqual(set(calendar.Dimension), {'Day','Month'})
            self.assertIn('Validation_vs_Test', book.sheetnames)
            self.assertEqual(set(pd.read_excel(path,sheet_name=METRICS)[TARGET]), {'rv'})
            self.assertEqual(book[METRICS].freeze_panes, 'A2')
            self.assertEqual([cell.value for cell in book[METRICS][1]][:13],
                             ['Estimator', 'Features', 'Stage', 'MAE (pp)', 'RMSE (pp)', 'QLIKE', 'Bias (pp)', 'Median AE (pp)',
                              'P90 AE (pp)', 'P95 AE (pp)', 'Under (%)', 'Under MAE (pp)', 'Over MAE (pp)'])
            self.assertFalse(book[METRICS].column_dimensions['C'].hidden)
            self.assertTrue(book[METRICS].auto_filter.ref)
            book.close()
            self.assertEqual(len(pd.read_excel(path, sheet_name=METRICS)), 3)
            self.assertEqual(len(pd.read_excel(path, sheet_name='Validation_vs_Test')), 4)


    @patch('config.TEST_START', '2026-01-01')
    @patch('config.TARGET_TRANSFORM', 'variance', create=True)
    def test_compact_report_without_correction(self):
        import config
        from reporting import finalize_validation_overview, export_test_report
        from openpyxl import load_workbook
        with TemporaryDirectory() as tmp, patch.dict(config.RV_CORRECTION, enabled=False):
            val = self.data('Validation', {'HAR': [.3, .4], 'HAR-X': [.49, .51]})
            val['current_rv'] = .5
            val['raw_prediction'] = val.prediction
            val['unbounded_prediction'] = val.prediction
            val['corrected_unbounded'] = val.prediction
            val['rv_floor'] = .1
            val['train_mae_pp'] = 1.
            val['train_rmse_pp'] = 2.
            val_path = Path(tmp) / 'validation.csv'
            val.to_csv(val_path, index=False)
            path = finalize_validation_overview('BTC', ['OLS'], tmp, predictions_csv=val_path,
                                               parameters={'OLS': {'HAR': {'alpha': 1}}})
            summary = pd.read_excel(path, sheet_name=METRICS)
            self.assertEqual(set(summary[TARGET]), {'variance'})
            self.assertEqual(len(summary), 2)
            self.assertEqual(summary.loc[summary.Features.eq('HAR'), 'Hyperparameters'].iloc[0], '{"alpha": 1}')
            self.assertNotIn('Raw clipped N', summary)
            with pd.ExcelFile(path) as book:
                self.assertNotIn(DIAGNOSTICS, book.sheet_names)
                self.assertNotIn(DISTRIBUTION, book.sheet_names)
            self.assertNotIn('Raw clipped N', pd.read_excel(path,sheet_name='Errors_by_Current_RV'))
            full = stage_tables(StringIO(val.to_csv(index=False)), ['OLS'], 'Validation')
            self.assertIn('P10 (pp)', flat_metrics(full))
            self.assertIn('Raw clipped N', flat_metrics(full))
            expected = full[METRICS].set_index('Features')['MAE (pp)'].sort_index()
            pd.testing.assert_series_equal(summary.set_index('Features')['MAE (pp)'].sort_index(), expected)
            test = self.data('Test', {'HAR-X': [.48, .54]})
            test_path = Path(tmp) / 'test.csv'
            test.to_csv(test_path,index=False)
            measured = test.set_index('forecast_time')[['prediction','target_rv']].rename(
                columns={'prediction':'predicted','target_rv':'actual'}).assign(har=.5,naive=.5,rv_floor=.1)
            export_test_report('BTC', {'OLS': (summary.tail(1), measured)}, tmp, predictions_csv=test_path)
            book = load_workbook(path)
            try:
                self.assertIn('Validation_vs_Test', book.sheetnames)
                self.assertNotIn("Skill_Score", book.sheetnames)
                self.assertNotIn('RV_Correction', book.sheetnames)
                self.assertNotIn('OLS_rv_floor', [cell.value for cell in book['Predictions'][1]])
            finally:
                book.close()
            finalize_validation_overview('BTC', ['OLS'], tmp, predictions_csv=val_path)
            self.assertEqual(len(pd.read_excel(path, sheet_name=METRICS)), 3)
            self.assertEqual(len(pd.read_excel(path, sheet_name='Validation_vs_Test')), 4)
            self.assertEqual(pd.read_excel(path, sheet_name=METRICS)['Sample ID'].count(), 3)


    @patch('config.TEST_START', '2026-01-01')
    @patch('config.TARGET_TRANSFORM', 'rv', create=True)
    def test_upgrade_legacy_workbook(self):
        import config
        from reporting import finalize_validation_overview
        with TemporaryDirectory() as tmp, patch.dict(config.RV_CORRECTION, enabled=False):
            path = Path(tmp) / 'BTC_results.xlsx'
            test = self.data('Test', {'HAR-X': [.48, .54]})
            tables = stage_tables(StringIO(test.to_csv(index=False)), ['OLS'], 'Test')
            with pd.ExcelWriter(path, engine='openpyxl') as writer:
                for name, frame in tables.items():
                    frame.to_excel(writer, sheet_name=name, index=False)
                tables[METRICS].rename(columns={'Estimator':'estimator','Features':'Model'}).to_excel(
                    writer, sheet_name='Test', index=False)
            val_path = Path(tmp) / 'validation.csv'
            self.data('Validation', {'HAR': [.3, .4], 'HAR-X': [.49, .51]}).to_csv(val_path,index=False)
            finalize_validation_overview('BTC',['OLS'],tmp,predictions_csv=val_path)
            summary = pd.read_excel(path,sheet_name=METRICS)
            self.assertEqual(len(summary),3)
            self.assertEqual(summary.loc[summary.Stage.eq('Test'),TARGET].iloc[0],'unknown')
            with pd.ExcelFile(path) as book:
                self.assertNotIn('Validation_vs_Test', book.sheet_names)
                self.assertNotIn('Skill_Score', book.sheet_names)


if __name__ == '__main__':
    unittest.main()
