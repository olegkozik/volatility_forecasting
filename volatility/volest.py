import time
from pathlib import Path
import numpy as np
import pandas as pd
from config import ROOT, TEST_START, TEST_END
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.base import clone
from .features import prepare_features, DOW_FEATURES

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', None)
pd.set_option('display.max_rows', None)

class VolatilityEstimator:
    def __init__(self, candles, sym, algorithm_name, model):
        self.sym = sym
        self.candles = candles
        self.algorithm_name = algorithm_name
        self.model = model
        self.dir = ROOT/ sym

    def run(self, intervals: list[str], ts_tes: str = '60', stage: str = 'validation', selected_experiment: str | None = None):
        df_features = prepare_features(self.candles, self.sym, intervals, timeframe=ts_tes, with_target=True)
        dow_features = DOW_FEATURES

        har_features = ['rv_1', 'rv_7', 'rv_30']
        har_x = ['rv_1', 'rv_7', 'dvol'] + dow_features
        har_x_all = har_x + ['vol_D', 'vol_W', 'ret_D', 'ret_W', 'prank_1', 'prank_7', 'prank_30']
        experiments = {
            'HAR': har_features,
            'HAR-D': ['rv_1', 'rv_7', 'dvol'],
            'HAR-X': har_x,
            'HAR-X-All': har_x_all,
        }

        if stage == 'test':
            return self.heldout_test(df_features, experiments, selected_experiment)

        summary_rows = []
        for name, features in experiments.items():
            print(self.sym, self.algorithm_name, '|', name)
            monthly = self.walk_forward_validation(har_features, features, df_features, name)
            summary_rows.append(self.summarize(monthly, name))
            if name == 'HAR':
                summary_rows.append(self.summarize(monthly, 'Naive', 'rmse_naive', 'mae_naive'))
        return pd.DataFrame(summary_rows).sort_values('RMSE').reset_index(drop=True), har_features

    def walk_forward_validation(self, har_features, features, df_features,name):
        dev = df_features.loc[df_features.index < pd.Timestamp(TEST_START)]
        start_val = dev.index[0].normalize() + pd.offsets.MonthBegin(12)
        rows = []
        while True:
            start = time.time()
            end_val = start_val + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)
            if end_val > dev.index[-1]:
                break
            train = dev.loc[dev.index < start_val].iloc[:-24]
            val = dev.loc[start_val:end_val]

            self.model.fit(train[har_features], train['target'])
            har_predictions = self.model.predict(val[har_features])

            self.model.fit(train[features], train['target'])
            train_pred_extended = self.model.predict(train[features])
            rmse_train_extended = mean_squared_error(train['target'], train_pred_extended) ** 0.5
            predictions = self.model.predict(val[features])

            row = self.score_month(val['target'], predictions, har_predictions, val['rv_1'], rmse_train_extended)
            row['Validation Start'] = val.index[0]
            row['Validation End'] = val.index[-1]
            rows.append(row)
            end = time.time()
            if end-start > 10:
                print('end_val', end_val, 'train_time', name, round(end-start, 2), 'sec')
            start_val += pd.offsets.MonthBegin(1)
        return pd.DataFrame(rows)

    @staticmethod
    def score_month(actual_val, predicted, har_predicted, naive_predicted, rmse_train_extended):
        def qlike(actual, predicted):
            actual_var = np.maximum(np.asarray(actual, dtype=float) ** 2, 1e-12)
            predicted_var = np.maximum(np.asarray(predicted, dtype=float) ** 2, 1e-12)
            ratio = actual_var / predicted_var
            return np.mean(ratio - np.log(ratio) - 1)

        return {
            'qlike_model': qlike(actual_val, predicted),
            'rmse_train_extended': rmse_train_extended,
            'rmse_extended': mean_squared_error(actual_val, predicted) ** 0.5,
            'qlike_har': qlike(actual_val, har_predicted),
            'rmse_har': mean_squared_error(actual_val, har_predicted) ** 0.5,
            'qlike_naive': qlike(actual_val, naive_predicted),
            'rmse_naive': mean_squared_error(actual_val, naive_predicted) ** 0.5,
            'observations': len(actual_val)
        }

    @staticmethod
    def summarize(monthly, name, rmse_col='rmse_extended', mae_col='mae_extended'):
        har_rmse = monthly['rmse_har'].mean()
        count = len(monthly)
        n = monthly['observations']
        rmse = np.sqrt((monthly[rmse_col] ** 2 * n).sum() / n.sum())
        rmse_train = np.sqrt((monthly['rmse_train_extended'] ** 2 * n).sum() / n.sum())
        qlike_col = 'qlike_naive' if name == 'Naive' else 'qlike_model'
        qlike = (monthly[qlike_col] * n).sum() / n.sum()
        baseline = name == 'Naive'
        wins = np.nan if baseline else int((monthly[rmse_col] < monthly['rmse_har']).sum())
        result = {
            'Model': name,
            'RMSE Train': rmse_train,
            'RMSE': rmse,
            'QLIKE': qlike,
            'Months': count,
            'Wins': wins,
            'Win Rate': np.nan if baseline else wins / count * 100,
            'Rmse Change': (rmse / har_rmse - 1) * 100 if har_rmse else np.nan
        }

        if 'Validation Start' in monthly.columns:
            result['Validation Start'] = monthly['Validation Start'].iloc[0]
            result['Validation End'] = monthly['Validation End'].iloc[-1]

        return result

    def heldout_test(self, df_features, experiments, selected_experiment):
        har_features = experiments['HAR']
        split_date = pd.Timestamp(TEST_START)
        train = df_features.loc[df_features.index < split_date].iloc[:-24]
        test = df_features.loc[(df_features.index >= split_date) & (df_features.index < TEST_END)]
        print(self.sym, self.algorithm_name, '|', selected_experiment)
        features = experiments[selected_experiment]

        fitted_model = self.model.fit(train[features], train['target'])
        train_pred_extended = self.model.predict(train[features])
        rmse_train_extended = mean_squared_error(train['target'], train_pred_extended) ** 0.5
        predictions = self.model.predict(test[features])
        # run_test() saves only the two models chosen by validation QLIKE.
        # Keep this estimator fitted on the selected features for Live.
        self.fitted_features = list(features)
        self.trained_until = train.index[-1]

        # HAR is evaluated as a benchmark only; it is not persisted.
        # Clone so fitting HAR does not overwrite the selected fitted model.
        har_model = clone(self.model).fit(train[har_features], train['target'])
        har_predictions = har_model.predict(test[har_features])

        measured = pd.DataFrame({'day': test.index.day_of_week,'actual': test['target'], 'predicted': predictions,
                                 'har': har_predictions, 'naive': test['rv_1']}, index=test.index)
        monthly = pd.DataFrame([
            self.score_month(group['actual'], group['predicted'], group['har'], group['naive'], rmse_train_extended)
            for _, group in measured.groupby(measured.index.to_period('M'))
        ])
        row = self.summarize(monthly, selected_experiment)
        row.update({'Test Start': str(test.index[0]), 'Test End': str(test.index[-1]), 'Observations': len(test)})
        return pd.DataFrame([row]), measured
