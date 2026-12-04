from utils.rv_correction import calibrate, correction_identity
import multiprocessing as mp
import os
import sys
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from threadpoolctl import threadpool_limits
import numpy as np
import pandas as pd
from config import EXPERIMENT_ROOT, TEST_START, TEST_END
from utils.prediction_history import prediction_rows
from utils.forecast_metrics import METRICS, pooled_tables
from sklearn.base import clone
from .features import prepare_features, EXPERIMENTS, INTERVAL_TO_MINUTES
from utils.parallel import worker_count
from utils.fold_checkpoint import FoldCheckpoint, frame_digest
import config
from pathlib import Path
from hashlib import sha256

pd.set_option('display.max_columns', None)
pd.set_option('display.max_colwidth', None)
pd.set_option('display.width', None)
pd.set_option('display.max_rows', None)


# Workers hold a single feature frame and one estimator template per algorithm.
# Jobs carry only integer offsets; no full pandas frame is sent for each fold.
_FOLD_DATA = None
_FOLD_TEMPLATE = None
_FOLD_EXPERIMENTS = None
_FOLD_SELECTED = None


def _fold_initializer(frame, template, experiments, selected_experiment, collect_predictions, cache=None):
    global _FOLD_DATA, _FOLD_TEMPLATE, _FOLD_EXPERIMENTS, _FOLD_SELECTED
    global _RAW_CACHE
    _RAW_CACHE = cache
    _FOLD_DATA = frame
    _FOLD_TEMPLATE = template
    _FOLD_EXPERIMENTS = experiments
    _FOLD_SELECTED = selected_experiment
    # Do not multiply BLAS threads by process count. Also handle estimators
    # such as RandomForest that expose an independent n_jobs setting.
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    threadpool_limits(limits=1)


def transform_target(y):
    if config.TARGET_TRANSFORM == 'rv':
        return y

    if config.TARGET_TRANSFORM == 'variance':
        return np.square(y)

    if config.TARGET_TRANSFORM == 'log':
        if (y <= 0).any():
            raise ValueError('Nonpositive target RV')
        return np.log(y)

    raise ValueError('Unknown TARGET_TRANSFORM')


def inverse_target(y):
    if not np.isfinite(y).all():
        raise ValueError('Nonfinite model predictions')

    if config.TARGET_TRANSFORM == 'variance':
        y = np.sqrt(np.maximum(y, 0.0))

    elif config.TARGET_TRANSFORM == 'log':
        y = np.exp(y)

    elif config.TARGET_TRANSFORM != 'rv':
        raise ValueError('Unknown TARGET_TRANSFORM')

    if not np.isfinite(y).all():
        raise ValueError('Nonfinite inverse predictions')

    return y

def _fit_model(features, train):
    model = clone(_FOLD_TEMPLATE)
    job_params = {key: 1 for key in model.get_params(deep=True)
                  if key == 'n_jobs' or key.endswith('__n_jobs')}
    if job_params:
        model.set_params(**job_params)
    model.fit(train[features], transform_target(train['target']))
    return model


def _raw_month(cols, train, val, spec):
    cache = None
    if _RAW_CACHE:
        symbol, resolution, algorithm, schema = _RAW_CACHE
        data_hash = (frame_digest(train[[*cols,'target']]),frame_digest(val[cols]))
        cache = FoldCheckpoint(root=config.ROOT, sym=symbol, resolution=resolution,
                               algorithm=algorithm, stage='raw', template=_FOLD_TEMPLATE,
                               frame_hash=data_hash, feature_schema=schema, experiments=list(cols),
                               selected_experiment=None, collect_predictions=True, test_start=None,test_end=None)
        saved = cache.load(spec)
        if saved is not None:
            return saved[1:]
    model = _fit_model(cols, train)
    error = inverse_target(model.predict(train[cols])) - train.target
    result = (
        inverse_target(model.predict(val[cols])),
        np.mean(np.abs(error)),
        np.sqrt(np.mean(error ** 2))
    )
    if cache is not None:
        cache.save(spec,(spec[0],*result))
    return result


def _validation_fold_job(spec):
    period,train_stop,start,end = spec
    train,val = _FOLD_DATA.iloc[:train_stop],_FOLD_DATA.iloc[start:end]
    rows = {}
    for name,cols in _FOLD_EXPERIMENTS.items():
        pred,mae,rmse = _raw_month(cols,train,val,spec)
        history = pd.DataFrame({'actual':val.target,'predicted':pred,'naive':val.rv_1,
                                'train_mae_pp':100*mae,'train_rmse_pp':100*rmse},index=val.index)
        rows[name] = history
    return period,rows


def _test_fold_job(spec):
    period,rows = _validation_fold_job(spec)
    history = rows[_FOLD_SELECTED]
    history['day'] = history.index.day_of_week
    history['har'] = np.nan
    return period,history


def _execute_folds(frame, template, experiments, specs, *, selected_experiment,
                   collect_predictions, workers, test_stage, sym, algorithm, checkpoint=None):
    """Schedule monthly folds in chronological order to free workers."""
    # Only unfinished months enter the process pool. The coordinator writes a
    # checkpoint after *each* completed future, before consuming another one.
    pending = specs
    if not pending:
        return

    count = worker_count(len(pending), workers)
    if not count:
        raise ValueError(f'{sym}/{algorithm}: no available workers')
    func = _test_fold_job if test_stage else _validation_fold_job
    if count == 1:
        _fold_initializer(frame, template, experiments, selected_experiment,
                          collect_predictions, checkpoint)
        for spec in pending:
            result = func(spec)
            yield result
        return

    # Keep only WORKERS tasks in-flight; the next month is submitted when a
    # worker finishes. This makes Ctrl+C cheap (no huge executor backlog).
    ctx = mp.get_context('fork') if sys.platform.startswith('linux') else None
    pool = ProcessPoolExecutor(
        max_workers=count,
        mp_context=ctx,
        initializer=_fold_initializer,
        initargs=(frame, template, experiments, selected_experiment, collect_predictions, checkpoint),
    )
    outstanding = {}
    iterator = iter(pending)
    try:
        for _ in range(count):
            spec = next(iterator, None)
            if spec is not None:
                outstanding[pool.submit(func, spec)] = spec
        while outstanding:
            finished, _ = wait(outstanding, return_when=FIRST_COMPLETED)
            for future in finished:
                spec = outstanding.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    raise RuntimeError(
                        f'{sym}/{algorithm}: failed monthly fold {spec[0]}'
                    ) from exc
                yield result
                next_spec = next(iterator, None)
                if next_spec is not None:
                    outstanding[pool.submit(func, next_spec)] = next_spec
    except BaseException:
        # Preserve the months already published. Cancel the remaining queue
        # and terminate currently running children instead of waiting minutes
        # or hours inside ProcessPoolExecutor.__exit__ after Ctrl+C.
        for future in outstanding:
            future.cancel()
        if hasattr(pool, 'terminate_workers'):
            pool.terminate_workers()
        else:
            for process in (pool._processes or {}).values():
                if process.is_alive():
                    process.terminate()
            pool.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        pool.shutdown(wait=True)

class VolatilityEstimator:
    def __init__(self, candles, sym, algorithm_name, model):
        self.sym = sym
        self.candles = candles
        self.algorithm_name = algorithm_name
        self.model = model
        self.dir = EXPERIMENT_ROOT/ sym

    def run(self, intervals: list[str], ts_res, stage: str = 'validation', selected_experiment: str | None = None,
            precomputed_features=None, collect_validation_history: bool = False, fold_workers: int = 1,
            cache_signature=None, cache_stage=None, feature_schema=None,
            fit_production: bool = True, validation_seed=None, feature_names=None):

        df_features = (precomputed_features if precomputed_features is not None
                       else prepare_features(self.candles, self.sym, intervals,
                                             timeframe=ts_res, with_target=True))
        self._resolution = ts_res
        self.correction_log = []

        requested = feature_names or ([selected_experiment] if stage=='test' else EXPERIMENTS)
        experiments = {name:EXPERIMENTS[name] for name in requested}
        checkpoint = None
        if cache_signature is not None:
            definition = sha256(Path(__file__).with_name('features.py').read_bytes()).hexdigest()
            checkpoint = (self.sym, str(ts_res), self.algorithm_name,
                          [definition, list(intervals),list(config.ESTIMATORS),24,config.TARGET_TRANSFORM])
        self._intervals = intervals
        if stage == 'test':
            return self.heldout_test(df_features, experiments, selected_experiment,
                                     fold_workers=fold_workers, checkpoint=checkpoint,
                                     fit_production=fit_production, validation_seed=validation_seed)

        return self.walk_forward_validation(
            df_features, experiments, ts_res,
            collect_predictions=collect_validation_history,
            fold_workers=fold_workers, checkpoint=checkpoint,
        )

    def walk_forward_validation(self, df_features, experiments, timeframe,
                                collect_predictions=False, fold_workers=1, checkpoint=None):
        """Monthly expanding-window validation; independent folds use one CPU pool."""
        cutoff = pd.Timestamp(TEST_START)
        horizon = pd.Timedelta(hours=24)
        dev = df_features.loc[df_features.index + horizon < cutoff].sort_index()
        if dev.empty:
            raise ValueError(f'{self.sym}: no development observations')
        start_val = dev.index[0].normalize() + pd.offsets.MonthBegin(12)
        index = dev.index
        specs = []
        while True:
            next_month = start_val + pd.offsets.MonthBegin(1)
            # Keep the part of the final month whose targets precede the test.
            end_val = min(next_month, cutoff - horizon) - pd.Timedelta(minutes=INTERVAL_TO_MINUTES[timeframe])
            if end_val < start_val:
                break
            if end_val > index[-1]:
                break
            # Same <= start_val - 24h cutoff as the sequential original.
            train_stop = int(index.searchsorted(start_val - pd.Timedelta(hours=24), side='right'))
            val_start = int(index.searchsorted(start_val, side='left'))
            val_stop = int(index.searchsorted(end_val, side='right'))
            if train_stop == 0 or val_start == val_stop:
                raise ValueError(f'{self.sym}: empty validation fold at {start_val}')
            specs.append((str(start_val.date()), train_stop, val_start, val_stop))
            start_val = next_month

        histories = {name: [] for name in experiments}
        for _, result in _execute_folds(
            dev, self.model, experiments, specs,
            selected_experiment=None, collect_predictions=collect_predictions,
            workers=fold_workers, test_stage=False,
            sym=self.sym, algorithm=self.algorithm_name, checkpoint=checkpoint,
        ):
            for name, history in result.items():
                histories[name].append(history)

        summary = []
        self.validation_hourly = {}
        for name,blocks in histories.items():
            history,audit = calibrate(pd.concat(blocks).sort_index(), df_features, 'Validation')
            if collect_predictions:
                self.validation_hourly[name] = history
            self.correction_log.extend(dict(r, Estimator=self.algorithm_name, Features=name) for r in audit)
            summary.append(self._summary(history,name,'Validation'))
        return pd.DataFrame(summary).sort_values('RMSE')


    def _summary(self, history, name, stage):
        frame = prediction_rows(history,stage=stage.lower(),model=self.algorithm_name,features=name)
        metrics = pooled_tables({(self.algorithm_name,name):[frame]},stage)[METRICS].iloc[0].to_dict()
        return {**metrics,'Model':name,'RMSE':metrics['RMSE (pp)']/100,
                'Months':history.index.to_period('M').nunique(),stage+' Start':history.index.min(),
                stage+' End':history.index.max()}

    def heldout_test(self, df_features, experiments, selected_experiment, fold_workers=1,
                     checkpoint=None, fit_production: bool = True, validation_seed=None):
        """Held-out monthly test using frozen parameters and independent folds."""
        if selected_experiment not in experiments:
            raise ValueError(f'Unknown test feature set: {selected_experiment!r}')
        if df_features.empty:
            raise ValueError(f'{self.sym}: no labeled features for test')
        df_features = df_features.sort_index()
        index = df_features.index
        test = df_features.loc[
            (index >= pd.Timestamp(TEST_START)) & (index < pd.Timestamp(TEST_END))
        ]
        if test.empty:
            raise ValueError(f'{self.sym}: no test observations in {TEST_START}..{TEST_END}')

        specs = []
        horizon = pd.Timedelta(hours=24)
        for period, month in test.groupby(test.index.to_period('M'), sort=True):
            month_start = period.to_timestamp()
            train_stop = int(index.searchsorted(month_start - horizon, side='right'))
            val_start = int(index.searchsorted(month.index[0], side='left'))
            val_stop = int(index.searchsorted(month.index[-1], side='right'))
            if train_stop == 0 or val_start == val_stop:
                raise ValueError(f'{self.sym}: empty test fold {period}')
            specs.append((str(period), train_stop, val_start, val_stop))

        histories = []
        for _, measured in _execute_folds(
            df_features, self.model, experiments, specs,
            selected_experiment=selected_experiment, collect_predictions=True,
            workers=fold_workers, test_stage=True,
            sym=self.sym, algorithm=self.algorithm_name, checkpoint=checkpoint,
        ):
            histories.append(measured)
        measured = pd.concat(histories).sort_index()
        seed = validation_seed
        if correction_identity() and seed is None:
            validator = VolatilityEstimator(self.candles, self.sym, self.algorithm_name, self.model)
            validator.run(self._intervals, self._resolution, precomputed_features=df_features, collect_validation_history=True,
                          fold_workers=fold_workers, cache_signature='params-only', feature_names=[selected_experiment])
            seed = validator.validation_hourly[selected_experiment]
        measured, audit = calibrate(measured, df_features, 'Test', seed)
        self.correction_log.extend(dict(r, Estimator=self.algorithm_name, Features=selected_experiment) for r in audit)
        summary = self._summary(measured,selected_experiment,'Test')
        summary.update({
            'Observations': len(test),
            'Retraining': 'Monthly expanding',
        })

        # Final models are fitted only when their parameter-bound artifact is
        # absent/stale. Test fold evaluation itself always uses cached months.
        if fit_production:
            job_params = {name: 1 for name in self.model.get_params(deep=True)
                          if name == 'n_jobs' or name.endswith('__n_jobs')}
            if job_params:
                self.model.set_params(**job_params)
            self.model.fit(df_features[experiments[selected_experiment]],
                           transform_target(df_features['target']))
            self.fitted_features = list(experiments[selected_experiment])
            self.trained_until = df_features.index[-1]
        return pd.DataFrame([summary]), measured
