from sklearn.base import clone
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import Manager
import json
import os
import time
from threadpoolctl import threadpool_limits
from sklearn.model_selection import ParameterGrid
import pandas as pd
import numpy as np
import joblib
from config import *
from utils.excel_utils import (
    read_tuning_sheet, append_tuning_rows, migrate_tuning_workbooks,
)
import data
import live
from ensemble import run_ensembles
from volatility.volest import VolatilityEstimator
from volatility.features import prepare_features
import figures
from logger_setup import setup_logger
from reporting import export_validation_report, export_test_report


def main():
    if LIVE:
        live.run()
    elif TUNING:
        tune_hyperparameters()
    else:
        if VALIDATION:
            features = run_validation()
            figures.make_all(features)
        if ENSEMBLES:
            run_ensembles()
        if TEST:
            run_test()

def _validation_job(sym):
    """Validate one symbol in a separate process; return its features for figures."""
    # Avoid competing BLAS/OpenMP threads across symbol processes.
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    threadpool_limits(limits=1)

    candles = data.Data(sym, INTERVALS)
    candles.load_data(sym)
    symbol_features = prepare_features(candles, sym, INTERVALS)
    validation_results = {}
    for model_name, model in ALGORITHMS_VALIDATION.items():
        configured_model = clone(model)
        if model_name == 'Forest':
            configured_model.set_params(n_jobs=1)
        estimator = VolatilityEstimator(candles, sym, model_name, configured_model)
        validation_results[model_name], _ = estimator.run(intervals=INTERVALS)
    output = export_validation_report(sym, validation_results, ROOT / 'reports')
    return sym, symbol_features, output


def run_validation():
    """Validate different symbols in parallel; keep features for make_all()."""
    symbols = list(SYMBOLS)
    if not symbols:
        return {}

    available = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                 else (os.cpu_count() or 1))
    if not isinstance(WORKERS, int) or WORKERS < 0:
        raise ValueError('WORKERS must be an integer >= 0 (0 = all available cores)')
    workers = min(len(symbols), available, WORKERS or available)
    print('VALIDATION')

    features = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_validation_job, sym): sym for sym in symbols}
        for future in as_completed(futures):
            sym, symbol_features, output = future.result()
            features[sym] = symbol_features
            print(f'VALIDATION {sym}: {output}', flush=True)
    return features


def _validated_qlike(sym, name, estimator, experiment):
    """QLIKE for this exact *validation* configuration, never from held-out test."""
    tuning_path = ROOT / 'reports' / 'tuning' / f'{sym}_tuning.xlsx'
    grid = TUNING_GRIDS.get(name)
    if grid:
        if not tuning_path.exists():
            raise FileNotFoundError(f'{sym}/{name}: tuning workbook missing: {tuning_path}')
        with pd.ExcelFile(tuning_path) as book:
            if name not in book.sheet_names:
                raise ValueError(f'{sym}/{name}: no sheet in {tuning_path}')
            sheet = pd.read_excel(book, sheet_name=name)
        if 'Features' not in sheet or 'QLIKE' not in sheet:
            raise ValueError(f'{sym}/{name}: missing Features or QLIKE in tuning sheet')
        # Historical experiment aliases; exact feature choice must match.
        aliases = {'HAR-X': 'Baseline', 'HAR-X-ALL': 'Baseline + all',
                   'All': 'Baseline + all', 'HAR-X-All': 'Baseline + all'}
        canonical = lambda value: aliases.get(str(value), str(value))
        rows = sheet.loc[sheet['Features'].map(canonical).eq(canonical(experiment))].copy()
        params = estimator.get_params(deep=True)
        for param in grid:
            if param not in rows.columns:
                raise ValueError(f'{sym}/{name}: tuning sheet missing parameter {param}')
            expected = params[param]
            values = pd.to_numeric(rows[param], errors='coerce')
            rows = rows.loc[np.isclose(values, float(expected), rtol=1e-7, atol=1e-10)]
        qlike = pd.to_numeric(rows['QLIKE'], errors='coerce').dropna()
        if qlike.empty:
            raise ValueError(f'{sym}/{name}: no matching validation row for '
                             f'features={experiment}, parameters={ {key: params[key] for key in grid} }')
        return float(qlike.min())

    report_path = ROOT / 'reports' / f'{sym}_results.xlsx'
    if not report_path.exists():
        raise FileNotFoundError(f'Missing validation report: {report_path}')
    with pd.ExcelFile(report_path) as book:
        if name not in book.sheet_names:
            raise ValueError(f'{sym}: validation report missing sheet {name}')
        rows = pd.read_excel(book, sheet_name=name)
    aliases = {'HAR-X': 'Baseline', 'HAR-X-ALL': 'Baseline + all',
               'All': 'Baseline + all', 'HAR-X-All': 'Baseline + all'}
    canonical = lambda value: aliases.get(str(value), str(value))
    rows = rows.loc[rows['Model'].map(canonical).eq(canonical(experiment))]
    qlike = pd.to_numeric(rows['QLIKE'], errors='coerce').dropna()
    if qlike.empty:
        raise ValueError(f'{sym}/{name}: no validation QLIKE for {experiment}')
    return float(qlike.min())


def _save_selected_models(sym, fitted_models, selected_names):
    """Commit only selected fitted estimators for Live; remove old HAR/joblib."""
    model_dir = ROOT / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    # Write new models before removing old ones, so a failed write keeps old models.
    for name in selected_names:
        estimator, features, experiment, trained_until = fitted_models[name]
        target = model_dir / f'{sym}_{name}.joblib'
        temporary = model_dir / f'.{sym}_{name}.pending.joblib'
        try:
            joblib.dump({'model': estimator, 'features': features,
                         'experiment': experiment, 'trained_until': trained_until}, temporary)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
        paths[target] = temporary
    for target, temporary in paths.items():
        temporary.replace(target)
    # Live reads all sym_*.joblib; stale model files must not reappear.
    for path in model_dir.glob(f'{sym}_*.joblib'):
        if path not in paths:
            path.unlink()


def run_test():
    """Test configured models; save only 2 best by validation QLIKE for Live."""
    selected = globals().get('ENSEMBLES_FEATURES', {})
    algorithms = ALGORITHMS_TEST
    print('TEST')
    test_results = {}
    for sym in SYMBOLS:
        test_results[sym] = {}
        models = algorithms[sym] if sym in algorithms and isinstance(algorithms[sym], dict) else algorithms
        choices = selected.get(sym, {})
        if not models or any(name not in choices for name in models):
            raise ValueError(f'{sym}: specify ENSEMBLES_FEATURES[{sym!r}] for each model '
                             f'(available: {list(models)}) before running test')
        # Selection uses development data only, before examining test results.
        ranks = sorted(
            (( _validated_qlike(sym, name, model, choices[name]), name) for name, model in models.items()),
            key=lambda item: (item[0], item[1])
        )
        selected_names = [name for _, name in ranks[:2]]
        candles = data.Data(sym, INTERVALS)
        candles.load_data(sym)
        fitted_models = {}
        for model_name, model in models.items():
            experiment = choices[model_name]
            estimator = VolatilityEstimator(candles, sym, model_name, clone(model))
            summary, measured = estimator.run(
                intervals=INTERVALS, stage='test', selected_experiment=experiment)
            test_results[sym][model_name] = (summary, measured)
            if model_name in selected_names:
                # Exact training feature list and cutoff are recorded by heldout_test.
                fitted_models[model_name] = (
                    estimator.model, estimator.fitted_features,
                    experiment, estimator.trained_until,
                )
        output = export_test_report(sym, test_results[sym], ROOT / 'reports')
        _save_selected_models(sym, fitted_models, selected_names)
        print(f'TEST {sym}: {output}; LIVE MODELS {selected_names}', flush=True)
    figures.fig5(test_results)


def _tuning_reference(sym, model_name):
    """Table 5 benchmark: best validation metric per algorithm and symbol."""
    reference_file = ROOT / 'reports' / f'{sym}_results.xlsx'
    if not reference_file.is_file():
        return None

    # No report or algorithm sheet means there is no benchmark to filter by.
    with pd.ExcelFile(reference_file) as workbook:
        if model_name not in workbook.sheet_names:
            return None
        reference = pd.read_excel(workbook, sheet_name=model_name)

    required = {'Model', 'RMSE', 'QLIKE'}
    if not required.issubset(reference.columns):
        raise ValueError(f'Missing {required - set(reference.columns)} columns in {reference_file}, sheet {model_name}')

    # Table 5 selects minima independently for each metric, excluding Naive.
    reference = reference.loc[reference['Model'].ne('Naive')]
    values = reference[['RMSE', 'QLIKE']].apply(pd.to_numeric, errors='coerce').min()
    if not values.notna().all():
        raise ValueError(f'Invalid Table 5 reference metrics for {sym}/{model_name}: {reference_file}')
    return {'RMSE': float(values['RMSE']), 'QLIKE': float(values['QLIKE'])}


def _tuning_job(sym, model_name, book_lock):
    """Full walk-forward grid search for one (symbol, algorithm) pair."""
    logger = setup_logger(f'{sym}_{model_name}', log_dir=str(ROOT / 'logs' / 'tuning'))
    reference = _tuning_reference(sym, model_name)
    output_dir = ROOT / 'reports' / 'tuning'
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f'{sym}_tuning.xlsx'

    # Prevent nested parallelism; each task already occupies its own process.
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    threadpool_limits(limits=1)

    # Read the latest worksheet while holding the shared symbol lock.
    with book_lock:
        try:
            results = read_tuning_sheet(output, model_name)
        except Exception:
            logger.exception('Cannot read previous tuning results: %s [%s]', output, model_name)
            raise
    completed = {str(row['RunKey']) for row in results if pd.notna(row.get('RunKey'))}

    candles = data.Data(sym, INTERVALS)
    candles.load_data(sym)
    successful = 0
    failed = 0

    for params in ParameterGrid(TUNING_GRIDS[model_name]):
        key = json.dumps(params, sort_keys=True, separators=(',', ':'))
        if key in completed:
            continue
        t0 = time.monotonic()
        try:
            model = clone(ALGORITHMS_VALIDATION[model_name]).set_params(**params)
            # Forest must not spawn further workers inside this worker.
            if model_name == 'Forest':
                model.set_params(n_jobs=1)
            estimator = VolatilityEstimator(candles, sym, model_name, model)
            summary, _ = estimator.run(intervals=INTERVALS)
            if summary.empty:
                raise RuntimeError('Estimator returned no validation results')

            rows = []
            for _, row in summary.iterrows():
                rows.append({'RunKey': key, 'Algorithm': model_name, 'Features': row['Model'], **params,
                             'RMSE': row['RMSE'], 'QLIKE': row['QLIKE']})
            # Serialize the complete read-modify-write cycle across algorithms
            # sharing this symbol's workbook. Model fitting stays parallel.
            with book_lock:
                append_tuning_rows(output, model_name, rows)
            completed.add(key)
            successful += 1
            for row in rows:
                if reference is None:
                    logger.info('RESULT | %s | %s | params=%s | Features=%s | RMSE=%.6f | QLIKE=%.6f | seconds=%.1f',
                                sym, model_name, key, row['Features'], row['RMSE'], row['QLIKE'],
                                time.monotonic()-t0)
                    continue

                better_rmse = row['RMSE'] < reference['RMSE']
                better_qlike = row['QLIKE'] < reference['QLIKE']
                if better_rmse or better_qlike:
                    logger.info('IMPROVED | %s | %s | params=%s | Features=%s | RMSE=%.6f | QLIKE=%.6f | better=%s | seconds=%.1f',
                                sym, model_name, key, row['Features'], row['RMSE'], row['QLIKE'],
                                ','.join(metric for metric, improved in (('RMSE', better_rmse), ('QLIKE', better_qlike)) if improved),
                                time.monotonic()-t0)
        except KeyboardInterrupt:
            logger.warning('INTERRUPTED | %s | %s | params=%s', sym, model_name, key)
            raise
        except Exception:
            failed += 1
            logger.exception('ERROR | %s | %s | params=%s', sym, model_name, key)

    # Log all results without a reference; otherwise only improvements and errors.
    return sym, model_name, successful, failed, str(output)


def tune_hyperparameters():
    jobs = [(sym, model_name) for sym in SYMBOLS for model_name in TUNING_GRIDS]
    unknown_models = set(TUNING_GRIDS) - set(ALGORITHMS_VALIDATION)
    if unknown_models:
        raise ValueError(f'Missing MODELS entries for: {sorted(unknown_models)}')
    if not jobs:
        print('No tuning jobs configured.')
        return

    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
    workers = min(len(jobs), available, WORKERS or available)
    print(f'Tuning: {len(jobs)} jobs, {workers} parallel processes. Logs: logs/tuning/; Excel: reports/tuning/')

    output_dir = ROOT / 'reports' / 'tuning'
    output_dir.mkdir(parents=True, exist_ok=True)
    # Import existing per-algorithm workbooks before starting any workers.
    # The originals are kept as backups; reruns resume from the merged sheets.
    for sym in SYMBOLS:
        imported = migrate_tuning_workbooks(output_dir, sym, list(TUNING_GRIDS))
        if imported:
            print(f'MIGRATED {sym}: {", ".join(imported)} -> {sym}_tuning.xlsx', flush=True)

    # One lock per symbol: BTC and ETH write independently.
    with Manager() as manager:
        locks = {sym: manager.Lock() for sym in SYMBOLS}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            future_jobs = {pool.submit(_tuning_job, sym, model_name, locks[sym]): (sym, model_name)
                           for sym, model_name in jobs}
            for future in as_completed(future_jobs):
                sym, model_name = future_jobs[future]
                try:
                    _, _, done, failures, output = future.result()
                    print(f'FINISHED {sym} {model_name}: completed={done}, errors={failures}; {output}', flush=True)
                except Exception as exc:
                    print(f'FAILED {sym} {model_name}: {exc}. See logs/tuning/{sym}_{model_name}.log', flush=True)



if __name__ == '__main__':
    while True:
        try:
            main()
            break
        except data.RestartException:
            continue
        except KeyboardInterrupt:
            break
