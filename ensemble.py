"""Parallel weight-grid ensemble walk-forward validation.

Import run_ensembles() from main.py. It deliberately does not run tests,
change configuration, or modify the existing validation workflow.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product, combinations
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from threadpoolctl import threadpool_limits

import config
import data
from reporting import export_validation_report
from volatility.features import prepare_features, DOW_FEATURES
from volatility.volest import VolatilityEstimator


def _ensemble_groups(model_names):
    """All unordered pairs plus one full ensemble, derived from config.

    For two models the full ensemble coincides with the only pair, so it is
    not duplicated.  Three-model full ensembles retain the 0.1 weight grid;
    with four or more members the full ensemble uses equal weights.
    """
    names = tuple(model_names)
    if len(names) < 2:
        raise ValueError('At least two algorithms are required for ensembles')
    if len(set(names)) != len(names):
        raise ValueError('Duplicate algorithm names')
    groups = {"+".join(pair): pair for pair in combinations(names, 2)}
    if len(names) > 2:
        # An Excel worksheet name cannot exceed 31 characters.
        groups[f'All_{len(names)}'] = names
    return groups


def _feature_sets():
    har = ['rv_1', 'rv_7', 'rv_30']
    baseline = ['rv_1', 'rv_7', 'dvol', *DOW_FEATURES]
    return {
        'HAR': har,
        'HAR-D': ['rv_1', 'rv_7', 'dvol'],
        'HAR-X': baseline,
        'HAR-X-All': baseline + [
            'vol_D', 'vol_W', 'ret_D', 'ret_W',
            'prank_1', 'prank_7', 'prank_30',
        ],
    }


def _configured_models(symbol):
    """Fail explicitly if symbol-specific choices are not supplied."""
    algorithms = getattr(config, 'ALGORITHMS_TEST', None)
    selected = getattr(config, 'ENSEMBLES_FEATURES', None)
    if not isinstance(algorithms, dict) or symbol not in algorithms or not isinstance(algorithms[symbol], dict):
        raise ValueError(
            f"ALGORITHMS_TEST must be keyed by symbol: ALGORITHMS_TEST[{symbol!r}] = "
            "{'Huber': ..., 'ElNet': ..., ...}"
        )
    if not isinstance(selected, dict) or symbol not in selected or not isinstance(selected[symbol], dict):
        raise ValueError(f"Set ENSEMBLES_FEATURES[{symbol!r}] for every ensemble constituent")

    models, feature_names = algorithms[symbol], selected[symbol]
    specs = _feature_sets()
    for name in models:
        if name not in models:
            raise ValueError(f'{symbol}: missing model ALGORITHMS_TEST[{symbol!r}][{name!r}]')
        if name not in feature_names or feature_names[name] not in specs:
            raise ValueError(
                f'{symbol}/{name}: TEST_FEATURES must name one of {list(specs)}; '
                f'got {feature_names.get(name)!r}'
            )
        if not hasattr(models[name], 'fit') or not hasattr(models[name], 'predict'):
            raise TypeError(f'{symbol}/{name}: not a sklearn estimator')
    if len(models) < 2:
        raise ValueError(f'{symbol}: at least two configured algorithms are required')
    return models, feature_names


def _limit_parallel_threads():
    for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                 'NUMEXPR_NUM_THREADS'):
        os.environ[name] = '1'
    threadpool_limits(limits=1)


def _weight_grid(n_models, steps=10):
    """Pairs/triples: 0.1 grid. Larger ensembles: one equal-weight vector."""
    if n_models > 3:
        yield (1.0 / n_models,) * n_models
        return
    if n_models < 2:
        raise ValueError('An ensemble needs at least two models')
    if not isinstance(steps, int) or steps < 1:
        raise ValueError('steps must be a positive integer')
    # Integer arithmetic guarantees exact sums and no floating-point duplicates.
    for parts in product(range(steps + 1), repeat=n_models - 1):
        remainder = steps - sum(parts)
        if remainder >= 0:
            yield tuple(v / steps for v in (*parts, remainder))


def _weight_label(model_names, weights):
    return ' | '.join(f'{name}:{weight:.3f}' for name, weight in zip(model_names, weights))


def _validate_ensemble(symbol, ensemble_name, model_names, models, choices):
    """One worker = one symbol/ensemble; evaluate every weight vector per fold."""
    _limit_parallel_threads()
    candles = data.Data(symbol, config.INTERVALS)
    candles.load_data(symbol)
    frame = prepare_features(
        candles, symbol, config.INTERVALS, timeframe='60', with_target=True
    )
    dev = frame.loc[frame.index < pd.Timestamp(config.TEST_START)]
    if dev.empty:
        raise ValueError(f'{symbol}: no validation observations')

    specs = _feature_sets()
    har_features = specs['HAR']
    weight_vectors = list(_weight_grid(len(model_names)))
    monthly_by_weight = {weights: [] for weights in weight_vectors}
    start_val = dev.index[0].normalize() + pd.offsets.MonthBegin(12)

    while True:
        end_val = start_val + pd.offsets.MonthEnd(1) + pd.Timedelta(hours=23)
        if end_val > dev.index[-1]:
            break
        train = dev.loc[dev.index < start_val].iloc[:-24]
        val = dev.loc[start_val:end_val]
        if train.empty or val.empty:
            raise ValueError(f'{symbol}/{ensemble_name}: empty month, {start_val}')

        predictions = []
        train_predictions = []
        # Fit each constituent exactly once per monthly fold, not per weights.
        for name in model_names:
            cols = specs[choices[name]]
            estimator = clone(models[name])
            # Avoid nested parallelism when ensembles run in worker processes.
            if hasattr(estimator, 'get_params') and 'n_jobs' in estimator.get_params():
                estimator.set_params(n_jobs=1)
            estimator.fit(train[cols], train['target'])
            predictions.append(np.asarray(estimator.predict(val[cols]), dtype=float))
            train_predictions.append(np.asarray(estimator.predict(train[cols]), dtype=float))
        validation_matrix = np.vstack(predictions)
        training_matrix = np.vstack(train_predictions)

        # Shared OLS HAR benchmark for Win Rate/Change, as in the prior module.
        har = LinearRegression().fit(train[har_features], train['target'])
        har_pred = har.predict(val[har_features])

        for weights in weight_vectors:
            w = np.asarray(weights, dtype=float)
            ensemble_pred = w @ validation_matrix
            ensemble_train = w @ training_matrix
            train_rmse = mean_squared_error(train['target'], ensemble_train) ** 0.5
            row = VolatilityEstimator.score_month(
                val['target'], ensemble_pred, har_pred, val['rv_1'], train_rmse
            )
            row['Validation Start'] = val.index[0]
            row['Validation End'] = val.index[-1]
            monthly_by_weight[weights].append(row)
        start_val += pd.offsets.MonthBegin(1)

    summaries = []
    for weights in weight_vectors:
        months = monthly_by_weight[weights]
        if not months:
            raise ValueError(f'{symbol}/{ensemble_name}: no complete validation months')
        label = _weight_label(model_names, weights)
        summary = VolatilityEstimator.summarize(pd.DataFrame(months), label)
        summary['Features'] = ' | '.join(f'{name}: {choices[name]}' for name in model_names)
        summary['Members'] = ' + '.join(model_names)
        summaries.append(summary)
    return symbol, ensemble_name, pd.DataFrame(summaries).sort_values('RMSE').reset_index(drop=True)


def _read_existing_results(path, groups):
    """Preserve completed sheets relevant to the current config."""
    if not path.exists():
        return {}
    with pd.ExcelFile(path) as book:
        return {
            sheet: pd.read_excel(book, sheet_name=sheet)
            for sheet in groups
            if sheet in book.sheet_names
        }


def run_ensembles():
    """Run configuration-derived groups in parallel and export per-symbol workbooks.

    All workbook writes occur in the parent process, so no file lock is needed.
    Each ensemble sheet contains all weight combinations; Validation keeps the best RMSE and QLIKE rows.
    New results are saved immediately as each ensemble job finishes.
    """
    symbols = list(config.SYMBOLS)
    configured = {symbol: _configured_models(symbol) for symbol in symbols}
    groups = {symbol: _ensemble_groups(configured[symbol][0]) for symbol in symbols}
    tasks = [
        (symbol, name, names, configured[symbol][0], configured[symbol][1])
        for symbol in symbols
        for name, names in groups[symbol].items()
    ]
    if not tasks:
        print('No ensemble jobs configured.')
        return {}
    available = (len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity')
                 else (os.cpu_count() or 1))
    limit = getattr(config, 'WORKERS', getattr(config, 'TUNING_WORKERS', 0))
    if not isinstance(limit, int) or limit < 0:
        raise ValueError('WORKERS must be an integer >= 0 (0 = all available cores)')
    workers = min(available, len(tasks), limit or available)
    out_dir = Path(config.ROOT) / 'reports' / 'ensembles'
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        sym: _read_existing_results(out_dir / f'{sym}_ensembles.xlsx', groups[sym])
        for sym in symbols
    }
    failures = []
    print(f'Ensembles: {len(tasks)} jobs, {workers} parallel processes', flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_validate_ensemble, *task): (task[0], task[1])
                   for task in tasks}
        for future in as_completed(futures):
            symbol, name = futures[future]
            try:
                _, _, summary = future.result()
                results[symbol][name] = summary
                # The parent process is the *only* workbook writer.
                path = export_validation_report(
                    symbol, results[symbol], out_dir, suffix='ensembles', selection='both'
                )
                row = summary.iloc[0]
                print(f'FINISHED {symbol} {name}: {len(summary)} weight combinations; '
                      f'best RMSE={row["RMSE"]:.6f}; QLIKE={row["QLIKE"]:.6f}; '
                      f'weights={row["Model"]}; {path}', flush=True)
            except Exception as exc:
                failures.append((symbol, name, exc))
                print(f'FAILED {symbol} {name}: {exc}', flush=True)
    if failures:
        details = '; '.join(f'{sym}/{name}: {exc}' for sym, name, exc in failures)
        raise RuntimeError(f'{len(failures)} ensemble jobs failed: {details}')
    return {sym: out_dir / f'{sym}_ensembles.xlsx' for sym in symbols}
