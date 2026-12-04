"""Choose, persist and reload validation-selected test configurations.

Selection never reads held-out test metrics. Tuned estimators use the complete
walk-forward tuning grid; estimators without a grid use unrounded validation CSV.
"""

import config
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid
from sklearn.base import clone
from config import OVERWRITE_RESULTS, ALGORITHMS_VALIDATION, EXPERIMENT_SUFFIX
from utils.rv_correction import correction_identity
from utils.fold_checkpoint import _jsonable

from utils.excel_utils import read_tuning_sheet
from volatility.features import EXPERIMENTS

EXPERIMENTS = tuple(EXPERIMENTS)


def run_key(params, context):
    """Stable tuning run identity: symbol/feature data is not hashed."""
    return json.dumps({'context': context, 'params': params},
                      sort_keys=True, separators=(',', ':'), allow_nan=False)


def tuning_run_key(model_name, resolution, params, dataset=None):
    """Identify a trial by the *effective* ALGORITHMS_VALIDATION parameters.

    A new trial grid value creates a new row; changing another algorithm does
    not invalidate previously evaluated trials for this algorithm.
    """
    estimator = clone(ALGORITHMS_VALIDATION[model_name]).set_params(**params)
    context = {
        'floor_policy':'available_target_min_v1', **correction_identity(),
        'resolution': str(resolution),
        'algorithm': str(model_name), 'dataset': dataset,
        'model_class': f'{type(estimator).__module__}.{type(estimator).__qualname__}',
        'effective_params': _jsonable(estimator.get_params(deep=True)),
    }
    return run_key(params, context)


def selection_context(*, resolution, feature_schema, intervals, estimators,
                      test_start, grids, model_names, dataset=None):
    """Document the settings that affect training and must match at test time."""
    return {
        'floor_policy':'available_target_min_v1', **correction_identity(),
        'resolution': str(resolution),
        'feature_schema': str(feature_schema), 'dataset':dataset,
        'volatility_intervals': list(intervals),
        'volatility_estimators': list(estimators),
        'validation_cutoff': str(test_start),
        'policy': [config.TUNING_MODE, config.TUNING_TOLERANCES, config.TUNING_MANUAL],
        'tuning_grids': {name: grids[name] for name in sorted(model_names) if name in grids},
        'algorithm_templates': {
            name: {
                'model_class': f'{type(ALGORITHMS_VALIDATION[name]).__module__}.'
                               f'{type(ALGORITHMS_VALIDATION[name]).__qualname__}',
                'params': _jsonable(ALGORITHMS_VALIDATION[name].get_params(deep=True)),
            }
            for name in sorted(model_names)
        },
    }


def best_path(root, symbol, resolution):
    return Path(root) / 'reports' / 'tuning' / f'{symbol}_{resolution}_best.json'


def _read_validation_metrics(root, symbol, resolution, model_names, dataset):
    """Use unrounded predictions to choose the feature set of untuned models."""
    # Read untuned validation only. Tuned predictions live in the standard
    # publication directory and MUST NOT overwrite the selection benchmark.
    path = (Path(root) / 'data' / 'predictions' / 'baseline'
            / f'{symbol}_{resolution}_validation{EXPERIMENT_SUFFIX}.csv')
    if not path.is_file():
        raise FileNotFoundError(
            f'Missing validation predictions: {path}. Run validation at {resolution}m first.'
        )
    from utils.export_state import read_state
    state = read_state(path.with_name(path.name + '.state.json')) or {}
    if state.get('dataset') != dataset:
        raise ValueError('Baseline validation data changed. Run validation before tuning.')
    expected = correction_identity()
    if any(state.get(key) != expected.get(key) for key in ('rv_correction','ratio_edges')):
        raise ValueError(f'Correction settings changed. Run baseline validation before using {path}')
    from utils.forecast_metrics import pooled_tables, METRICS
    parts = {}
    for chunk in pd.read_csv(path, usecols=['model','features','forecast_time','target_time','target_rv','prediction'],
                             chunksize=150000):
        for key, block in chunk.loc[chunk.model.isin(model_names)].groupby(['model','features']):
            parts.setdefault(key,[]).append(block)
    return pooled_tables(parts,'Validation')[METRICS]


def choose(rows, mode, model, feature, manual=None):
    labels = ['MAE', 'RMSE', 'Absolute Bias', 'QLIKE']
    tol = np.array([config.TUNING_TOLERANCES[k] for k in labels[:3]])
    if not np.all(np.isfinite(tol) & (tol > 0)):
        raise ValueError('Tuning tolerances must be finite and positive')
    values = np.array([[r['MAE (pp)'],r['RMSE (pp)'],abs(r['Bias (pp)']),r['QLIKE']] for r in rows])
    if not np.isfinite(values).all():
        raise ValueError(f'Invalid tuning metrics for {model}/{feature}')
    minima = values.min(axis=0)
    gaps = values-minima
    for j in (0,1,3):
        gaps[:,j] = 100*gaps[:,j]/minima[j] if minima[j] else np.where(gaps[:,j]==0,0,np.inf)
    excess = np.maximum(gaps[:,:3]/tol-1,0).sum(axis=1)
    eligible = np.isclose(excess,0,atol=1e-12)
    ranks = pd.DataFrame(values).rank(method='min').to_numpy(dtype=int)
    for i,row in enumerate(rows):
        for j,label in enumerate(labels):
            unit = 'pp' if j==2 else '%'
            row[f'{label} Gap ({unit})'] = gaps[i,j]
            row[f'{label} Rank'] = ranks[i,j]
        row['Eligible'] = bool(eligible[i])
        row['Pareto Optimal'] = not ((values<=values[i]).all(axis=1) & (values<values[i]).any(axis=1)).any()
        row['Selection Reason'] = 'Alternative'
    if mode=='manual':
        pool = [i for i,r in enumerate(rows) if r is manual]
        if not pool:
            raise ValueError(f'Missing manual choice for {model}/{feature}')
        reason = 'Manual'
    elif mode=='multicriteria':
        pool = np.flatnonzero(eligible if eligible.any() else np.isclose(excess,excess.min(),rtol=1e-12,atol=1e-12))
        reason = 'Eligible: minimum QLIKE' if eligible.any() else 'Minimum normalized excess'
    elif mode in ('mae','rmse','qlike'):
        j = labels.index(mode.upper())
        pool = np.flatnonzero(values[:,j]==minima[j])
        reason = 'Minimum '+mode.upper()
    else:
        raise ValueError(f'Unknown tuning mode: {mode}')
    winner = rows[min(pool,key=lambda i:values[i,3])]
    winner.update(Selected=True, **{'Selection Reason':reason})
    return winner


def rank_grid(records, model, resolution, grid, dataset=None):
    keys = {tuning_run_key(model, resolution, p, dataset): p for p in ParameterGrid(grid)}
    winners = []
    for row in records:
        row.update(Selected=False, Eligible=False, **{'Selection Reason':'Outside current grid'})
    for feature in EXPERIMENTS:
        rows = sorted((r for r in records if r['Features']==feature and r['RunKey'] in keys),
                      key=lambda r:r['RunKey'])
        if len(rows)!=len(keys) or {r['RunKey'] for r in rows} != set(keys):
            raise ValueError(f'Incomplete grid for {model}/{feature}. Resume tuning.')
        wanted = config.TUNING_MANUAL.get(model,{}).get(feature)
        manual = next((r for r in rows if keys[r['RunKey']]==wanted),None)
        winner = choose(rows, config.TUNING_MODE, model, feature, manual)
        winners.append((winner,keys[winner['RunKey']]))
    return winners


def _tuned_best(root, symbol, resolution, model, grid, context):
    path = Path(root)/'reports'/'tuning'/f'{symbol}_{resolution}_tuning.xlsx'
    winners = rank_grid(read_tuning_sheet(path,model),model,resolution,grid,context["dataset"])
    return select_specification(model,winners,'tuning')


def select_specification(model, winners, source):
    metrics = ['MAE (pp)','RMSE (pp)','Bias (pp)','Median AE (pp)','QLIKE']
    specs = {r['Features']:{'params':params, **{k:r[k] for k in metrics},
                             'Selection Reason':r.get('Selection Reason','Estimator defaults')}
             for r,params in winners}
    rows = [dict(r) for r,_ in winners]
    # Manual overrides specify parameters within each feature set.
    mode = 'multicriteria' if config.TUNING_MODE=='manual' else config.TUNING_MODE
    row = choose(rows,mode,model,'feature selection')
    return {**specs[row['Features']], 'features':row['Features'],'specifications':specs,
            'Selection Reason':row['Selection Reason'],'validation_qlike':row['QLIKE'],'selected_from':source}


def build_best_selection(*, root, symbol, resolution, model_names, grids,
                         feature_schema, intervals, estimators, test_start, dataset=None):
    """Require a full tuned grid and choose minimum validation QLIKE per model."""
    model_names = list(model_names)
    context = selection_context(
        resolution=resolution, feature_schema=feature_schema,
        intervals=intervals, estimators=estimators,
        test_start=test_start, grids=grids, model_names=model_names, dataset=dataset,
    )
    untuned = [name for name in model_names if name not in grids]
    validation = (_read_validation_metrics(root, symbol, resolution, untuned,dataset)
                  if untuned else None)
    selected = {}
    for model in model_names:
        if model in grids:
            selected[model] = _tuned_best(root, symbol, resolution, model,
                                          grids[model], context)
        else:
            rows = validation.loc[(validation.Estimator==model) & validation.Features.isin(EXPERIMENTS)]
            if set(rows.Features)!=set(EXPERIMENTS):
                raise ValueError(f'Incomplete validation for {model}')
            selected[model] = select_specification(model,[(r,{}) for r in rows.to_dict('records')],'validation_csv')

    return {
        'symbol': symbol,
        'context': context,
        'selection_metric': 'validation_grid_floor_v3',
        'models': selected,
    }


def _write_selection_json(path, payload):
    if not OVERWRITE_RESULTS and path.is_file():
        try:
            with path.open(encoding='utf-8') as handle:
                if json.load(handle) == payload:
                    return
        except (OSError, ValueError):
            pass
    fd, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.stem}_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def save_best_selection(payload, root, symbol, resolution):
    """Publish the complete state before publishing its readable summary."""
    path = best_path(root, symbol, resolution)
    path.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        'models': {
            name: {key: row[key] for key in ('features', 'params', 'Selection Reason')}
            for name, row in payload['models'].items()
        }
    }
    _write_selection_json(path.with_name(f'.{path.stem}.state.json'), payload)
    _write_selection_json(path, summary)
    return path


def load_best_selection(*, root, symbol, resolution, model_names, grids,
                        feature_schema, intervals, estimators, test_start, dataset=None):
    """Fail closed if an existing JSON was produced for different inputs."""
    path = best_path(root, symbol, resolution)
    state = path.with_name(f'.{path.stem}.state.json')
    if state.is_file():
        path = state
    if not path.is_file():
        raise FileNotFoundError(f'No validated test configuration: {path}. Run tuning first.')
    with path.open(encoding='utf-8') as handle:
        payload = json.load(handle)
    expected = selection_context(
        resolution=resolution, feature_schema=feature_schema,
        intervals=intervals, estimators=estimators, test_start=test_start,
        grids=grids, model_names=model_names, dataset=dataset,
    )
    # Only estimator defaults and searched hyperparameter values invalidate
    # the stored selection. Informational context such as source/schema dates
    # must not cause an automatic retune under the params-only cache policy.
    stored = payload.get('context')
    identity = ('dataset','volatility_intervals','volatility_estimators','feature_schema','rv_correction', 'ratio_edges', 'resolution', 'tuning_grids', 'algorithm_templates', 'policy', 'validation_cutoff')
    if (payload.get('symbol') != symbol or not isinstance(stored, dict)
            or any(stored.get(key) != expected.get(key) for key in identity)):
        raise ValueError(f'Outdated/incompatible test configuration: {path}. Rerun tuning.')
    if payload.get('selection_metric') != 'validation_grid_floor_v3':
        raise ValueError(f'Unexpected selection metric in {path}')
    models = payload.get('models')
    if not isinstance(models, dict) or set(models) != set(model_names):
        raise ValueError(f'Model list has changed since tuning: {path}. Rerun tuning.')
    for name, row in models.items():
        if not isinstance(row, dict) or row.get('features') not in EXPERIMENTS:
            raise ValueError(f'{name}: unknown saved feature set in {path}')
        if not isinstance(row.get('params'), dict):
            raise ValueError(f'{name}: invalid saved parameters in {path}')
        if name not in grids and row['params']:
            raise ValueError(f'{name}: unexpected tuned parameters for an untuned model')
        try:
            score = float(row['validation_qlike'])
        except (KeyError, ValueError, TypeError):
            raise ValueError(f'{name}: invalid validation QLIKE in {path}') from None
        if not np.isfinite(score):
            raise ValueError(f'{name}: invalid validation QLIKE in {path}')
    return payload
