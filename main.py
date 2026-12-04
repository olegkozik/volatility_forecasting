from sklearn.base import clone
from pathlib import Path
from hashlib import sha256
import json
import os
import shutil
import tempfile
import time
from sklearn.model_selection import ParameterGrid
import pandas as pd
import numpy as np
import joblib
from config import *
from utils.excel_utils import read_tuning_sheet, append_tuning_rows, _atomic_update_tuning_sheet
from utils.forecast_metrics import pooled_tables, flat_metrics, REPORT_SCHEMA, required_report_sheets
from utils.rv_correction import correction_identity
from utils.prediction_history import prediction_rows
from data import Data, RestartException
from volatility.volest import VolatilityEstimator
from volatility.features import prepare_features
import figures
from reporting import (finalize_validation_overview,
                       export_test_report)
from utils.prediction_history import history_writer
from utils.fold_checkpoint import _jsonable, frame_digest
from utils.export_state import is_current, write_state, read_state
from utils.tuning_selection import (
    EXPERIMENTS, rank_grid, tuning_run_key, selection_context, build_best_selection,
    save_best_selection, load_best_selection, select_specification,
)

# Informational label recorded in tuning Excel/JSON, not a cache key.
# For non-parameter changes affecting results, use OVERWRITE_RESULTS=True.
TUNING_FEATURE_SCHEMA = "forward_weekday_shares_multires_v2"


def _development_digest(frame):
    development = frame.loc[frame.index + pd.Timedelta(hours=24) < pd.Timestamp(TEST_START)]
    components = [frame_digest(development), INTERVALS, ESTIMATORS, TEST_START, TARGET_TRANSFORM,
                  sha256(Path(prepare_features.__code__.co_filename).read_bytes()).hexdigest()]
    return sha256(json.dumps(components).encode()).hexdigest()


def _publication_fingerprint(sym, resolution, stage, model_name, model,
                             selected_experiment=None):
    """Identify predictions and their active postprocessing configuration."""
    context = {
        **correction_identity(), 'prediction_schema': 5,
        'symbol': str(sym), 'resolution': str(resolution), 'stage': stage,
        'algorithm': model_name,
        'model_class': f'{type(model).__module__}.{type(model).__qualname__}',
        'params': _jsonable(model.get_params(deep=True)),
        'selected_experiment': selected_experiment,
    }
    payload = json.dumps(context, sort_keys=True, separators=(',', ':'),
                         ensure_ascii=True, allow_nan=False)
    return sha256(payload.encode('utf-8')).hexdigest()


def main():
    if EXPERIMENT_ID:
        print(f'Experiment {EXPERIMENT_ID}: {EXPERIMENT_ROOT}', flush=True)
    for resolution in RESOLUTION_INTERVALS:
        print(f'\n=== VALIDATION RESOLUTION {resolution}m ===', flush=True)
        if VALIDATION:
            run_validation(resolution)
        if TUNING:
            tune_hyperparameters(resolution)
            # Re-run validation with the *chosen* tuned configuration, so
            # prediction CSV and validation workbook match the test models.
            # All monthly folds are individually checkpointed.
            run_validation(resolution, selected=True)
        if TEST:
            run_test(resolution)


def _merge_prediction_parts(sym, resolution, stage, model_names, directory=None):
    """Rebuild one long-form CSV from completed algorithm parts atomically."""
    directory = (Path(directory) if directory is not None
                 else EXPERIMENT_ROOT / 'data' / 'predictions')
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'{sym}_{resolution}_{stage}{EXPERIMENT_SUFFIX}.csv'
    fd, name = tempfile.mkstemp(dir=directory, prefix=f'.{target.stem}_', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as dest:
            for i, model_name in enumerate(model_names):
                part = _algorithm_csv_part(sym, resolution, stage, model_name, directory)
                if not part.is_file():
                    raise FileNotFoundError(f'Missing completed predictions for {model_name}: {part}')
                with part.open('rb') as source:
                    if i:
                        source.readline()  # one common CSV header
                    shutil.copyfileobj(source, dest, length=1024 * 1024)
            dest.flush()
            os.fsync(dest.fileno())
        os.replace(name, target)
    finally:
        if os.path.exists(name):
            os.unlink(name)
    return target


def _algorithm_csv_part(sym, resolution, stage, algorithm, directory=None):
    directory = (Path(directory) if directory is not None
                 else EXPERIMENT_ROOT / 'data' / 'predictions')
    parts = directory / f'.{stage}_parts'
    legacy = directory / f'_{stage}_parts'
    if not parts.exists() and legacy.is_dir():
        try:
            legacy.rename(parts)
        except FileNotFoundError:
            # Another process may have already migrated this directory.
            if not parts.is_dir():
                raise
    return parts / f'{sym}_{algorithm}_{resolution}_{stage}{EXPERIMENT_SUFFIX}.csv'


def _ensure_prediction_merge(sym, resolution, stage, completed, directory=None, dataset=None):
    """Rebuild aggregate CSV only if its constituent algorithm parts changed.

    completed is an ordered list of (algorithm, checkpoint_fingerprint) pairs.
    An incomplete aggregate is intentional while the next algorithm runs.
    """
    directory = (Path(directory) if directory is not None
                 else EXPERIMENT_ROOT / 'data' / 'predictions')
    output = directory / f'{sym}_{resolution}_{stage}{EXPERIMENT_SUFFIX}.csv'
    state = {**correction_identity(), 'dataset': dataset, 'stage': stage, 'models': [
        {'name': name, 'fingerprint': fingerprint}
        for name, fingerprint in completed
    ]}
    marker = output.with_name(output.name + '.state.json')
    # An existing complete CSV may already contain MORE algorithms than the
    # subset processed so far in this invocation. Do not overwrite that full
    # CSV with successive prefixes just because models were restored in order.
    # Only rebuild when the processed prefix actually changes.
    prior = None if OVERWRITE_RESULTS else read_state(marker)
    if output.is_file() and output.stat().st_size and isinstance(prior, dict):
        prior_models = prior.get('models', [])
        if (prior.get('dataset') == dataset and prior.get('stage') == stage and isinstance(prior_models, list)
                and len(prior_models) >= len(state['models'])
                and prior_models[:len(state['models'])] == state['models']):
            return output, False
    _merge_prediction_parts(sym, resolution, stage,
                            [name for name, _ in completed], directory=directory)
    write_state(marker, state)
    return output, True


def _report_marker(report, stage):
    return report.with_name(f'.{report.stem}.{stage}.state.json')


def run_validation(resolution, *, selected=False):
    """Sequential symbols/models; resume completed months within each model.

    selected=True revalidates the exact best tuned test configurations and
    refreshes forecast CSVs. The original untuned run is required first for
    model selection without a hyperparameter grid.
    """
    # Baseline and tuned validation must NOT publish into the same paths:
    # otherwise each stage invalidates the other's export marker on restart.
    report_dir = EXPERIMENT_ROOT / 'reports'
    report_suffix = REPORT_SUFFIX if selected else f'_validation{EXPERIMENT_SUFFIX}'
    prediction_dir = (EXPERIMENT_ROOT / 'data' / 'predictions' if selected
                      else EXPERIMENT_ROOT / 'data' / 'predictions' / 'baseline')
    results = {}
    for sym in SYMBOLS:
        candles = Data(sym, list(dict.fromkeys(INTERVALS + [resolution])))
        candles.load_data(sym)
        frame = prepare_features(candles, sym, INTERVALS, timeframe=resolution)
        dataset = _development_digest(frame)
        selection = None
        if selected:
            names = _test_algorithm_names(sym)
            selection = load_best_selection(
                root=EXPERIMENT_ROOT, symbol=sym, resolution=resolution,
                model_names=names, grids=TUNING_GRIDS,
                feature_schema=TUNING_FEATURE_SCHEMA,
                intervals=INTERVALS, estimators=ESTIMATORS, test_start=TEST_START, dataset=dataset,
            )['models']
        else:
            names = list(ALGORITHMS_VALIDATION)

        input_digest = (dataset, frame_digest(frame))
        completed = []
        audit = []
        parameters = {}
        report_path = report_dir / f'{sym}_{resolution}{report_suffix}.xlsx'
        for model_name in names:
            print(f'{sym} | {model_name}')
            model = clone(ALGORITHMS_VALIDATION[model_name])
            specs = selection[model_name]['specifications'] if selected else {
                name:{'params':{key:model.get_params()[key] for key in TUNING_GRIDS.get(model_name,{})}}
                for name in EXPERIMENTS}
            parameters[model_name] = {name:entry['params'] for name,entry in specs.items()}
            fingerprint = _publication_fingerprint(sym,resolution,
                'selected_validation' if selected else 'validation',model_name,model,
                [input_digest,parameters[model_name]])
            part = _algorithm_csv_part(
                sym, resolution, 'validation', model_name, directory=prediction_dir)
            marker = part.with_name(part.name + '.state.json')
            state = {
                'stage': 'selected_validation' if selected else 'validation',
                'algorithm': model_name, 'fingerprint': fingerprint,
            }
            saved = read_state(marker) or {}
            current = not OVERWRITE_RESULTS and is_current(marker,{**state,'audit':saved.get('audit',[])},files=[part])
            if not current:
                with history_writer(
                    f'{sym}_{model_name}', 'validation', resolution,
                    directory=part.parent,
                ) as append:
                    groups = {}
                    for experiment, entry in specs.items():
                        key = json.dumps(entry['params'], sort_keys=True)
                        groups.setdefault(key, []).append(experiment)
                    model_audit = []
                    for key, experiments in groups.items():
                        fitted = clone(model).set_params(**json.loads(key))
                        estimator = VolatilityEstimator(candles, sym, model_name, fitted)
                        estimator.run(INTERVALS, resolution, precomputed_features=frame,
                                      feature_names=experiments, collect_validation_history=True,
                                      fold_workers=WORKERS, cache_signature='raw')
                        model_audit.extend(estimator.correction_log)
                        for experiment, history in estimator.validation_hourly.items():
                            append(history, model_name, experiment)
                # Store missing calibration statistics as JSON null for exact marker comparisons.
                encoded = pd.DataFrame(model_audit).to_json(orient='records', double_precision=15)
                write_state(marker, {**state, 'audit': json.loads(encoded)})
                audit.extend(model_audit)
            else:
                audit.extend(saved['audit'])
            completed.append((model_name, fingerprint))
            csv_path, merged = _ensure_prediction_merge(
                sym, resolution, 'validation', completed, directory=prediction_dir, dataset=dataset,
            )
            if current:
                print(f'SKIPPED EXPORT {sym}/{resolution} {model_name}: '
                      f'already published | {report_path} | {csv_path}', flush=True)
            else:
                print(f'SAVED VALIDATION CSV {sym}/{resolution} {model_name}: '
                      f'{csv_path}', flush=True)
            if merged and current:
                print(f'REBUILT VALIDATION CSV {sym}/{resolution}: {csv_path}',
                      flush=True)

        # Rebuild the overview only if its algorithm set or checkpoint
        # fingerprints changed, or if the workbook lost the Validation sheet.
        overview_state = {
            'day_grouping': 'target_time_utc',
            'forecast_quality_schema': [REPORT_SCHEMA, SKILL_BASE_FEATURES, RV_BINS_PP, RV_RATIO_BINS, RV_CHANGE_HOURS, RV_CHANGE_BINS_PP, RV_HIGH_PP, RV_DURATION_HOURS],
            'stage': 'selected_validation' if selected else 'validation',
            'models': [{'name': name, 'fingerprint': fingerprint}
                       for name, fingerprint in completed],
        }
        overview_marker = _report_marker(report_path, 'validation')
        report_names = names if selected else list(ALGORITHMS_VALIDATION)
        if not OVERWRITE_RESULTS and is_current(overview_marker, overview_state, files=[report_path],
                      workbook_sheets={report_path: required_report_sheets('Validation')}):
            print(f'SKIPPED VALIDATION OVERVIEW {sym}/{resolution}', flush=True)
        else:
            report_path = finalize_validation_overview(
                sym, report_names, report_dir, parameters=parameters, audit=audit, predictions_csv=csv_path, context=frame,
                suffix=f'{resolution}{report_suffix}',
            )
            write_state(overview_marker, overview_state)
            print(f'SAVED VALIDATION OVERVIEW {sym}/{resolution}', flush=True)
        print(f'VALIDATION COMPLETE {sym}/{resolution}: {report_path}', flush=True)
        results[sym] = report_path
    return results


def _test_algorithm_names(sym):
    """ALGORITHMS_TEST controls membership, not hyperparameters or features.

    Those are selected exclusively from pre-test validation/tuning results.
    """
    configured = ALGORITHMS_TEST
    if isinstance(configured, dict) and sym in configured and isinstance(configured[sym], (list, tuple, dict)):
        names = list(configured[sym])
    elif isinstance(configured, dict) and all(hasattr(m, 'fit') for m in configured.values()):
        names = list(configured)
    else:
        raise ValueError(f'{sym}: invalid ALGORITHMS_TEST configuration')
    if not names:
        raise ValueError(f'{sym}: ALGORITHMS_TEST is empty')
    unknown = set(names) - set(ALGORITHMS_VALIDATION)
    if unknown:
        raise ValueError(f'{sym}: models not in ALGORITHMS_VALIDATION: {sorted(unknown)}')
    return names


def _context(resolution, model_names):
    return selection_context(
        resolution=resolution,
        feature_schema=TUNING_FEATURE_SCHEMA,
        intervals=INTERVALS,
        estimators=ESTIMATORS,
        test_start=TEST_START,
        grids=TUNING_GRIDS,
        model_names=model_names,
    )


def _select_and_save_best(sym, resolution,dataset):
    model_names = _test_algorithm_names(sym)
    payload = build_best_selection(
        root=EXPERIMENT_ROOT, symbol=sym, resolution=resolution,
        model_names=model_names, grids=TUNING_GRIDS,
        feature_schema=TUNING_FEATURE_SCHEMA,
        intervals=INTERVALS, estimators=ESTIMATORS,
        test_start=TEST_START, dataset=dataset,
    )
    target = save_best_selection(payload, EXPERIMENT_ROOT, sym, resolution)
    print(f'SELECTION: {target}', flush=True)
    return target


def _production_model_marker(path):
    return path.with_name(path.name + '.state.json')


def _production_model_state(fingerprint, experiment):
    return {'stage': 'production', 'fingerprint': fingerprint,
            'experiment': experiment}


def _save_test_models(sym, resolution, fitted_models, selected_specs, selected_fingerprints):
    """Only write tested models whose effective parameters changed/missing.

    Models with matching parameter-bound sidecar files are left untouched.
    """
    model_dir = EXPERIMENT_ROOT / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in selected_specs.items():
        target = model_dir / f'{sym}_{resolution}_{name}{EXPERIMENT_SUFFIX}.joblib'
        marker = _production_model_marker(target)
        state = _production_model_state(
            selected_fingerprints[name], spec['features'])
        if name not in fitted_models:
            if not is_current(marker, state, files=[target]):
                raise RuntimeError(f'Missing/stale fitted model without fit: {target}')
            print(f'SKIPPED TEST MODEL {sym}/{resolution} {name}', flush=True)
            continue
        estimator, features, experiment, trained_until = fitted_models[name]
        temporary = model_dir / f'.{sym}_{resolution}_{name}{EXPERIMENT_SUFFIX}.pending.joblib'
        try:
            joblib.dump({
                'model': estimator, 'features': features,
                'experiment': experiment, 'trained_until': trained_until,
                'resolution': str(resolution),
                'target_transform': TARGET_TRANSFORM,
                'validation_qlike': spec['validation_qlike'],
            }, temporary)
            temporary.replace(target)
            write_state(marker, state)
        finally:
            temporary.unlink(missing_ok=True)
        print(f'SAVED TEST MODEL {sym}/{resolution} {name}: {target}', flush=True)


def _run_test_specification(candles, sym, resolution, frame, input_digest,
                            model_name, model, name, specification):
    features, params = specification['features'], specification['params']
    model = clone(model)
    estimator = VolatilityEstimator(candles, sym, model_name, model)
    production_target = EXPERIMENT_ROOT / 'models' / f'{sym}_{resolution}_{name}{EXPERIMENT_SUFFIX}.joblib'
    fit_key = sha256(json.dumps([input_digest,params,features,
                          _jsonable(model.get_params(deep=True))],sort_keys=True).encode()).hexdigest()
    production_state = _production_model_state(fit_key, features)
    fit_production = OVERWRITE_RESULTS or not is_current(
        _production_model_marker(production_target), production_state,
        files=[production_target],
    )
    print(f'TEST {sym}/{resolution} {name} start', flush=True)
    summary, measured = estimator.run(
        intervals=INTERVALS, ts_res=resolution, stage='test',
        selected_experiment=features,
        precomputed_features=frame, fold_workers=WORKERS,
        cache_signature='params-only', cache_stage='test',
        feature_schema=TUNING_FEATURE_SCHEMA,
        fit_production=fit_production,
    )
    fitted_model = None
    if fit_production:
        fitted_model = (estimator.model, estimator.fitted_features,
                        features, estimator.trained_until)
    return (summary, measured), estimator.correction_log, fit_key, fitted_model


def run_test(resolution):
    """Sequential symbols/algorithms; each monthly test fold uses one CPU job."""
    ols_experiments = list(dict.fromkeys(OLS_TEST_EXPERIMENTS))
    unknown = set(ols_experiments) - set(EXPERIMENTS)
    if unknown:
        raise ValueError(f'Unknown OLS_TEST_EXPERIMENTS: {sorted(unknown)}')
    test_results = {}
    for sym in SYMBOLS:
        model_names = _test_algorithm_names(sym)
        candles = Data(sym, list(dict.fromkeys(INTERVALS + [resolution])))
        candles.load_data(sym)
        frame = prepare_features(candles, sym, INTERVALS, timeframe=resolution)
        dataset = _development_digest(frame)
        choices = {}
        if not (ols_experiments and model_names == ['OLS']):
            selection = load_best_selection(
                root=EXPERIMENT_ROOT, symbol=sym, resolution=resolution,
                model_names=model_names, grids=TUNING_GRIDS,
                feature_schema=TUNING_FEATURE_SCHEMA,
                intervals=INTERVALS, estimators=ESTIMATORS, test_start=TEST_START, dataset=dataset,
            )
            choices = selection['models']
        selected_names = model_names
        input_digest = (dataset, frame_digest(frame))
        symbol_results, fitted_models, completed = {}, {}, []
        tested_specs, selected_fingerprints = {}, {}
        audit = []
        for model_name in model_names:
            manual_ols = model_name == 'OLS' and bool(ols_experiments)
            chosen = None if manual_ols else choices[model_name]
            features_to_test = ols_experiments if manual_ols else [chosen['features']]
            model = clone(ALGORITHMS_VALIDATION[model_name])
            if not manual_ols:
                model.set_params(**chosen['params'])
            fingerprint_context = (
                [input_digest, TEST_END, 'explicit OLS', features_to_test] if manual_ols else
                [input_digest, TEST_END, chosen['features'], chosen['specifications'], SKILL_BASE_FEATURES]
            )
            fingerprint = _publication_fingerprint(
                sym, resolution, 'test', model_name, model,
                selected_experiment=fingerprint_context,
            )
            forecasts = {}
            for features in features_to_test:
                name = f'{model_name}_{features}' if manual_ols else model_name
                specification = (
                    {'features': features, 'params': {}, 'validation_qlike': None}
                    if manual_ols else chosen
                )
                result, correction_log, fit_key, fitted_model = _run_test_specification(
                    candles, sym, resolution, frame, input_digest, model_name, model, name, specification,
                )
                audit.extend(correction_log)
                symbol_results[name] = result
                forecasts[features] = result[1]
                tested_specs[name] = specification
                selected_fingerprints[name] = fit_key
                if fitted_model is not None:
                    fitted_models[name] = fitted_model
            baseline = None
            if not manual_ols and SKILL_BASE_FEATURES != chosen['features']:
                base_spec = chosen['specifications'].get(SKILL_BASE_FEATURES)
                if base_spec is not None:
                    reference = VolatilityEstimator(candles,sym,model_name,
                        clone(ALGORITHMS_VALIDATION[model_name]).set_params(**base_spec['params']))
                    _,baseline = reference.run(INTERVALS,resolution,stage='test',
                        precomputed_features=frame,selected_experiment=SKILL_BASE_FEATURES,
                        fold_workers=WORKERS,cache_signature='raw',fit_production=False)
                    audit.extend(reference.correction_log)
            part = _algorithm_csv_part(sym, resolution, 'test', model_name)
            marker = part.with_name(part.name + '.state.json')
            state = {'stage': 'test', 'algorithm': model_name,
                     'fingerprint': fingerprint}
            current = not OVERWRITE_RESULTS and is_current(marker, state, files=[part])
            if not current:
                with history_writer(
                    f'{sym}_{model_name}', 'test', resolution,
                    directory=part.parent,
                ) as append:
                    for features, measured in forecasts.items():
                        append(measured, model_name, features)
                    if baseline is not None:
                        append(baseline,model_name,SKILL_BASE_FEATURES)
                write_state(marker, state)
            completed.append((model_name, fingerprint))
            csv_path, merged = _ensure_prediction_merge(
                sym, resolution, 'test', completed,
            )
            print(f'{"SKIPPED TEST CSV EXPORT" if current else "SAVED TEST CSV"} '
                  f'{sym}/{resolution} {model_name}: {csv_path}', flush=True)
            if merged and current:
                print(f'REBUILT TEST CSV {sym}/{resolution}: {csv_path}',
                      flush=True)

        report = EXPERIMENT_ROOT / 'reports' / f'{sym}_{resolution}{REPORT_SUFFIX}.xlsx'
        report_state = {
            'day_grouping': 'target_time_utc',
            'forecast_quality_schema': [REPORT_SCHEMA, SKILL_BASE_FEATURES, RV_BINS_PP, RV_RATIO_BINS, RV_CHANGE_HOURS, RV_CHANGE_BINS_PP, RV_HIGH_PP, RV_DURATION_HOURS],
            'stage': 'test', 'selected_names': list(selected_names),
            'models': [{'name': name, 'fingerprint': fingerprint}
                       for name, fingerprint in completed],
        }
        report_marker = _report_marker(report, 'test')
        if not OVERWRITE_RESULTS and is_current(report_marker, report_state, files=[report],
                      workbook_sheets={report: required_report_sheets('Test')}):
            print(f'SKIPPED TEST REPORT {sym}/{resolution}: {report}', flush=True)
        else:
            parameters = {
                name: {features: spec['params'] for features, spec in choice['specifications'].items()}
                for name, choice in choices.items()
            }
            report = export_test_report(
                sym, symbol_results, EXPERIMENT_ROOT / 'reports', suffix=f'{resolution}{REPORT_SUFFIX}',
                parameters=parameters, audit=audit, selected_names=selected_names,
                predictions_csv=csv_path, context=frame,
            )
            write_state(report_marker, report_state)
            print(f'SAVED TEST REPORT {sym}/{resolution}: {report}', flush=True)
        _save_test_models(sym, resolution, fitted_models, tested_specs, selected_fingerprints)
        test_results[sym] = symbol_results
        print(f'TEST COMPLETE {sym}/{resolution}: {report}; '
              f'TEST MODELS {model_names}', flush=True)
    return test_results


def _tuning_algorithm(sym, model_name, resolution, candles, frame, dataset):
    """Sequential hyperparameter combinations; each validation parallelizes months."""
    output = EXPERIMENT_ROOT / 'reports' / 'tuning' / f'{sym}_{resolution}_tuning.xlsx'
    output.parent.mkdir(parents=True, exist_ok=True)
    records = [] if OVERWRITE_RESULTS else read_tuning_sheet(output, model_name)
    recorded = {}
    required = ('MAE (pp)', 'RMSE (pp)', 'QLIKE', 'Bias (pp)', 'Median AE (pp)')
    for row in records:
        try:
            complete = all(np.isfinite(float(row[column])) for column in required)
        except (KeyError, TypeError, ValueError):
            complete = False
        if complete:
            recorded.setdefault(str(row.get('RunKey')), set()).add(str(row.get('Features')))

    grid = [dict(params) for params in ParameterGrid(TUNING_GRIDS[model_name])]
    pending = [
        (params, tuning_run_key(model_name, resolution, params,dataset))
        for params in grid
        if not set(EXPERIMENTS).issubset(
            recorded.get(tuning_run_key(model_name, resolution, params,dataset), set())
        )
    ]
    print(f'TUNING {sym}/{resolution} {model_name}: '
          f'{len(pending)}/{len(grid)} parameter combinations pending', flush=True)
    done = 0
    for params, key in pending:
        started = time.monotonic()
        try:
            model = clone(ALGORITHMS_VALIDATION[model_name]).set_params(**params)
            estimator = VolatilityEstimator(candles, sym, model_name, model)
            estimator.run(
                collect_validation_history=True,
                intervals=INTERVALS, ts_res=resolution,
                precomputed_features=frame, fold_workers=WORKERS,
                cache_signature='params-only', cache_stage='tuning',
                feature_schema=TUNING_FEATURE_SCHEMA,
            )
            rows = []
            for features, history in estimator.validation_hourly.items():
                block = prediction_rows(history, stage='validation', model=model_name, features=features)
                metrics = flat_metrics(pooled_tables({(model_name,features):[block]}, 'Validation'))
                rows.append({'RunKey':key, 'Algorithm':model_name, 'FeatureSchema':TUNING_FEATURE_SCHEMA,
                             **params, **metrics})
            if {row['Features'] for row in rows} != set(EXPERIMENTS):
                raise ValueError('Incomplete feature experiment results')
            if not all(np.isfinite(float(row['QLIKE'])) and
                       np.isfinite(float(row['RMSE (pp)'])) for row in rows):
                raise ValueError('Non-finite RMSE or QLIKE')
            # Save each finished parameter combination immediately: if a long
            # run crashes, the next run skips all completed combinations.
            append_tuning_rows(output, model_name, rows, replace=True)
            done += 1
            duration = time.monotonic() - started
            print(f'TUNED {sym}/{resolution} {model_name} {done}/{len(pending)} '
                  f'params={params}: {duration:.1f}s', flush=True)
        except Exception:
            print(f'TUNING FAILED {sym}/{resolution} {model_name}: params={params}', flush=True)
            raise
    records = read_tuning_sheet(output, model_name)
    winners = rank_grid(records, model_name, resolution, TUNING_GRIDS[model_name], dataset)
    choice = select_specification(model_name, winners, 'tuning')
    winner = next(row for row, _ in winners if row['Features'] == choice['features'])
    winner_index = next(index for index, row in enumerate(records) if row is winner)
    _atomic_update_tuning_sheet(output, model_name, records, winner_index=winner_index)
    print(f'FINISHED {sym}/{resolution} {model_name}: '
          f'{done} new combinations; {output}', flush=True)
    return output


def tune_hyperparameters(resolution):
    """Sequential symbols and models; parallelism only inside monthly folds."""
    unknown = set(TUNING_GRIDS) - set(ALGORITHMS_VALIDATION)
    if unknown:
        raise ValueError(f'Missing ALGORITHMS_VALIDATION models: {sorted(unknown)}')
    for sym in SYMBOLS:
        _test_algorithm_names(sym)
        candles = Data(sym, list(dict.fromkeys(INTERVALS + [resolution])))
        candles.load_data(sym)
        frame = prepare_features(candles, sym, INTERVALS, timeframe=resolution)
        dataset = _development_digest(frame)
        for model_name in TUNING_GRIDS:
            _tuning_algorithm(sym, model_name, resolution, candles, frame,dataset)
        # Never publish a selection until every tuned model's grid is complete.
        _select_and_save_best(sym, resolution,dataset)


if __name__ == '__main__':
    while True:
        try:
            main()
            break
        except RestartException:
            continue
        except KeyboardInterrupt:
            break
