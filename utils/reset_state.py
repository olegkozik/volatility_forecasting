"""Opt-in, targeted deletion of persisted experiment state.

Called once at process startup when FORCE_RECOMPUTE=1. Only recognized,
resolution-specific outputs for configured symbols are removed. Market data,
source code, logs, and unrelated experiments are never erased.
"""

from pathlib import Path
import re
import shutil


_SAFE_COMPONENT = re.compile(r'^[A-Za-z0-9_-]+$')


def _component(value, label):
    text = str(value)
    if not _SAFE_COMPONENT.fullmatch(text):
        raise ValueError(f'Unsafe {label} in FORCE_RECOMPUTE: {text!r}')
    return text


def reset_experiment_state(root, symbols, resolutions, *, experiment_suffix=''):
    """Remove cached/reusable results for a *specific* run scope.

    Deletes checkpoints, tuning XLSX/selection JSON, validation/test workbook,
    forecast CSVs and their per-algorithm parts, and fitted model artifacts.

    Files are deleted before the new run begins. This is destructive by design;
    do not call it when resuming an existing experiment.

    Returns a list of removed relative paths, for the startup log.
    """
    if experiment_suffix:
        _component(experiment_suffix, 'experiment suffix')
    report_suffix = f'_results{experiment_suffix}'
    if not Path(root).exists():
        return []
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ValueError(f'Not a project directory: {root}')

    # Validate the complete scope before deleting a single file.
    requested = [(_component(sym, 'symbol'), _component(res, 'resolution'))
                 for res in resolutions for sym in symbols]
    removed = []

    def _check_parent(path):
        # A symlink in a parent directory must not redirect deletion outside
        # the project. A symlink *at the target* itself is safe to unlink.
        if not path.parent.resolve(strict=False).is_relative_to(root):
            raise ValueError(f'Refusing to delete outside project: {path}')

    def _remove(path):
        path = Path(path)
        _check_parent(path)
        if not path.exists() and not path.is_symlink():
            return
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
        removed.append(str(path.relative_to(root)))

    def _remove_glob(folder, pattern):
        folder = Path(folder)
        if not folder.exists():
            return
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError(f'Unexpected state directory: {folder}')
        if not folder.resolve().is_relative_to(root):
            raise ValueError(f'Refusing to scan outside project: {folder}')
        for path in sorted(folder.glob(pattern)):
            _remove(path)

    for sym, resolution in requested:
        stem = f'{sym}_{resolution}'

        # Every validation/tuning/selected-validation/test monthly fold.
        _remove(root / 'data' / 'fold_checkpoints' / stem)

        # Reports used as cache inputs for subsequent stages.
        # Separate untuned validation reports from tuned/test reports.
        _remove(root / 'reports' / f'{stem}_validation{experiment_suffix}.xlsx')
        _remove(root / 'reports' / f'.{stem}_validation{experiment_suffix}.validation.state.json')
        _remove(root / 'reports' / 'baseline' / f'{stem}{report_suffix}.xlsx')
        _remove(root / 'reports' / 'baseline' / f'.{stem}{report_suffix}.validation.state.json')
        _remove(root / 'data' / 'predictions' / 'baseline' / f'{stem}_validation{experiment_suffix}.csv')
        _remove(root / 'data' / 'predictions' / 'baseline' / f'{stem}_validation{experiment_suffix}.csv.state.json')
        for folder in ('_validation_parts', '.validation_parts'):
            baseline_parts = root / 'data' / 'predictions' / 'baseline' / folder
            _remove_glob(baseline_parts, f'{sym}_*_{resolution}_validation{experiment_suffix}.csv')
            _remove_glob(baseline_parts, f'{sym}_*_{resolution}_validation{experiment_suffix}.csv.state.json')

        _remove(root / 'reports' / f'{stem}{report_suffix}.xlsx')
        _remove(root / 'reports' / f'.{stem}{report_suffix}.validation.state.json')
        _remove(root / 'reports' / f'.{stem}{report_suffix}.test.state.json')
        _remove(root / 'reports' / 'tuning' / f'{stem}_tuning.xlsx')
        _remove(root / 'reports' / 'tuning' / f'{stem}_best.json')
        _remove(root / 'reports' / 'tuning' / f'.{stem}_best.state.json')

        # Published forecasts, plus completed algorithm parts used for merges.
        for stage in ('validation', 'test'):
            _remove(root / 'data' / 'predictions' / f'{stem}_{stage}{experiment_suffix}.csv')
            _remove(root / 'data' / 'predictions' / f'{stem}_{stage}{experiment_suffix}.csv.state.json')
            for folder in (f'_{stage}_parts', f'.{stage}_parts'):
                parts = root / 'data' / 'predictions' / folder
                _remove_glob(parts, f'{sym}_*_{resolution}_{stage}{experiment_suffix}.csv')
                _remove_glob(parts, f'{sym}_*_{resolution}_{stage}{experiment_suffix}.csv.state.json')

        # Models saved after Test, including aborted pending writes.
        models = root / 'models'
        _remove_glob(models, f'{stem}_*{experiment_suffix}.joblib')
        _remove_glob(models, f'{stem}_*{experiment_suffix}.joblib.state.json')
        _remove_glob(models, f'.{stem}_*{experiment_suffix}.pending.joblib')

    return removed
