"""Shared historical prediction table and Excel formatting for test reports."""

from copy import copy
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HORIZON_HOURS = 24
HEADER_FILL = PatternFill(fill_type='solid', fgColor='DCE6F1')
BEST_FILL = PatternFill(fill_type='solid', fgColor='C6EFCE')


def prediction_columns(model_names):
    """Use a stable column order for forecast workbooks."""
    names = ['naive'] + [name for model in model_names for name in (f'har_{model}', model)]
    columns = ['forecast_time', 'target_time', 'current_rv', 'target_rv']
    for name in names:
        columns.extend([name, f'{name}_error', f'{name}_qlike'])
    return columns


def qlike_losses(actual, predicted):
    with np.errstate(divide='ignore', invalid='ignore', over='ignore'):
        ratio = 2*(np.log(actual)-np.log(predicted))
        valid = np.isfinite(actual) & np.isfinite(predicted) & (actual>0) & (predicted>0)
        return np.where(valid,np.expm1(ratio)-ratio,np.nan)


def add_prediction_errors(df, model_names):
    """Add per-hour signed error and QLIKE; do not round underlying values."""
    df = df.copy()
    actual = pd.to_numeric(df['target_rv'], errors='coerce')
    names = ['naive'] + [name for model in model_names for name in (f'har_{model}', model)]
    for name in names:
        predicted = pd.to_numeric(df[name], errors='coerce')
        df[f'{name}_error'] = predicted - actual
        df[f'{name}_qlike'] = qlike_losses(actual,predicted)
    return df.reindex(columns=prediction_columns(model_names))


def prepare_predictions_table(predictions):
    """Combine heldout_test() outputs into an hourly prediction table.

    predictions: {model_name: (summary, measured)} or {model_name: measured}.
    Each measured frame has columns actual, predicted, har, naive and a
    DatetimeIndex representing the forecast origin (not the target time).
    The same forecast times and targets must exist for every model.
    """
    if not predictions:
        raise ValueError('No model predictions provided')

    combined = None
    model_names = list(predictions)
    for name, result in predictions.items():
        measured = result[1] if isinstance(result, tuple) else result
        required = {'actual', 'predicted', 'har', 'naive'}
        missing = required - set(measured.columns)
        if missing:
            raise ValueError(f'{name}: missing measured columns {sorted(missing)}')

        frame = measured[['actual', 'predicted', 'har', 'naive']].copy()
        frame.index = pd.to_datetime(frame.index, utc=True).tz_localize(None)
        if frame.index.has_duplicates:
            raise ValueError(f'{name}: duplicate forecast timestamps')
        frame = frame.sort_index()
        if combined is None:
            combined = pd.DataFrame(index=frame.index)
            combined['target_rv'] = frame['actual']
            combined['current_rv'] = frame['naive']
            combined['naive'] = frame['naive']
        else:
            if not combined.index.equals(frame.index):
                raise ValueError(f'{name}: forecast timestamps differ between models')
            for common, incoming in [('target_rv', 'actual'), ('current_rv', 'naive')]:
                left = combined[common].to_numpy(dtype=float)
                right = frame[incoming].to_numpy(dtype=float)
                if not np.allclose(left, right, rtol=1e-9, atol=1e-12, equal_nan=True):
                    raise ValueError(f'{name}: {common} differs between models')
        combined[f'har_{name}'] = frame['har']
        combined[name] = frame['predicted']

    combined.insert(0, 'target_time', combined.index + pd.Timedelta(hours=HORIZON_HOURS))
    combined.insert(0, 'forecast_time', combined.index)
    return add_prediction_errors(combined.reset_index(drop=True), model_names)


def format_predictions_sheet(ws):
    """Format an openpyxl worksheet of hourly forecasts.

    Expects headers in row 1. Minimum absolute error per completed hour is
    highlighted in both the prediction and the error cell; ties are highlighted.
    """
    if ws.max_row < 1:
        return
    headers = [cell.value for cell in ws[1]]
    index = {name: pos for pos, name in enumerate(headers, start=1) if isinstance(name, str)}
    if len(index) != len(headers):
        raise ValueError('Prediction sheet contains missing or duplicate headers')

    ws.sheet_view.showGridLines = False
    ws.freeze_panes = 'E2'
    ws.auto_filter.ref = ws.dimensions
    ws.row_dimensions[1].height = 45

    for cell in ws[1]:
        cell.fill = HEADER_FILL
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal='center', vertical='center', wrap_text=True)

    for pos, name in enumerate(headers, start=1):
        width = 20 if name in ('forecast_time', 'target_time') else max(13, min(21, len(str(name)) + 2))
        ws.column_dimensions[get_column_letter(pos)].width = width

    error_pairs = [(name[:-6], pos) for name, pos in index.items() if name.endswith('_error') and name[:-6] in index]
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(horizontal='center', vertical='center')
            cell.number_format = 'yyyy-mm-dd hh:mm' if headers[cell.column - 1] in ('forecast_time', 'target_time') else '0.000'

        errors = [abs(row[pos - 1].value) for _, pos in error_pairs if isinstance(row[pos - 1].value, (int, float)) and np.isfinite(row[pos - 1].value)]
        if not errors:
            continue
        best = min(errors)
        for name, pos in error_pairs:
            value = row[pos - 1].value
            if isinstance(value, (int, float)) and np.isfinite(value) and abs(value) == best:
                row[pos - 1].fill = BEST_FILL
                row[index[name] - 1].fill = BEST_FILL


REPORT_METRICS = ('Overall Rmse', 'Median Rmse', 'Overall Mae', 'Median Mae', 'QLike', 'Overall Qlike')
MONTH_FILL = PatternFill(fill_type='solid', fgColor='DCE6F1')


def highlight_best_metrics(ws):
    """Highlight minimum numeric value per error metric column, including ties."""
    if ws.max_row < 2:
        return
    headers = {cell.value: cell.column for cell in ws[1]}
    for name in REPORT_METRICS:
        pos = headers.get(name)
        if pos is None:
            continue
        cells = [ws.cell(row, pos) for row in range(2, ws.max_row + 1)]
        values = [float(cell.value) for cell in cells if isinstance(cell.value, (int, float, np.number)) and np.isfinite(cell.value)]
        if not values:
            continue
        best = min(values)
        for cell in cells:
            if isinstance(cell.value, (int, float, np.number)) and np.isfinite(cell.value) and np.isclose(cell.value, best, rtol=1e-12, atol=1e-12):
                cell.fill = BEST_FILL


def prepare_monthly_predictions_table(predictions):
    """Insert MAE/QLIKE and RMSE rows before each month's hourly predictions.

    Returns (table, groups, summary_rows); group and summary indices are Excel 1-based.
    The _error columns mean MAE in the first monthly row and RMSE in the second.
    The _qlike columns mean average QLIKE in the first monthly row.
    """
    if predictions.empty:
        return predictions.copy(), [], []
    df = predictions.copy().sort_values('forecast_time').reset_index(drop=True)
    timestamps = pd.to_datetime(df['forecast_time'], utc=True)
    names = [c[:-6] for c in df.columns if c.endswith('_error')]
    pieces, groups, summary_rows = [], [], []
    excel_row = 2
    for month, group in df.groupby(timestamps.dt.tz_localize(None).dt.to_period('M'), sort=True):
        summaries = []
        for kind in ('MAE / QLIKE', 'RMSE'):
            row = {col: np.nan for col in df.columns}
            row['forecast_time'] = f'{month} | {kind}'
            row['target_time'] = None
            for name in names:
                errors = pd.to_numeric(group[f'{name}_error'], errors='coerce').dropna()
                qlikes = pd.to_numeric(group[f'{name}_qlike'], errors='coerce').dropna()
                if not errors.empty:
                    row[f'{name}_error'] = errors.abs().mean() if kind == 'MAE / QLIKE' else np.sqrt(np.mean(errors ** 2))
                if kind == 'MAE / QLIKE' and not qlikes.empty:
                    row[f'{name}_qlike'] = qlikes.mean()
            summaries.append(row)
        pieces.append(pd.DataFrame(summaries, columns=df.columns))
        pieces.append(group)
        summary_rows.extend([excel_row, excel_row + 1])
        first = excel_row + 2
        last = first + len(group) - 1
        groups.append((excel_row, first, last))
        excel_row = last + 1
    return pd.concat(pieces, ignore_index=True), groups, summary_rows


def format_monthly_predictions_sheet(ws, groups, summary_rows):
    """Apply prediction styling and Excel +/- collapsible hourly rows per month."""
    format_predictions_sheet(ws)
    ws.sheet_properties.outlinePr.summaryBelow = False
    ws.sheet_properties.outlinePr.showSummaryRight = True
    # Filtering a mixed summary/detail sheet can break row grouping; leave sorting to Validation/Test.
    ws.auto_filter.ref = None
    for row_idx in summary_rows:
        ws.row_dimensions[row_idx].height = 23
        for cell in ws[row_idx]:
            cell.fill = MONTH_FILL
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal='center', vertical='center')
            if isinstance(cell.value, (float, int, np.number)):
                cell.number_format = '0.000'
    for summary, first, last in groups:
        for row_idx in range(first, last + 1):
            ws.row_dimensions[row_idx].outlineLevel = 1
            ws.row_dimensions[row_idx].hidden = True
        ws.row_dimensions[summary].collapsed = True
    ws.sheet_view.showOutlineSymbols = True


def format_report_sheet(ws, *, highlight=True):
    """Format a validation or summary report sheet (excluding Predictions)."""
    if ws.max_row < 1:
        return
    ws.sheet_view.showGridLines = False
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = 'A2'
    if highlight:
        highlight_best_metrics(ws)

    for column in ws.columns:
        max_length = max(len(str(cell.value or '')) for cell in column)
        ws.column_dimensions[get_column_letter(column[0].column)].width = max_length + 3
        for cell in column:
            cell.alignment = Alignment(horizontal='center', vertical='center')


def format_tuning_sheet(ws, *, winner_index=None):
    """Format tuning metrics and highlight the final winner."""
    if ws.max_row < 1:
        return
    ws.sheet_view.showGridLines = False
    ws.auto_filter.ref = ws.dimensions
    ws.freeze_panes = 'A2'
    for cell in ws[1]:
        if cell.value in ('RunKey', 'FeatureSchema'):
            ws.column_dimensions[cell.column_letter].hidden = True
        elif cell.value and (cell.value.endswith(('(pp)', '(%)')) or cell.value == 'QLIKE'):
            for row in ws.iter_rows(min_row=2, min_col=cell.column, max_col=cell.column):
                row[0].number_format = '0.0000'

    if winner_index is not None:
        for cell in ws[winner_index + 2]:
            font = copy(cell.font)
            font.bold = True
            cell.font = font



# Tuning workbook I/O lives here; callers provide an inter-process lock around
# read-modify-write when several workers share a symbol workbook.
def read_tuning_sheet(path, sheet_name):
    """Read existing results for one algorithm (or return an empty list)."""
    path = Path(path)
    if not path.exists():
        return []
    with pd.ExcelFile(path) as book:
        if sheet_name not in book.sheet_names:
            return []
        return pd.read_excel(book, sheet_name=sheet_name).to_dict('records')


def _tuning_columns(rows, sheet_name):
    from config import TUNING_GRIDS
    from utils.forecast_metrics import MAIN_METRICS, EXTRA_METRICS, TARGET

    frame = pd.DataFrame(rows)
    identifiers = ['Estimator', 'Algorithm', 'Features', 'Stage', TARGET, *TUNING_GRIDS.get(sheet_name, {}),
                   'N', 'Mean actual RV (pp)', 'Selected', 'Eligible', 'Pareto Optimal', 'Selection Reason']
    diagnostics = [col for col in frame if col.endswith(' Rank') or ' Gap (' in col]
    columns = [*identifiers, *MAIN_METRICS, *EXTRA_METRICS, *diagnostics, 'RunKey', 'FeatureSchema']
    return frame.loc[:, [col for col in columns if col in frame]]


def _atomic_update_tuning_sheet(path, sheet_name, rows, *, winner_index=None):
    """Replace a single worksheet and atomically swap the complete XLSX file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f'.{path.stem}_', suffix='.xlsx', dir=path.parent)
    os.close(fd)
    try:
        if path.exists():
            shutil.copy2(path, tmp_name)
            with pd.ExcelWriter(tmp_name, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
                _tuning_columns(rows, sheet_name).to_excel(writer, index=False, sheet_name=sheet_name)
                format_tuning_sheet(writer.sheets[sheet_name], winner_index=winner_index)
        else:
            with pd.ExcelWriter(tmp_name, engine='openpyxl') as writer:
                _tuning_columns(rows, sheet_name).to_excel(writer, index=False, sheet_name=sheet_name)
                format_tuning_sheet(writer.sheets[sheet_name], winner_index=winner_index)
        os.replace(tmp_name, path)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)


def append_tuning_rows(path, sheet_name, new_rows, *, replace=False):
    """Append one finished parameter combination without touching other sheets.

    The caller MUST hold the per-symbol process lock for this entire call.
    """
    if not new_rows:
        return
    current = read_tuning_sheet(path, sheet_name)
    if replace:
        keys = {r['RunKey'] for r in new_rows}
        current = [r for r in current if r.get('RunKey') not in keys]
    existing = {(str(r.get('RunKey')), str(r.get('Features'))) for r in current}
    additions = [r for r in new_rows
                 if (str(r.get('RunKey')), str(r.get('Features'))) not in existing]
    if additions:
        _atomic_update_tuning_sheet(path, sheet_name, current + additions)


def migrate_tuning_workbooks(directory, symbol, algorithms):
    """Merge old per-algorithm workbooks into <symbol>_tuning.xlsx.

    Called by the parent BEFORE workers start. Legacy files remain untouched.
    Re-running is idempotent by (RunKey, Features).
    """
    directory = Path(directory)
    target = directory / f'{symbol}_tuning.xlsx'
    imported = []
    for algorithm in algorithms:
        legacy = directory / f'{symbol}_{algorithm}_tuning.xlsx'
        if not legacy.is_file():
            continue
        # Legacy format uses a single sheet called Tuning.
        with pd.ExcelFile(legacy) as book:
            source_sheet = 'Tuning' if 'Tuning' in book.sheet_names else book.sheet_names[0]
            old = pd.read_excel(book, sheet_name=source_sheet).to_dict('records')
        if not old:
            continue
        existing = read_tuning_sheet(target, algorithm)
        keys = {(str(r.get('RunKey')), str(r.get('Features'))) for r in existing}
        missing = [r for r in old
                   if (str(r.get('RunKey')), str(r.get('Features'))) not in keys]
        if missing:
            _atomic_update_tuning_sheet(target, algorithm, existing + missing)
            imported.append(algorithm)
    return imported
