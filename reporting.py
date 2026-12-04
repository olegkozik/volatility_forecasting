"""Excel reporting for validation and held-out tests."""
from pathlib import Path
import json
import os
import shutil
import tempfile
import pandas as pd
from utils.excel_utils import (
    prepare_predictions_table, prepare_monthly_predictions_table,
    format_monthly_predictions_sheet, format_report_sheet,
)

from utils.forecast_metrics import METRICS, SHEETS, REPORT_SHEETS, stage_tables, write_quality

_RESERVED_SHEETS = {'Validation', 'Test', 'Predictions', 'Validation by day', 'Test by day', *SHEETS, *REPORT_SHEETS}


def _report_path(symbol, directory, suffix):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f'{symbol}_{suffix}.xlsx'


def _format_metric_precision(ws):
    """Show four decimals for error scores, without rounding stored values."""
    if ws.max_row < 2:
        return
    from numbers import Real
    for column in ws.iter_cols():
        if column[0].value in ('N', 'Raw N', 'Months', 'Wins', 'Observations', 'Weekday N', 'Weekend N',
                               'Nonfinite pairs', 'Nonpositive pairs (finite)', 'Raw clipped N', 'Corrected clipped N'):
            continue
        for cell in column[1:]:
            if isinstance(cell.value, Real):
                cell.number_format = '0.0000'


def _sort_and_format(writer, first_sheet):
    sheets = writer.book._sheets
    if METRICS in writer.sheets:
        first_sheet = METRICS
    if first_sheet in writer.sheets:
        sheets.insert(0, sheets.pop(sheets.index(writer.sheets[first_sheet])))
    for ws in writer.sheets.values():
        if ws.title != 'Predictions':
            format_report_sheet(ws, highlight=ws.title not in _RESERVED_SHEETS)
            _format_metric_precision(ws)


def _atomic_edit_workbook(path, update, first_sheet='Validation'):
    """Edit an XLSX via an adjacent temporary file; retain completed sheets on error."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.stem}_', suffix='.xlsx')
    os.close(fd)
    temp = Path(name)
    try:
        if path.exists():
            shutil.copy2(path, temp)
            mode = 'a'
        else:
            mode = 'w'
        with pd.ExcelWriter(
            temp, engine='openpyxl', mode=mode,
            **({'if_sheet_exists': 'replace'} if mode == 'a' else {}),
        ) as writer:
            update(writer)
            _sort_and_format(writer, first_sheet)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def export_validation_algorithm(symbol, algorithm, summary, directory, suffix='results'):
    """Publish one complete algorithm sheet immediately, preserving other sheets."""
    if algorithm in _RESERVED_SHEETS or not isinstance(summary, pd.DataFrame) or summary.empty:
        raise ValueError(f'Invalid validation sheet {algorithm!r}')
    required = {'Model', 'RMSE', 'QLIKE'}
    if not required.issubset(summary.columns):
        raise ValueError(f'{algorithm}: missing {required - set(summary.columns)}')
    path = _report_path(symbol, directory, suffix)
    # Store full-precision metrics. Sheet formatting governs how Excel displays them.
    def update(writer):
        summary.to_excel(
            writer, sheet_name=algorithm, index=False)
    _atomic_edit_workbook(path, update)
    return path


def _write_stage(writer, predictions_csv, algorithms, stage, context, audit, parameters, standalone=False):
    tables = stage_tables(predictions_csv, algorithms, stage, context)
    if audit:
        tables['RV_Correction'] = pd.DataFrame(audit)
    metrics = tables[METRICS].copy()
    months = tables['Errors_by_Month'].groupby(['Estimator','Features'])
    overview = metrics.merge(months.agg(Months=('Month','size'),Start=('Start','min'),End=('End','max')),
                             on=['Estimator','Features'],validate='one_to_one')
    overview['Hyperparameters'] = [json.dumps((parameters or {}).get(r.Estimator,{}).get(r.Features,{}),
                                               sort_keys=True) for r in overview.itertuples()]
    import config
    baseline_id = 'har_rv_dvol_baseline'
    prefix = Path(predictions_csv).stem.split('_'+stage.lower(), 1)[0]
    baseline_path = (config.ROOT / 'experiments' / baseline_id / 'reports'
                     / f'{prefix}_results_{baseline_id}.xlsx')
    write_quality(writer, tables, stage, overview=overview,
                  standalone=standalone, baseline_path=baseline_path if config.EXPERIMENT_ID != baseline_id else None)
    for name in list(writer.sheets):
        if name in ('Validation by day','Test by day') or (
                name not in _RESERVED_SHEETS and
                {'Model','QLIKE','RMSE'}.issubset(cell.value for cell in writer.sheets[name][1])):
            del writer.book[name]


def finalize_validation_overview(symbol, algorithms, directory, suffix='results', *,
                                 predictions_csv, context=None, audit=None, parameters=None):
    path = _report_path(symbol, directory, suffix)
    _atomic_edit_workbook(path, lambda writer: _write_stage(
        writer,predictions_csv,algorithms,'Validation',context,audit,parameters, standalone='_validation' in suffix))
    return path


def export_test_report(symbol, test_results, directory, suffix='results', selected_names=None, *,
                       predictions_csv=None, context=None, audit=None, parameters=None):
    path = _report_path(symbol, directory, suffix)
    from config import RV_CORRECTION
    full = prepare_predictions_table(test_results)
    columns = ['forecast_time','target_time','current_rv','target_rv']
    for name, (_, measured) in test_results.items():
        columns.extend([name, f'{name}_error', f'{name}_qlike'])
        for col in ('rv_floor','unbounded_prediction','raw_prediction','corrected_unbounded'):
            if RV_CORRECTION['enabled'] and col in measured:
                full[f'{name}_{col}'] = measured.sort_index()[col].to_numpy()
                columns.append(f'{name}_{col}')
    predictions, groups, summary_rows = prepare_monthly_predictions_table(full[columns])
    def update(writer):
        predictions.to_excel(writer, sheet_name='Predictions', index=False)
        format_monthly_predictions_sheet(writer.sheets['Predictions'], groups, summary_rows)
        if predictions_csv is not None:
            _write_stage(writer,predictions_csv,selected_names or test_results,'Test',context,audit,parameters)
        else:
            pd.concat([summary.assign(estimator=name) for name,(summary,_) in test_results.items()]
                      ).to_excel(writer,sheet_name='Test',index=False)
    _atomic_edit_workbook(path, update, first_sheet='Test')
    return path
