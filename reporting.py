"""Stage-independent Excel reporting for regular and ensemble validation.

No training, model selection or next-stage execution happens here.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from utils.excel_utils import (
    prepare_predictions_table, prepare_monthly_predictions_table,
    format_monthly_predictions_sheet, format_report_sheet,
)

_META_COLUMNS = {'Validation Start', 'Validation End'}
_RESERVED_SHEETS = {'Validation', 'Test', 'Predictions'}


def _report_path(symbol, directory, suffix):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f'{symbol}_{suffix}.xlsx'


def _round_for_display(df):
    """Keep source results untouched; round only the displayed Excel copy."""
    return df.map(lambda x: (round(x, 4) if abs(x) < 1 else round(x, 2))
                  if isinstance(x, (float, np.floating)) and np.isfinite(x) else x)


def _sort_and_format(writer, first_sheet):
    sheets = writer.book._sheets
    if first_sheet in writer.sheets:
        sheets.insert(0, sheets.pop(sheets.index(writer.sheets[first_sheet])))
    for ws in writer.sheets.values():
        if ws.title != 'Predictions':
            format_report_sheet(ws)


def export_validation_report(symbol, validation_results, directory, suffix='results', selection='rmse'):
    """Export {algorithm/ensemble_name: summary DataFrame} and Validation overview.

    Use selection='both' for ensembles: one row per metric minimum,
    deduplicated when both metrics select the same weight vector.
    Can be called for regular validation (reports/{symbol}_results.xlsx) or
    ensemble validation (reports/ensembles/{symbol}_ensembles.xlsx).
    Existing unrelated sheets such as Test/Predictions are preserved.
    Returns the output path, NOT a chosen model for another stage.
    """
    if selection not in ('rmse', 'both'):
        raise ValueError("selection must be 'rmse' or 'both'")
    if not validation_results:
        raise ValueError('validation_results must not be empty')
    path = _report_path(symbol, directory, suffix)
    rows = []
    mode = 'a' if path.exists() else 'w'
    with pd.ExcelWriter(path, engine='openpyxl', mode=mode,
                        **({'if_sheet_exists': 'replace'} if mode == 'a' else {})) as writer:
        for name, summary in validation_results.items():
            if name in _RESERVED_SHEETS:
                raise ValueError(f'{name!r} is a reserved report sheet name')
            if not isinstance(summary, pd.DataFrame) or summary.empty:
                raise ValueError(f'{name}: empty/invalid validation summary')
            needed = {'Model', 'RMSE', 'QLIKE'}
            if not needed.issubset(summary.columns):
                raise ValueError(f'{name}: missing columns {sorted(needed - set(summary.columns))}')
            # Preserve all rows (including Naive) in each algorithm sheet.
            visible = summary.drop(columns=list(_META_COLUMNS), errors='ignore')
            _round_for_display(visible).to_excel(writer, sheet_name=name, index=False)
            # For regular reports select RMSE; ensembles can select RMSE and QLIKE.
            # Exclude persistence Naive from the algorithm overview.
            eligible = summary.loc[summary['Model'].astype(str).ne('Naive')].copy()
            if eligible.empty:
                raise ValueError(f'{name}: no non-Naive model rows')
            eligible['RMSE'] = pd.to_numeric(eligible['RMSE'], errors='coerce')
            eligible = eligible.loc[np.isfinite(eligible['RMSE'])]
            if eligible.empty:
                raise ValueError(f'{name}: no finite RMSE values')
            selected = {eligible['RMSE'].idxmin(): 'RMSE'}
            if selection == 'both':
                eligible['QLIKE'] = pd.to_numeric(eligible['QLIKE'], errors='coerce')
                finite_qlike = eligible.loc[np.isfinite(eligible['QLIKE'])]
                if finite_qlike.empty:
                    raise ValueError(f'{name}: no finite QLIKE values')
                qlike_idx = finite_qlike['QLIKE'].idxmin()
                selected[qlike_idx] = (selected.get(qlike_idx, '') + ', QLIKE').strip(', ')
            best = eligible.loc[list(selected)].copy().assign(estimator=name)
            if selection == 'both':
                best['Selected by'] = [selected[idx] for idx in selected]
            rows.append(best)
        overview = pd.concat(rows, ignore_index=True).sort_values('RMSE').reset_index(drop=True)
        _round_for_display(overview).to_excel(writer, sheet_name='Validation', index=False)
        _sort_and_format(writer, 'Validation')
    return path


def export_test_report(symbol, test_results, directory, suffix='results'):
    """Export Test sorted by QLIKE and predictions for its top two estimators.

    Predictions contains timestamps, current/target RV and, for each selected
    estimator, its hourly forecast, signed error and hourly QLIKE.
    Monthly summary rows and collapsible hourly groups are preserved.
    Validation and all individual algorithm sheets remain unchanged.
    """
    if not test_results:
        raise ValueError('test_results must not be empty')
    path = _report_path(symbol, directory, suffix)
    if not path.exists():
        raise FileNotFoundError(f'Validation workbook not found: {path}')
    test_rows = []
    for name, (summary, _) in test_results.items():
        test_rows.append(summary.assign(estimator=name))

    test_df = pd.concat(test_rows, ignore_index=True)
    test_df['QLIKE'] = pd.to_numeric(test_df['QLIKE'], errors='coerce')
    if not np.isfinite(test_df['QLIKE']).all():
        raise ValueError(f'{symbol}: Test contains missing or non-finite QLIKE values')
    test_df = test_df.sort_values('QLIKE', kind='stable').reset_index(drop=True)

    # Exactly the two top-ranked estimators (or one when only one is available).
    # Rankings use unrounded QLIKE values, never the rounded Excel display.
    selected_names = list(dict.fromkeys(test_df['estimator'].head(2)))
    selected_results = {name: test_results[name] for name in selected_names}
    full_predictions = prepare_predictions_table(selected_results)
    columns = ['forecast_time', 'target_time', 'current_rv', 'target_rv']
    for name in selected_names:
        columns.extend([name, f'{name}_error', f'{name}_qlike'])
    predictions = full_predictions.loc[:, columns]
    predictions, groups, summary_rows = prepare_monthly_predictions_table(predictions)

    with pd.ExcelWriter(path, engine='openpyxl', mode='a', if_sheet_exists='replace') as writer:
        predictions.to_excel(writer, sheet_name='Predictions', index=False)
        format_monthly_predictions_sheet(writer.sheets['Predictions'], groups, summary_rows)
        _round_for_display(test_df).to_excel(writer, sheet_name='Test', index=False)
        _sort_and_format(writer, 'Test')
    return path
