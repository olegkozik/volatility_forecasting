"""Unrounded, hourly out-of-sample predictions for downstream charting.

The validation and test exporters share this long-form CSV schema. Every row
represents one forecast made by one algorithm/feature configuration. Files are
written atomically, and rerunning a stage replaces only that stage's CSV.
"""

from contextlib import contextmanager
import os
from pathlib import Path
import tempfile

from utils.excel_utils import qlike_losses
import numpy as np
import pandas as pd

from config import EXPERIMENT_ROOT, EXPERIMENT_SUFFIX

HORIZON_HOURS = 24
COLUMNS = [
    'forecast_time', 'target_time', 'stage', 'model', 'features',
    'current_rv', 'target_rv', 'prediction', 'error', 'qlike',
]


def prediction_rows(measured: pd.DataFrame, *, stage: str, model: str,
                    features: str) -> pd.DataFrame:
    """Convert existing forecast-origin measurements into chart-ready rows.

    Values are in the same RV units as the model. ``error = prediction -
    target_rv`` and QLIKE matches the existing report calculation.
    """
    required = {'actual', 'predicted', 'naive'}
    missing = required - set(measured.columns)
    if missing:
        raise ValueError(f'{model}/{features}: missing columns: {sorted(missing)}')
    if not isinstance(measured.index, pd.DatetimeIndex):
        raise TypeError('Hourly predictions require a DatetimeIndex')
    if measured.index.has_duplicates:
        raise ValueError(f'{model}/{features}: duplicate forecast timestamps')

    origin = pd.to_datetime(measured.index, utc=True)
    actual = pd.to_numeric(measured['actual'], errors='raise').to_numpy(dtype=float)
    predicted = pd.to_numeric(measured['predicted'], errors='raise').to_numpy(dtype=float)
    current = pd.to_numeric(measured['naive'], errors='raise').to_numpy(dtype=float)
    loss = qlike_losses(actual,predicted)
    frame = pd.DataFrame({
        'forecast_time': origin.tz_localize(None),
        'target_time': (origin + pd.Timedelta(hours=HORIZON_HOURS)).tz_localize(None),
        'stage': stage,
        'model': model,
        'features': features,
        'current_rv': current,
        'target_rv': actual,
        'prediction': predicted,
        'error': predicted - actual,
        'qlike': loss,
    }, columns=COLUMNS)
    for col in ("unbounded_prediction","rv_floor","corrected_unbounded","raw_prediction", "train_mae_pp", "train_rmse_pp"):
        if col in measured:
            frame[col] = measured[col].to_numpy()
    if "raw_prediction" in frame:
        frame["corrected_prediction"] = predicted
    return frame


@contextmanager
def history_writer(symbol: str, stage: str, resolution: str, directory: Path | None = None):
    """Yield an append callable and atomically publish a CSV on success.

    Only one writer per (symbol, stage) should operate at a time. Validation
    and test tasks already run once per symbol in separate processes.
    """
    if stage not in ('validation', 'test'):
        raise ValueError('Only validation and test stages are supported')
    directory = Path(directory) if directory is not None else EXPERIMENT_ROOT / 'data' / 'predictions'
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'{symbol}_{resolution}_{stage}{EXPERIMENT_SUFFIX}'
    target = directory / f'{stem}.csv'
    handle, tmp_name = tempfile.mkstemp(
        dir=directory, prefix=f'.{stem}_', suffix='.tmp'
    )
    written = False
    try:
        with os.fdopen(handle, 'w', encoding='utf-8', newline='') as csvfile:
            def append(measured: pd.DataFrame, model: str, features: str) -> None:
                nonlocal written
                if measured.empty:
                    return
                rows = prediction_rows(
                    measured, stage=stage, model=model, features=features
                )
                rows.to_csv(
                    csvfile, index=False, header=not written,
                    date_format='%Y-%m-%dT%H:%M:%SZ',
                    float_format='%.17g',
                )
                written = True
            yield append
            if not written:
                raise ValueError(f'{symbol}/{stage}: no predictions to export')
            csvfile.flush()
            os.fsync(csvfile.fileno())
        os.replace(tmp_name, target)
    finally:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
