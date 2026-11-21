import time
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import joblib
import pandas as pd
from config import SYMBOLS, INTERVALS, UPDATE_DATA
import numpy as np
import data
from volatility.features import prepare_features
from logger_setup import setup_logger
from utils.excel_utils import (
    prepare_monthly_predictions_table, format_monthly_predictions_sheet,
)

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / 'models'
LIVE_DIR = ROOT / 'live_results'


def live_prediction_columns(models):
    columns = ['forecast_time', 'target_time', 'current_rv', 'target_rv']
    for name in models:
        columns.extend([name, f'{name}_error', f'{name}_qlike'])
    return columns


def add_live_prediction_errors(df, models):
    """Compute hourly signed errors and QLIKE for selected models."""
    df = df.copy()
    actual = pd.to_numeric(df['target_rv'], errors='coerce')
    for name in models:
        predicted = pd.to_numeric(df[name], errors='coerce')
        ratio = np.maximum(actual ** 2, 1e-12) / np.maximum(predicted ** 2, 1e-12)
        df[f'{name}_error'] = predicted - actual
        df[f'{name}_qlike'] = ratio - np.log(ratio) - 1
    return df.reindex(columns=live_prediction_columns(models))


def run():
    global logger
    logger = setup_logger(__name__)
    forecasters = {}

    for sym in SYMBOLS:
        candles = data.Data(sym, INTERVALS)
        forecasters[sym] = LiveForecaster(sym, candles)

    last_hour = None

    while True:
        now = datetime.now(timezone.utc)
        print(now, 'heartbeat')
        logger.info("heartbeat")

        if now.minute == 0 and now.second >= 5 and last_hour != now.replace(minute=0, second=0, microsecond=0):
            last_hour = now.replace(minute=0, second=0, microsecond=0)
            for forecaster in forecasters.values():
                forecaster.process(last_hour)

        next_minute = datetime.now(timezone.utc).replace(second=0, microsecond=0) + timedelta(minutes=1)
        time.sleep(max(0, (next_minute - datetime.now(timezone.utc)).total_seconds() + 5))

def utc_naive(ts):
    # Existing feature indices are naive; interpret them as UTC.
    value = pd.Timestamp(ts)
    return value.tz_convert('UTC').tz_localize(None) if value.tzinfo else value


class LiveForecaster:
    def __init__(self, sym, candles):
        self.sym = sym
        self.candles = candles
        self.xlsx_path = LIVE_DIR / f'{sym}_live.xlsx'
        self.csv_path = LIVE_DIR / f'{sym}_live.csv'
        LIVE_DIR.mkdir(parents=True, exist_ok=True)
        self.models = self.load_models()

    def load_models(self):
        models = {}
        for path in sorted(MODELS_DIR.glob(f'{self.sym}_*.joblib')):
            if path.name.startswith(f'{self.sym}_HAR_'):
                continue
            if path.stem == f'{self.sym}_HAR' or path.stem.endswith('_final'):
                continue
            name = path.stem[len(self.sym) + 1:]
            models[name] = joblib.load(path)

        if not models:
            raise FileNotFoundError(f'No saved models for {self.sym} in {MODELS_DIR}')

        return models

    def read_log(self):
        if self.xlsx_path.exists():
            df = pd.read_excel(self.xlsx_path)
        elif self.csv_path.exists():
            df = pd.read_csv(self.csv_path)
        else:
            return pd.DataFrame()
        # The Excel sheet includes two presentation-only summary rows per month.
        # Exclude them before updating targets or appending new hourly predictions.
        if 'forecast_time' in df.columns:
            summary = df['forecast_time'].astype(str).str.fullmatch(
                r'\d{4}-\d{2} \| (?:MAE / QLIKE|RMSE)'
            )
            df = df.loc[~summary].copy().reset_index(drop=True)
        for column in ('forecast_time', 'target_time'):
            df[column] = pd.to_datetime(df[column], utc=True)
        return df

    def update_targets(self, log, rv, as_of):
        if log.empty:
            return log

        rv = rv.copy()
        rv.index = pd.to_datetime(rv.index)
        rv.index = rv.index.tz_convert('UTC').tz_localize(None) if rv.index.tz is not None else rv.index

        for idx, row in log[log['target_rv'].isna()].iterrows():
            target_time = utc_naive(row['target_time'])
            if target_time <= as_of and target_time in rv.index:
                value = rv.loc[target_time]
                if pd.notna(value):
                    log.at[idx, 'target_rv'] = float(value)

        return add_live_prediction_errors(log, self.models)

    def save_log(self, log):
        columns = live_prediction_columns(self.models)
        log = log.reindex(columns=columns)
        export = log.copy()
        for column in ('forecast_time', 'target_time'):
            export[column] = pd.to_datetime(export[column], utc=True).dt.tz_localize(None)

        # Monthly summaries and collapsed groups are an Excel presentation layer.
        # The in-memory log remains one row per hourly forecast.
        export, groups, summary_rows = prepare_monthly_predictions_table(export)

        temp_path = self.xlsx_path.with_name(f'{self.sym}_live.tmp.xlsx')
        try:
            with pd.ExcelWriter(temp_path, engine='openpyxl') as writer:
                export.to_excel(writer, sheet_name='Live', index=False)
                format_monthly_predictions_sheet(writer.sheets['Live'], groups, summary_rows)
            os.replace(temp_path, self.xlsx_path)
        finally:
            if temp_path.exists():
                temp_path.unlink()

    def process(self, close_time):
        close_time = utc_naive(close_time)
        self.candles.load_data(self.sym)
        df = prepare_features(self.candles, self.sym, INTERVALS, with_target=False)

        if df.empty:
            raise ValueError(f'{self.sym}: no complete feature rows')

        available = df.index[df.index <= close_time]
        if available.empty:
            raise ValueError(f'{self.sym}: no available features before {close_time}')

        feature_time = available[-1]
        if feature_time != close_time:
            logger.warning(f'{self.sym}: requested {close_time}, last available {feature_time}')

        log = self.read_log()
        log = self.update_targets(log, df['rv_1'], feature_time)

        timestamp = pd.Timestamp(feature_time, tz='UTC')
        exists = not log.empty and (log['forecast_time'] == timestamp).any()

        if not exists:
            row = df.loc[[feature_time]]
            record = {
                'forecast_time': timestamp,
                'target_time': timestamp + pd.Timedelta(hours=24),
                'current_rv': float(row['rv_1'].iloc[0]),
            }

            for name, saved in self.models.items():
                missing = set(saved['features']) - set(row.columns)
                if missing:
                    raise ValueError(f'{self.sym} {name}: missing features {missing}')
                record[name] = float(saved['model'].predict(row[saved['features']])[0])

            record['target_rv'] = float('nan')
            log = pd.concat([log, pd.DataFrame([record])], ignore_index=True)

        log = log.sort_values('forecast_time').reset_index(drop=True)
        self.save_log(log)
        return log.iloc[-1]

