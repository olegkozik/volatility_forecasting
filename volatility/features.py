from collections import defaultdict
import numpy as np
import pandas as pd
from config import ROOT, ESTIMATORS,INTERVALS
import constans
from volatility import estimators
from utils.utils import read_csv

INTERVAL_TO_MINUTES = {'1': 1, '5': 5, '15': 15, '30': 30, '60': 60, '240': 240, 'D': 1440}
HORIZON = 24
BASE_FEATURES = ['rv_1', 'rv_7', 'rv_30']
DOW_FEATURES = [f'dow_{i}' for i in range(1, 7)]


def calculate_mean_var(candles, sym, window_days: int, interval: str):
    price_data = candles.get_df(sym, interval)
    bars_per_year = constans.bars_per_year[interval]
    bars_per_day = (24 * 60) // INTERVAL_TO_MINUTES[interval]
    window = window_days * bars_per_day if window_days else None

    mean_var = 0
    for est_name in ESTIMATORS:
        model_cls = getattr(estimators, est_name)
        var = model_cls.get_estimator(
            price_data=price_data,
            bars_per_year=bars_per_year,
            return_var=True,
            window=window,
        )
        mean_var += var

    return mean_var / len(ESTIMATORS)


def calculate_har_features(candles, sym, intervals, timeframe='60'):
    averaged_var = defaultdict(dict)
    for window in (1, 7, 30):
        for interval in intervals:
            averaged_var[window][interval] = a = calculate_mean_var(candles, sym, window, interval)
    har_features = {}
    for window, intervals_dict in averaged_var.items():
        aligned = [intervals_dict[interval].resample(constans.interval_mask[timeframe], label='left').last() for interval in INTERVALS]
        har_features[window] = (sum(aligned) / len(aligned)) ** 0.5

    return pd.DataFrame({
        'rv_1': har_features[1],
        'rv_7': har_features[7],
        'rv_30': har_features[30],
    })


def calculate_returns_volume(sym):
    file_path = ROOT / 'market_data' / sym / f'{sym}_60.csv.gz'
    df = read_csv(file_path)
    df.index = pd.to_datetime(df.index)

    features = pd.DataFrame({
        'vol_D': df['volume'].rolling(24).sum(),
        'vol_W': df['volume'].rolling(168).sum(),
        'ret_D': np.log(df['close'] / df['close'].shift(24)),
        'ret_W': np.log(df['close'] / df['close'].shift(7 * 24)),
    })
    return features


def add_percentile_ranks(df):
    # Preserve the original 8,760-observation historical percentile calculation.
    def quantile(window):
        history = window[:-1]
        current_rv = window[-1]
        return np.mean(history <= current_rv)

    for window in (1, 7, 30):
        df[f'prank_{window}'] = df[f'rv_{window}'].rolling(8761).apply(quantile, raw=True)
    return df


def prepare_features(candles, sym, intervals, timeframe='60', with_target=True):
    har = calculate_har_features(candles, sym, intervals, timeframe)
    returns_volume = calculate_returns_volume(sym)

    df = har.join(returns_volume)
    add_percentile_ranks(df)
    df['dvol'] = candles.get_df(sym, 'dvol')['close'].shift(1) / 100
    df['day_of_week'] = df.index.day_of_week
    df = pd.get_dummies(
        df, columns=['day_of_week'], prefix='dow',
        drop_first=True, dtype=int
    )

    # Keep model columns stable, even if one weekday is absent in a short slice.
    for col in DOW_FEATURES:
        if col not in df.columns:
            df[col] = 0

    # Shift the feature index because bybit timestamps indicate candle open time
    df.index += pd.Timedelta(hours=1)
    if with_target:
        df['target'] = df.dropna()['rv_1'].shift(-HORIZON)
    return df.dropna()
