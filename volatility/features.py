import numpy as np
import pandas as pd
from config import MARKET_DATA_ROOT, ESTIMATORS
import constans
from volatility import estimators
from utils.utils import read_csv

INTERVAL_TO_MINUTES = {'1': 1, '5': 5, '15': 15, '30': 30, '60': 60, '240': 240, 'D': 1440}
HORIZON = 24
DOW_FEATURES = [f'dow_{i}' for i in range(1, 7)]
# Calendar shares of the NEXT 24 hours, one per weekday except Monday (baseline).
# Prefix "dow_" keeps the same no-scaling treatment as old day-of-week dummies.
CALENDAR_FEATURES = [f'dow_share_{i}' for i in range(1, 7)]

har_features = ['rv_1', 'rv_7', 'rv_30']
har_d_features = ['rv_1', 'rv_7', 'dvol']
har_d_dow = har_d_features + DOW_FEATURES
har_x_all = har_d_features + DOW_FEATURES + ['vol_D', 'vol_W', 'ret_D', 'ret_W', 'prank_1', 'prank_7', 'prank_30']

EXPERIMENTS = {
    'HAR': har_features,
    'HAR-DOW': har_features + DOW_FEATURES,
    'HAR-HOUR': har_features + CALENDAR_FEATURES,
    'HAR-Calendar': har_features + DOW_FEATURES + CALENDAR_FEATURES,
    'HAD': har_d_features,
    'HAD-DOW': har_d_features + DOW_FEATURES,
    'HAD-HOUR': har_d_features + CALENDAR_FEATURES,
    'HAD-Calendar': har_d_features + DOW_FEATURES + CALENDAR_FEATURES,
    'HAD-X': har_x_all,
    'HAD-X-Calendar': har_x_all + CALENDAR_FEATURES,
}


def add_forward_calendar_features(df):
    """Represent the next 24 UTC hours as shares of Tue..Sun (Monday is baseline).

    Example: Sunday 23:00 -> Sunday=1/24 and Monday=23/24.
    At Monday 00:00 -> Monday=24/24. Thus features change smoothly
    across midnight rather than jumping between categorical day dummies.

    Must run AFTER shifting candle-open timestamps to forecast-origin time.
    Legacy ``dow_1``..``dow_6`` columns are kept in prepare_features only so
    previously saved live models can continue to predict until retrained.
    """
    index = pd.DatetimeIndex(df.index)
    if index.tz is not None:
        index = index.tz_convert('UTC')

    weekday = np.asarray(index.dayofweek)
    # In a fixed 24h horizon, the forward window spans exactly two UTC dates.
    next_day_share = np.asarray(
        (index - index.normalize()) / pd.Timedelta(days=1), dtype=float
    )
    current_day_share = 1.0 - next_day_share
    next_weekday = (weekday + 1) % 7

    for day in range(1, 7):
        df[f'dow_share_{day}'] = (
            np.where(weekday == day, current_day_share, 0.0)
            + np.where(next_weekday == day, next_day_share, 0.0)
        )
    return df


def calculate_mean_var(candles, sym, window_days: int, interval: str):
    price_data = candles.get_df(sym, interval)
    bars_per_year = constans.bars_per_year[interval]
    bars_per_day = 1440 // INTERVAL_TO_MINUTES[interval]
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


def calculate_har_features(candles, sym, intervals, timeframe):
    target_step = pd.Timedelta(minutes=INTERVAL_TO_MINUTES[timeframe])
    target_opens = candles.get_df(sym, timeframe).index
    target_closes = target_opens + target_step
    har_features = {}
    for window in (1, 7, 30):
        aligned = []
        for interval in intervals:
            variance = calculate_mean_var(candles, sym, window, interval)
            source_step = pd.Timedelta(minutes=INTERVAL_TO_MINUTES[interval])
            # Candle timestamps are opens. Each estimate is available at its close.
            variance = variance.shift(freq=source_step)
            latest = variance.reindex(target_closes, method='ffill',
                                      tolerance=source_step - pd.Timedelta(1, 'ns'))
            aligned.append(latest.set_axis(target_opens))
        har_features[window] = (sum(aligned) / len(aligned)) ** 0.5

    return pd.DataFrame({
        'rv_1': har_features[1],
        'rv_7': har_features[7],
        'rv_30': har_features[30],
    })


def calculate_returns_volume(sym, timeframe):
    file_path = MARKET_DATA_ROOT / sym / f'{sym}_{timeframe}.csv.gz'
    df = read_csv(file_path)
    df.index = pd.to_datetime(df.index)
    bars_per_day = 1440 // INTERVAL_TO_MINUTES[timeframe]

    features = pd.DataFrame({
        'vol_D': df['volume'].rolling(bars_per_day).sum(),
        'vol_W': df['volume'].rolling(bars_per_day * 7).sum(),
        'ret_D': np.log(df['close'] / df['close'].shift(bars_per_day)),
        'ret_W': np.log(df['close'] / df['close'].shift(bars_per_day * 7)),
    })
    return features


def add_percentile_ranks(df, timeframe):
    bars_per_day = 1440 // INTERVAL_TO_MINUTES[timeframe]
    lookback = 365 * bars_per_day + 1
    for window in (1, 7, 30):
        rank = df[f'rv_{window}'].rolling(lookback).rank(method='max')
        df[f'prank_{window}'] = (rank - 1) / (lookback - 1)

    return df


def prepare_features(candles, sym, intervals, timeframe, with_target=True):
    har = calculate_har_features(candles, sym, intervals, timeframe)
    returns_volume = calculate_returns_volume(sym, timeframe)
    df = har.join(returns_volume)
    add_percentile_ranks(df, timeframe)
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
    df.index += pd.Timedelta(minutes=INTERVAL_TO_MINUTES[timeframe])
    dvol = candles.get_df(sym, 'dvol')['close'].copy() / 100
    dvol.index = dvol.index + pd.Timedelta(hours=1)
    df['dvol'] = dvol.reindex(df.index, method='ffill')
    # Calendar exposure is measured from the forecast origin, after shifting.
    add_forward_calendar_features(df)
    weekend_share = df['dow_share_5'] + df['dow_share_6']
    df['dvol_x_weekend_share'] = df['dvol'] * weekend_share
    df['rv1_x_weekend_share'] = df['rv_1'] * weekend_share
    df['rv1_minus_rv7_x_weekend_share'] = (df['rv_1'] - df['rv_7']) * weekend_share
    if with_target:
        df['target'] = df['rv_1'].shift(freq=-pd.Timedelta(hours=HORIZON))
    return df.dropna()
