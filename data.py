import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import requests
import config
import constans
import pandas as pd
from utils.utils import read_csv


class Data:
    def __init__(self, sym: str, intervals: list[str]):
        self.sym = sym
        self.intervals = intervals + ['60']
        self._df_cache: dict[str, dict[str, pd.DataFrame]] = {sym: {}}
        self.dir = config.ROOT / 'market_data' / sym
        self.dir.mkdir(parents=True, exist_ok=True)

    def get_df(self, symbol: str, interval: str) -> pd.DataFrame:
        return self._df_cache[symbol][interval]

    def load_data(self, symbol: str) -> None:
        dvol_updated = True
        if config.UPDATE_DATA:
            self.update_klines(symbol, self.dir)
            dvol_updated = self.download_dvolv(symbol, self.dir)
            self.restore_klines(symbol, self.dir)

        for interval in self.intervals:
            path = self.dir  / f"{self.sym}_{interval}.csv.gz"
            self._df_cache[symbol][interval] = read_csv(path)
        path = self.dir / f"dvol_{self.sym.lower()}.csv.gz"
        if not path.exists():
            raise FileNotFoundError(f'{symbol}: no cached DVOL data to use for forecasting: {path}')
        dvol = read_csv(path)
        if getattr(config, 'LIVE', False) and not dvol_updated:
            # Live-only fallback. Do not write synthetic values to historical data.
            # Carry the last known DVOL to the latest available hourly candle.
            dvol = dvol.sort_index()
            dvol = dvol.loc[dvol.index <= self._df_cache[symbol]['60'].index.max()]
            if dvol.empty or dvol['close'].dropna().empty:
                raise ValueError(f'{symbol}: no known DVOL value available for Live fallback')
            last_known = dvol['close'].last_valid_index()
            latest_hour = self._df_cache[symbol]['60'].index.max()
            missing_hours = pd.date_range(
                start=last_known + pd.Timedelta(hours=1),
                end=latest_hour,
                freq='h',
            )
            if len(missing_hours):
                # All DVOL OHLC fields take the last observed values; no new
                # observations are fabricated in the on-disk source file.
                dvol = dvol.reindex(dvol.index.union(missing_hours)).ffill()
                print(f'{symbol}: DVOL API unavailable; using last known DVOL '
                      f'({last_known}) through {latest_hour} for Live only')
        self._df_cache[symbol]['dvol'] = dvol


    def update_klines(self, sym: str, dir: Path) -> None:
        symbol = sym + 'USDT'
        interval = '1'
        file_path = dir / f"{sym}_{interval}.csv.gz"
        url = f'https://api.bybit.com/v5/market/kline'

        if not file_path.exists():
            params = {'category': 'linear', "symbol": symbol, "interval": 'M', "limit": 1000}
            monthly_klines = requests.get(url, params=params).json()['result']['list'][::-1]
            current_start_date = int(monthly_klines[0][0])
            prev_last_candle_time = None
        else:
            df = pd.read_csv(file_path)
            last_existing_time = self.data_checker(df, file_path)
            current_start_date = last_existing_time + int(interval) * 60000
            prev_last_candle_time = last_existing_time

        while True:
            all_klines = []
            print('downloading klines', symbol.lower(), pd.to_datetime(current_start_date, unit='ms'))
            params = {'category': 'linear', "symbol": symbol, "interval": interval, "limit": 1000, 'start': current_start_date}
            klines = requests.get(url, params=params).json()['result']

            if ('list' not in klines) or (len(klines['list']) == 0):
                print('resting for 30 sec...')
                time.sleep(30)
                print('proceed downloading')
                raise RestartException()

            candles = klines['list'][::-1]

            if len(klines['list']) < 1000:
                all_klines.extend(candles[:-1])
            else:
                all_klines.extend(candles)
            last_candle_time = int(candles[-1][0])
            candles = pd.DataFrame(all_klines, columns=['ts', 'open', 'high', 'low', 'close', 'volume', 'to'])
            candles['ts'] = pd.to_datetime(candles['ts'].astype('int64'), unit='ms')
            candles.set_index('ts').drop(columns='to').to_csv(file_path, mode='a', header=not file_path.exists(), index_label='ts', compression='gzip')

            if len(candles) < 1000:
                break

            if prev_last_candle_time == last_candle_time:
                break

            current_start_date = last_candle_time + int(interval) * 60000
            prev_last_candle_time = last_candle_time

    def data_checker(self, df, file_path: Path) -> int:
        df['ts'] = pd.to_datetime(df['ts'])
        expected_delta = pd.Timedelta(minutes=1)
        breaks = df['ts'].diff().iloc[1:] != expected_delta

        if breaks.any():
            first_bad_pos = breaks.to_numpy().nonzero()[0][0] + 1
            df = df.iloc[:first_bad_pos].copy()
            df.to_csv(file_path, index=False)

        return int(df['ts'].iloc[-1].value // 1_000_000)

    def download_dvolv(self, sym: str, dir: Path) -> bool:
        file_path = dir / f"dvol_{sym.lower()}.csv.gz"
        url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
        current_start = datetime(2020, 1, 1)
        end_dt = datetime.now()
        step = timedelta(hours=1000)

        all_rows = []
        print('download dvol', sym.lower())
        with requests.Session() as session:
            while current_start < end_dt:
                current_end = min(current_start + step, end_dt)
                params = {
                    "currency": sym.upper(),
                    "start_timestamp": int(current_start.timestamp() * 1000),
                    "end_timestamp": int(current_end.timestamp() * 1000),
                    "resolution": "3600",
                }

                try:
                    response = session.get(url, params=params, timeout=30)
                    if response.status_code == 503:
                        print(f'{sym}: Deribit DVOL temporarily unavailable (HTTP 503); '
                              'keeping existing DVOL file')
                        return False
                    response.raise_for_status()
                    data = response.json()
                except (requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout,
                        requests.exceptions.JSONDecodeError) as exc:
                    print(f'{sym}: Deribit DVOL request failed ({exc}); '
                          'keeping existing DVOL file')
                    return False
                if data.get('error'):
                    if data['error'].get('code') == 11051:
                        print(f'{sym}: Deribit maintenance; keeping existing DVOL file')
                        return False
                    raise RuntimeError(data['error'])

                rows = data.get("result", {}).get("data", [])
                all_rows.extend(rows)
                current_start = current_end + timedelta(milliseconds=1)
                time.sleep(0.1)

        df = pd.DataFrame(
            all_rows,
            columns=["ts", "open", "high", "low", "close"]
        )

        df["ts"] = pd.to_datetime(df["ts"], unit="ms")

        df = df[
            ["ts", "open", "high", "low", "close"]
        ].drop_duplicates(subset="ts").sort_values("ts")

        if df.empty:
            return True
        df.to_csv(file_path, index=False, compression="gzip")
        return True

    def restore_klines(self, sym: str, dir: Path) -> None:
        core_df = pd.DataFrame(pd.read_csv(dir / f"{sym}_1.csv.gz"))
        core_df.set_index('ts', inplace=True)
        for interval in [i for i in self.intervals if i != '1']:
            print('restore klines', sym.lower(), interval)
            df = core_df
            out_path = dir / f"{sym}_{interval}.csv.gz"
            if out_path.exists():
                file = pd.read_csv(out_path)
                start = file['ts'].iloc[-1]
                df = df[df.index >= start]
            df.index = pd.to_datetime(df.index)
            df = df.resample(constans.interval_mask[interval]).agg(
                {'open': 'first', 'high': 'max', 'low': 'min', 'close': 'last', 'volume': 'sum'})
            df['volume'] = df['volume'].round(6)
            if out_path.exists():
                # avoid duplicating the last saved candle
                df.drop(index=df.index[0], axis=0, inplace=True)
            df.drop(index=df.index[-1], axis=0, inplace=True)  # exclude potentially incomplete candle
            df.to_csv(out_path, mode='a', header=not out_path.exists(), index_label='ts', compression='gzip')


class RestartException(Exception):
    pass