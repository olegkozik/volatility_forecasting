import numpy as np
from .core import process_variance_series


def get_estimator(
    price_data, bars_per_year, window=None, return_var=False, clean=True
):
    log_ho = np.log(price_data["high"] / price_data["open"])
    log_lo = np.log(price_data["low"] / price_data["open"])
    log_co = np.log(price_data["close"] / price_data["open"])

    var = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)
    return process_variance_series(
        var,
        bars_per_year,
        window,
        return_var,
        clean
    )