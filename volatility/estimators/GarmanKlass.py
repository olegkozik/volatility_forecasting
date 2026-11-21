import math
import numpy as np
from .core import process_variance_series


def get_estimator(
    price_data, bars_per_year, window=None, return_var=False, clean=True
):
    log_hl = np.log(price_data["high"] / price_data["low"])
    log_co = np.log(price_data["close"] / price_data["close"].shift(1))
    a = 2 * math.log(2) - 1

    var = 0.5 * (log_hl**2) - a * (log_co**2)
    return process_variance_series(
        var,
        bars_per_year,
        window,
        return_var,
        clean,
        df_adjust=True
    )