import numpy as np
from .core import process_variance_series


def get_estimator(
    price_data, bars_per_year, window=None, return_var=False, clean=True
):
    var = (np.log(price_data["close"] / price_data["close"].shift(1))) ** 2
    return process_variance_series(
        var,
        bars_per_year,
        window,
        return_var,
        clean
    )
