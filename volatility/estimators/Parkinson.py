import math
import numpy as np
from .core import process_variance_series


def get_estimator(
    price_data, bars_per_year, window=None, return_var=False, clean=True
):
    k = 1.0 / (4.0 * math.log(2.0))
    var = k * (np.log(price_data["high"] / price_data["low"]) ** 2)
    return process_variance_series(
        var,
        bars_per_year,
        window,
        return_var,
        clean
    )