import numpy as np
import math


def get_estimator(
        price_data, bars_per_year, window=None, return_var=False, clean=True
):
    log_ho = np.log(price_data["high"] / price_data["open"])
    log_lo = np.log(price_data["low"] / price_data["open"])
    log_co = np.log(price_data["close"] / price_data["open"])
    log_oc = np.log(price_data["open"] / price_data["close"].shift(1))
    rs_var = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)

    n = window if window is not None else len(price_data.dropna())
    if n <= 1:
        return np.nan

    k = 0.34 / (1.34 + (n + 1) / (n - 1))

    if window:
        var_o = log_oc.rolling(window=window).var()
        var_c = log_co.rolling(window=window).var()
        var_rs = rs_var.rolling(window=window).mean()
        yz_day_var = var_o + k * var_c + (1 - k) * var_rs
        yz_annual = yz_day_var * bars_per_year
        result = yz_annual if return_var else np.sqrt(yz_annual)
        return result.dropna() if clean else result

    else:
        var_o = log_oc.var(ddof=1)
        var_c = log_co.var(ddof=1)
        var_rs = rs_var.mean()
        var = var_o + k * var_c + (1 - k) * var_rs
        var_annual = var * bars_per_year

        if return_var:
            return var_annual
        else:
            return math.sqrt(var_annual)