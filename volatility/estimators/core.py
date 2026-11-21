import numpy as np


def process_variance_series(
    var_series,
    bars_per_year,
    window=None,
    return_var=False,
    clean=True,
    df_adjust=False,
):
    """Convert per-bar variance estimates to annualized variance or volatility."""
    if window:
        if df_adjust:
            # Apply sample variance correction
            roll_var = var_series.rolling(window=window).sum() / (window - 1)
        else:
            roll_var = var_series.rolling(window=window).mean()

        roll_var_annual = roll_var * bars_per_year

        if return_var:
            result = roll_var_annual
        else:
            result = np.sqrt(roll_var_annual)

        return result.dropna() if clean else result

    else:
        n = len(var_series)
        min_n = 2 if df_adjust else 1
        if n < min_n:
            return np.nan

        denom = (n - 1) if df_adjust else n
        var_val = np.sum(var_series) / denom
        var_annual = var_val * bars_per_year

        return var_annual if return_var else var_annual ** 0.5
