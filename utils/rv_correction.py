"""Monthly calibration from raw out-of-sample residuals, in fractional RV."""
import numpy as np
import pandas as pd
import config


def correction_identity():
    if config.RV_CORRECTION['enabled']:
        return {'rv_correction': dict(config.RV_CORRECTION), 'ratio_edges': list(config.RV_RATIO_BINS)}
    return {}


def calibrate(measured, context, stage, seed=None):
    settings = config.RV_CORRECTION
    result = measured.sort_index().copy()
    targets = context.target.sort_index()
    known = targets[np.isfinite(targets) & (targets > 0)].cummin().shift(freq=pd.Timedelta(hours=24))
    floor = known.reindex(result.index, method='ffill')
    if floor.isna().any():
        raise ValueError('No realized positive training target available for the RV floor')
    result['rv_floor'] = floor
    result['unbounded_prediction'] = result.predicted
    result['raw_prediction'] = result.predicted.clip(lower=floor)
    result['corrected_unbounded'] = result.raw_prediction
    result['predicted'] = result.raw_prediction
    if not settings['enabled']:
        return result, []
    denominator = {'RV1/RV30': 'rv_30', 'RV1/RV7': 'rv_7'}[settings['regime']]
    method = settings['method']
    if method not in ('mean', 'median') or settings['min_samples'] < 1:
        raise ValueError('Invalid RV correction method or min_samples')
    if not np.isfinite(settings['strength']):
        raise ValueError('RV correction strength must be finite')
    months = settings['lookback_months']
    if months is not None and (not isinstance(months, int) or months < 1):
        raise ValueError('lookback_months must be a positive integer or None')
    raw = result
    if seed is not None:
        raw = pd.concat([seed, result], verify_integrity=True)
    regime = pd.cut((context.rv_1/context[denominator]).reindex(raw.index),
                    [*config.RV_RATIO_BINS, np.inf], right=False)
    residual = raw.actual - raw.raw_prediction
    available = raw.index + pd.Timedelta(hours=24)
    log = []
    for month, block in result.groupby(result.index.to_period('M')):
        cutoff = month.start_time
        mask = (available <= cutoff) & np.isfinite(residual)
        if settings['lookback_months'] is not None:
            mask &= available > cutoff - pd.DateOffset(months=settings['lookback_months'])
        stats = residual[mask].groupby(regime[mask], observed=False).agg(['count','mean','median'])
        offsets = stats[method].where(stats['count'] >= settings['min_samples'], 0.) * settings['strength']
        if not settings['apply_on_'+stage.lower()]:
            offsets[:] = 0.
        result.loc[block.index,'corrected_unbounded'] = block.raw_prediction + regime.loc[block.index].map(offsets).astype(float).fillna(0)
        result.loc[block.index,'predicted'] = result.loc[block.index,'corrected_unbounded'].clip(lower=block.rv_floor)
        for interval, row in stats.iterrows():
            log.append({'Stage':stage, 'Month':str(month), 'Regime':settings['regime'], 'Range':str(interval),
                        'N':int(row['count']), 'Raw Mean Residual (pp)':100*row['mean'],
                        'Raw Median Residual (pp)':100*row['median'], 'Applied correction (pp)':100*offsets[interval]})
    return result, log
