"""Report-only diagnostics for annualized RV forecasts stored as fractions."""
from hashlib import sha256
import numpy as np
import pandas as pd
from utils.excel_utils import BEST_FILL, qlike_losses

KEY = ['Estimator', 'Features', 'Stage']
METRICS = 'Error metrics'
PERCENTILES = 'Error percentiles'
THRESHOLDS = 'Error_Thresholds'
DIAGNOSTICS = 'Metric diagnostics'
SKILL = 'Skill_Score'
COMPARISON = 'Validation_vs_Test'
SHEETS = (METRICS, PERCENTILES, THRESHOLDS, DIAGNOSTICS, SKILL, COMPARISON)
LOSSES = ['MAE (pp)', 'RMSE (pp)', 'Median AE (pp)', 'P90 AE (pp)', 'P95 AE (pp)', 'QLIKE']
COMPARE = ['Mean actual RV (pp)', *LOSSES[:-1], 'NMAE (%)', 'NRMSE (%)', 'Bias (pp)', 'QLIKE']
LEVELS = (*range(10, 100, 10), 95, 99, 100)
LIMITS = (1, 2, 3, 5, 10, 15, 20, 25, 30)


REGIMES = ('Errors_by_Actual_RV', 'Errors_by_Current_RV', 'Errors_by_RV_Dynamics', 'Current_RV_by_day')
DETAIL = ('Errors_by_Day', 'Errors_by_Month', 'RV_Correction', 'Correction_Comparison')
SHEETS += REGIMES + DETAIL

# Export schema only. The full metric tables and tuning interface stay unchanged.
REPORT_SCHEMA = 8
DISTRIBUTION = 'Error_Distribution'
CALENDAR = 'Errors_by_Calendar'
BASELINE_COMPARISON = 'Comparison_with_Baseline'
TARGET = 'Target Transform'
MAIN_METRICS = ['MAE (pp)', 'RMSE (pp)', 'QLIKE', 'Bias (pp)']
EXTRA_METRICS = ['Median AE (pp)', 'P90 AE (pp)', 'P95 AE (pp)', 'Under (%)',
                 'Under MAE (pp)', 'Over MAE (pp)']
SUMMARY_COLUMNS = [*KEY, TARGET, 'Hyperparameters', 'N', 'Mean actual RV (pp)',
                   'Months', 'Start', 'End', *MAIN_METRICS, *EXTRA_METRICS]
BREAKDOWN_COLUMNS = [*KEY, TARGET, 'N', 'Mean actual RV (pp)', *MAIN_METRICS, 'P95 AE (pp)']
DIAGNOSTIC_COLUMNS = ['Raw Mean Residual (pp)', 'Raw Median Residual (pp)',
                      'Minimum floor (pp)', 'Maximum floor (pp)', 'Raw clipped N',
                      'Raw clipped (%)', 'Corrected clipped N', 'Corrected clipped (%)',
                      'MAE Train (pp)', 'RMSE Train (pp)']
REPORT_REGIMES = REGIMES[:3]
REPORT_BASE_SHEETS = (METRICS, *REPORT_REGIMES, CALENDAR)
REPORT_OPTIONAL_SHEETS = DETAIL[2:]
REPORT_SHEETS = (*REPORT_BASE_SHEETS, COMPARISON, BASELINE_COMPARISON, *REPORT_OPTIONAL_SHEETS)


def required_report_sheets(stage):
    return [*REPORT_BASE_SHEETS, *(['Predictions'] if stage == 'Test' else [])]


def stage_tables(csv_path, algorithms, stage, context=None):
    from config import TEST_START
    cutoff = pd.Timestamp(TEST_START, tz='UTC')
    parts = {}
    columns = ['model', 'features', 'stage', 'forecast_time', 'target_time', 'target_rv', 'prediction']
    for chunk in pd.read_csv(csv_path, usecols=lambda col: col in columns or col in ("rv_floor","unbounded_prediction","corrected_unbounded","current_rv","raw_prediction","train_mae_pp","train_rmse_pp"), chunksize=150_000):
        chunk = chunk.loc[chunk.model.isin(algorithms)].copy()
        if chunk.empty:
            continue
        if not chunk.stage.eq(stage.lower()).all():
            raise ValueError(f'Mixed stages in {csv_path}')
        for col in ('forecast_time', 'target_time'):
            chunk[col] = pd.to_datetime(chunk[col], utc=True, errors='raise')
        if not (chunk.target_time - chunk.forecast_time).eq(pd.Timedelta(hours=24)).all():
            raise ValueError(f'Invalid timestamps or horizon in {csv_path}')
        if ((stage == 'Test' and chunk.forecast_time.min() < cutoff) or
                (stage == 'Validation' and chunk.target_time.max() >= cutoff)):
            raise ValueError(f'{stage} crosses test boundary in {csv_path}')
        for key, block in chunk.groupby(['model', 'features']):
            parts.setdefault(key, []).append(block)
    if set(algorithms) != {key[0] for key in parts}:
        raise ValueError(f'Missing model predictions in {csv_path}')
    tables = pooled_tables(parts, stage)
    details = {sheet: [] for sheet in DETAIL}
    for key, blocks in parts.items():
        frame = pd.concat(blocks)
        months = frame.forecast_time.dt.strftime('%Y-%m')
        day = np.where(frame.target_time.dt.day_of_week >= 5, 'Weekend', 'Weekday')
        for sheet, label, groups in [(DETAIL[0],'Day',day),(DETAIL[1],'Month',months)]:
            for value, block in frame.groupby(groups):
                details[sheet].append({label:value, "Start":block.forecast_time.min().tz_localize(None),
                                       "End":block.forecast_time.max().tz_localize(None), **flat_metrics(pooled_tables({key:[block]}, stage))})
        if 'raw_prediction' in frame:
            values = frame[['raw_prediction','prediction','target_rv']]
            paired = frame.loc[(np.isfinite(values) & (values>0)).all(axis=1)]
            for label,col in [('Raw','raw_prediction'),('Corrected','prediction')]:
                block = paired.assign(prediction=paired[col])
                details[DETAIL[3]].append({'Forecast':label, **flat_metrics(pooled_tables({key:[block]}, stage))})
    tables.update({sheet:pd.DataFrame(rows) if rows else pd.DataFrame(columns=KEY)
                   for sheet,rows in details.items()})
    tables.update(regime_tables(parts, stage, context))
    return tables


def pooled_tables(parts, stage):
    rows = {sheet: [] for sheet in (METRICS, PERCENTILES, THRESHOLDS, DIAGNOSTICS)}
    for (model, features), blocks in parts.items():
        frame = pd.concat(blocks).sort_values('forecast_time')
        if frame.forecast_time.duplicated().any():
            raise ValueError(f'Duplicate forecast in {stage}/{model}/{features}')
        values = frame[['target_rv','prediction']].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
        finite = np.isfinite(values).all(axis=1)
        positive = (values > 0).all(axis=1)
        valid = finite & positive
        key = dict(zip(KEY, (model, features, stage)))
        valid_frame = frame.loc[valid]
        actual, pred = values[valid].T
        sample = sha256(pd.util.hash_pandas_object(valid_frame[['forecast_time','target_time']], index=False).values.tobytes()
                        + actual.tobytes()).hexdigest()
        n = len(actual)
        rows[DIAGNOSTICS].append({**key, 'Raw N': len(frame), 'N': n, 'Nonfinite pairs': int((~finite).sum()),
                                  'Nonpositive pairs (finite)': int((finite & ~positive).sum()), 'Sample ID': sample})
        error = (pred - actual) * 100
        ae = np.abs(error)
        loss = qlike_losses(actual,pred)
        if not np.isfinite(loss).all():
            raise ValueError(f'QLIKE overflow in {stage}/{model}/{features}')
        quantiles = np.percentile(ae, LEVELS) if n else np.full(len(LEVELS), np.nan)
        q = dict(zip(LEVELS, quantiles))
        mean = lambda x: float(np.mean(x)) if len(x) else np.nan
        scale = mean(actual)*100
        mae, rmse = mean(ae), np.sqrt(mean(error**2))
        ident = {**key, 'N': n}
        rows[METRICS].append({**ident,'Mean actual RV (pp)':scale,'Mean predicted RV (pp)':mean(pred)*100,
            'MAE (pp)':mae,'NMAE (%)':100*mae/scale,'P90 AE (pp)':q[90],'P95 AE (pp)':q[95],
            'RMSE (pp)':rmse,'NRMSE (%)':100*rmse/scale,'Median AE (pp)':q[50],'Bias (pp)':mean(error),'QLIKE':mean(loss)})
        metrics = rows[METRICS][-1]
        residual = (valid_frame.target_rv - valid_frame.get('raw_prediction',valid_frame.prediction))*100
        metrics['Raw Mean Residual (pp)'] = residual.mean()
        metrics['Raw Median Residual (pp)'] = residual.median()
        if 'rv_floor' in valid_frame:
            metrics['Minimum floor (pp)'] = 100*valid_frame.rv_floor.min()
            metrics['Maximum floor (pp)'] = 100*valid_frame.rv_floor.max()
            for label,column in [('Raw','unbounded_prediction'),('Corrected','corrected_unbounded')]:
                clipped = valid_frame[column] < valid_frame.rv_floor
                metrics[label+' clipped N'] = int(clipped.sum())
                metrics[label+' clipped (%)'] = 100*mean(clipped)
        if 'train_rmse_pp' in frame:
            metrics['RMSE Train (pp)'] = np.sqrt((frame.train_rmse_pp**2).mean())
            metrics['MAE Train (pp)'] = frame.train_mae_pp.mean()
        for label, mask in [('Under', error < 0), ('Over', error > 0)]:
            subset = ae[mask]
            metrics = rows[METRICS][-1]
            metrics[label+' N'] = len(subset)
            metrics[label+' (%)'] = 100*mean(mask)
            metrics[label+' MAE (pp)'] = mean(subset)
            for level in (90, 95):
                metrics[f'{label} P{level} (pp)'] = np.percentile(subset, level) if len(subset) else np.nan
        rows[PERCENTILES].append({**ident, **{f'P{k} (pp)':v for k,v in q.items()}})
        rows[THRESHOLDS].append({**ident, **{f'AE ≤ {v} pp (%)':100*mean(ae <= np.nextafter(float(v), np.inf)) for v in LIMITS},
                                 'AE > 30 pp (%)':100*mean(ae > np.nextafter(30.,np.inf))})
    return {name:pd.DataFrame(records) for name,records in rows.items()}


def comparison(metrics, metric_names=COMPARE):
    rows = []
    cols = ['Estimator','Features','Metric','Validation','Test','Change (Test − Validation)','Change (%)',
            'Expected Test MAE (pp)','Actual − expected MAE (pp)']
    for key, group in metrics.groupby(KEY[:2]):
        stages = group.set_index('Stage')
        if not {'Test','Validation'}.issubset(stages.index):
            continue
        v,t = stages.loc['Validation'], stages.loc['Test']
        for metric in metric_names:
            a,b = v[metric],t[metric]
            diff = b-a
            # Avoid unstable percentages around a zero validation bias.
            floor = 0.0001 if metric=='Bias (pp)' else 0
            relative = 100*diff/abs(a) if abs(a)>floor else np.nan
            expected = np.nan
            if metric=='MAE (pp)' and v['Mean actual RV (pp)']>0:
                expected = a*t['Mean actual RV (pp)']/v['Mean actual RV (pp)']
            rows.append([*key,metric,a,b,diff,relative,expected,b-expected])
    return pd.DataFrame(rows,columns=cols)


def skill_scores(metrics, diagnostics):
    from config import SKILL_BASE_FEATURES
    merged = metrics.merge(diagnostics[KEY+['Sample ID']],on=KEY,validate='one_to_one')
    rows = []
    for (_,stage),group in merged.groupby(['Estimator','Stage']):
        har = group.loc[group.Features==SKILL_BASE_FEATURES]
        candidates = group if stage=='Test' else group.loc[group.Features!=SKILL_BASE_FEATURES]
        for _,r in candidates.iterrows():
            status = 'OK'
            if har.empty:
                status = f'No {SKILL_BASE_FEATURES} forecasts on {stage}'
            elif not r.N or r['Sample ID']!=har.iloc[0]['Sample ID']:
                status = 'Empty or unmatched observations'
            row = {k:r[k] for k in KEY}
            for col in LOSSES:
                value = np.nan
                if status in ('OK',f'Zero {SKILL_BASE_FEATURES} loss (blank scores)'):
                    base = har.iloc[0][col]
                    if base>0:
                        value = 100*(1-r[col]/base)
                    else:
                        status = f'Zero {SKILL_BASE_FEATURES} loss (blank scores)'
                row[col+' skill (%)'] = value
            rows.append({**row,'Baseline':SKILL_BASE_FEATURES,'Status':status})
    return pd.DataFrame(rows,columns=KEY+[c+' skill (%)' for c in LOSSES]+['Baseline','Status'])


def _project(frame, columns):
    return frame.reindex(columns=columns)


def _with_target(frame, target):
    return frame.assign(**{TARGET: target})


def _sheet_frame(writer, name):
    if name not in writer.sheets:
        return pd.DataFrame()
    headers, *records = writer.sheets[name].values
    return pd.DataFrame(records, columns=headers)


def _join_metrics(left, right, columns):
    available = [c for c in columns if c in right.columns]
    if right.empty or not available:
        return left
    return left.merge(right[KEY + available], on=KEY, how='left', validate='one_to_one')


def _calendar(day, month):
    frames = []
    for label, frame in [('Day', day), ('Month', month)]:
        if not frame.empty:
            frames.append(frame.rename(columns={label: 'Period'}).assign(Dimension=label))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _report_frames(tables, overview, target, correction_enabled):
    metrics = tables[METRICS]
    diag = _join_metrics(tables[DIAGNOSTICS], metrics, DIAGNOSTIC_COLUMNS)
    frames = {
        METRICS: _project(_with_target(overview, target), SUMMARY_COLUMNS),
        DISTRIBUTION: _project(_with_target(metrics, target), [*KEY, TARGET, 'N', *EXTRA_METRICS]),
        DIAGNOSTICS: _project(_with_target(diag, target), [*KEY, TARGET, 'Raw N', 'N',
            'Nonfinite pairs', 'Nonpositive pairs (finite)', 'Sample ID',
            *[c for c in DIAGNOSTIC_COLUMNS if correction_enabled or not c.startswith(('Corrected ', 'Raw Mean ', 'Raw Median '))]]),
        CALENDAR: _project(_with_target(_calendar(tables[DETAIL[0]], tables[DETAIL[1]]), target),
                           ['Dimension', 'Period', 'Start', 'End', *BREAKDOWN_COLUMNS]),
    }
    for name in REPORT_REGIMES:
        frames[name] = _project(_with_target(tables[name], target),
                                ['Dimension', 'Range', 'Share (%)', *BREAKDOWN_COLUMNS])
    if correction_enabled:
        frames[DETAIL[2]] = _project(_with_target(tables[DETAIL[2]], target),
            ['Estimator', 'Features', 'Stage', TARGET, 'Month', 'Regime', 'Range', 'N',
             'Raw Mean Residual (pp)', 'Raw Median Residual (pp)', 'Applied correction (pp)'])
        frames[DETAIL[3]] = _project(_with_target(tables[DETAIL[3]], target),
                                   ['Forecast', *BREAKDOWN_COLUMNS])
    return frames


def _legacy_frames(writer, correction_enabled):
    """Keep the other stage when upgrading a report; its target is unknown."""
    metrics = _sheet_frame(writer, METRICS)
    if metrics.empty or not set(KEY).issubset(metrics.columns):
        return {}
    tables = {name: _sheet_frame(writer, name) for name in (METRICS, PERCENTILES,
              THRESHOLDS, DIAGNOSTICS, *REGIMES, *DETAIL)}
    if any(not set(KEY).issubset(tables[n].columns) for n in (PERCENTILES, THRESHOLDS, DIAGNOSTICS)):
        return {}
    overview = []
    for stage in ('Validation', 'Test'):
        old = _sheet_frame(writer, stage).rename(columns={'estimator': 'Estimator', 'Model': 'Features'})
        if not old.empty and set(KEY[:2]).issubset(old.columns):
            overview.append(old.assign(Stage=stage))
    if overview:
        extra = pd.concat(overview, ignore_index=True)
        metrics = _join_metrics(metrics, extra, ['Months', 'Start', 'End', 'Hyperparameters'])
    return _report_frames(tables, metrics, 'unknown', correction_enabled)


def compare_baseline(summary, diagnostics, path):
    if path is None or not path.is_file():
        return pd.DataFrame()
    with pd.ExcelFile(path) as book:
        if METRICS not in book.sheet_names:
            return pd.DataFrame()
        reference = pd.read_excel(book, sheet_name=METRICS)
        reference_diagnostics = (pd.read_excel(book, sheet_name=DIAGNOSTICS)
                                 if DIAGNOSTICS in book.sheet_names else reference)
    match = [*KEY, 'Sample ID']
    if (not set(KEY + MAIN_METRICS).issubset(reference)
            or not set(match).issubset(reference_diagnostics)
            or not set(match).issubset(diagnostics)):
        return pd.DataFrame()
    reference = reference.drop(columns="Sample ID", errors="ignore").merge(reference_diagnostics[match], on=KEY, validate='one_to_one')
    if TARGET not in reference:
        reference[TARGET] = 'rv'  # The fixed control experiment predicts RV.
    current = summary.merge(diagnostics[match], on=KEY, validate='one_to_one')
    match += [TARGET]
    pairs = current.dropna(subset=['Sample ID']).merge(
        reference[match + MAIN_METRICS], on=match, suffixes=('', '_baseline'), validate='one_to_one')
    rows = []
    for metric in MAIN_METRICS:
        before, after = pairs[metric+'_baseline'], pairs[metric]
        delta = after.abs()-before.abs() if metric == 'Bias (pp)' else after-before
        rows.append(pairs[KEY + [TARGET, 'N']].assign(
            Metric=metric, Baseline=before, Current=after, **{
                'Change':delta, 'Change (%)':100*delta/before.abs().where(before.ne(0))}))
    return pd.concat(rows, ignore_index=True)


def write_quality(writer, tables, stage, *, overview, baseline_path=None, standalone=False):
    """Write compact views only; never change the full tables used by tuning."""
    import config
    target = getattr(config, 'TARGET_TRANSFORM', 'rv')
    correction_enabled = config.RV_CORRECTION['enabled']
    frames = _report_frames(tables, overview, target, correction_enabled)
    old_summary = _sheet_frame(writer, METRICS)
    modern = TARGET in old_summary.columns and (DISTRIBUTION in writer.sheets or "Sample ID" in old_summary)
    old_frames = {} if modern else _legacy_frames(writer, correction_enabled)
    for name, frame in frames.items():
        old = _sheet_frame(writer, name) if modern else old_frames.get(name, pd.DataFrame())
        if modern and name == DIAGNOSTICS and old.empty and 'Sample ID' in old_summary:
            old = old_summary
        if 'Stage' in old:
            # Keep other-stage data only for the same target, or legacy unknown target.
            mask = old.Stage.ne(stage) & old[TARGET].isin([target, 'unknown'])
            previous = old.loc[mask].reindex(columns=frame.columns)
            if not previous.empty:
                if frame.empty:
                    frame = previous.reset_index(drop=True)
                else:
                    # Avoid pandas dtype inference warnings for entirely blank optional columns.
                    columns = frame.columns
                    frame = pd.concat([previous.dropna(axis=1, how='all'),
                                       frame.dropna(axis=1, how='all')], ignore_index=True).reindex(columns=columns)
        frames[name] = frame
    summary = frames[METRICS]
    summary = pd.concat([summary.query("Stage == 'Validation'").sort_values('MAE (pp)'),
                         summary.query("Stage == 'Test'").sort_values('MAE (pp)')], ignore_index=True)
    frames[METRICS] = summary
    if stage == 'Validation' and not summary.Stage.eq('Test').any() and 'Predictions' in writer.sheets:
        del writer.book['Predictions']
    # Do not compare legacy (unknown) or incompatible target representations.
    comparable = summary.loc[summary[TARGET].eq(target)]
    frames[COMPARISON] = comparison(comparable, MAIN_METRICS)
    frames[BASELINE_COMPARISON] = compare_baseline(summary, frames[DIAGNOSTICS], baseline_path)
    metric_metadata = [TARGET, 'N', 'Mean actual RV (pp)', 'Sample ID']
    metric_columns = [*KEY, *MAIN_METRICS, *EXTRA_METRICS, 'Start', 'End', 'Hyperparameters']
    if not standalone:
        metric_columns += metric_metadata
    for name in REPORT_SHEETS:
        if name in frames and not frames[name].empty:
            frame = frames[name]
            hidden = []
            if name == METRICS:
                frame = frame.merge(frames[DIAGNOSTICS][KEY+['Sample ID']], on=KEY, validate='one_to_one')
                hidden = ['Stage', *metric_metadata] if not standalone else []
                frame = frame[metric_columns]
            elif name in (*REPORT_REGIMES, CALENDAR, BASELINE_COMPARISON):
                hidden = ['Stage', TARGET]
                if standalone:
                    frame = frame.drop(columns=hidden)
                    hidden = []
            frame.to_excel(writer, sheet_name=name, index=False)
            for cell in writer.sheets[name][1]:
                if cell.value in hidden and not (cell.value == 'Stage' and summary.Stage.nunique()>1):
                    writer.sheets[name].column_dimensions[cell.column_letter].hidden = True
        elif name in writer.sheets:
            del writer.book[name]
    for name in (*SHEETS, DISTRIBUTION, 'Validation', 'Test', 'Error coverage'):
        if name not in REPORT_SHEETS and name in writer.sheets:
            del writer.book[name]
    # Put report sheets in the same order even when updating an existing workbook.
    ordered = [writer.sheets[name] for name in REPORT_SHEETS if name in writer.sheets]
    writer.book._sheets[:] = ordered + [sheet for sheet in writer.book._sheets if sheet not in ordered]
    # Highlight comparable samples only and only genuine error losses.
    samples = summary[KEY].merge(frames[DIAGNOSTICS][KEY + ['Sample ID']],
                                 on=KEY, validate='one_to_one')
    for _, indices in samples.groupby(['Stage', 'Sample ID']).groups.items():
        if len(indices) < 2:
            continue
        for col in [*MAIN_METRICS, *EXTRA_METRICS[:3]]:
            values = summary.loc[indices, col]
            if col == 'Bias (pp)':
                values = values.abs()
            for i in values.index[values.eq(values.min())]:
                writer.sheets[METRICS].cell(int(i)+2, metric_columns.index(col)+1).fill = BEST_FILL
    return summary


def flat_metrics(tables):
    result = {}
    for name in (METRICS, PERCENTILES, THRESHOLDS):
        result.update(tables[name].iloc[0].to_dict())
    return result


def regime_tables(parts, stage, context):
    from config import (RV_BINS_PP, RV_RATIO_BINS, RV_CHANGE_HOURS, RV_CHANGE_BINS_PP,
                        RV_HIGH_PP, RV_DURATION_HOURS)
    def bins(series, edges):
        return pd.cut(series, [*edges, np.inf], right=False)

    regimes = {name: [] for name in REGIMES}
    if context is not None:
        ctx = context[['rv_1','rv_7','rv_30']].copy().sort_index()
        ctx.index = pd.to_datetime(ctx.index, utc=True)
        daily = ctx.rv_1
        change = 100*(daily - daily.shift(freq=pd.Timedelta(hours=RV_CHANGE_HOURS)).reindex(daily.index))
        high = daily*100 >= RV_HIGH_PP
        times = daily.index.to_series()
        starts = high.ne(high.shift()) | times.diff().gt(times.diff().median())
        duration = (times - times.groupby(starts.cumsum()).transform('first')).dt.total_seconds()/3600
        dynamics = pd.DataFrame({'Daily/weekly': bins(daily/ctx.rv_7, RV_RATIO_BINS),
            'Daily/monthly': bins(daily/ctx.rv_30, RV_RATIO_BINS),
            'Daily change (pp)': bins(change, [-np.inf,*RV_CHANGE_BINS_PP]),
            'High RV duration (h)': bins(duration.where(high,0), RV_DURATION_HOURS)})
    for key, blocks in parts.items():
        frame = pd.concat(blocks).set_index('forecast_time', drop=False)
        frame = frame.loc[np.isfinite(frame[['prediction','target_rv']]).all(axis=1)
                          & (frame[['prediction','target_rv']]>0).all(axis=1)]
        groups = [(REGIMES[0], 'Actual RV', bins(frame.target_rv*100,RV_BINS_PP))]
        if 'current_rv' in frame:
            current = bins(frame.current_rv*100,RV_BINS_PP)
            groups.append((REGIMES[1], 'Current RV', current))
            weekend = frame.target_time.dt.day_of_week >= 5
            for label, mask in [('Weekend',weekend), ('Weekday',~weekend)]:
                groups.append((REGIMES[3], label, current.where(mask)))
        if context is not None:
            groups.extend((REGIMES[2], col, dynamics[col].reindex(frame.index)) for col in dynamics)
        for sheet, dimension, categories in groups:
            for interval, block in frame.groupby(categories, observed=False):
                row = flat_metrics(pooled_tables({key:[block.reset_index(drop=True)]}, stage))
                regimes[sheet].append({'Dimension': dimension, 'Range': str(interval),
                                       'Share (%)': 100*len(block)/len(frame) if len(frame) else np.nan, **row})
    return {name: pd.DataFrame(rows) if rows else pd.DataFrame(columns=KEY) for name,rows in regimes.items()}
