import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.colors as mcolors
import matplotlib.dates as mdates
from matplotlib.lines import Line2D
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
import pandas as pd
from openpyxl import load_workbook
from config import ROOT, SYMBOLS
from utils import utils
from config import TEST_END


FIG = ROOT / 'reports' / 'figures'

OI = {"blue": "#0072B2", "orange": "#E69F00", "green": "#009E73", "verm": "#D55E00",
      "sky": "#56B4E9", "purple": "#CC79A7", "yellow": "#F0E442", "grey": "#7F7F7F", "black": "#000000"}
SCOL = {"BTC": OI["blue"], "ETH": OI["orange"]}
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 170,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "axes.prop_cycle": plt.cycler(color=list(OI.values())[:7]),
})

def make_all(_features):
    global features
    features = _features
    for f in [fig1_price_rv_dvol, fig2_rv_dvol_evolution, fig3_validation_vs_baseline, fig4_tuning_vs_baseline]:
        f()


def _save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def _research_data(sym):
    df = features[sym].sort_index()
    split = int(len(df) * 0.85)
    return df.iloc[:split - 24].copy()


def fig1_price_rv_dvol():
    fig, ax = plt.subplots(2, len(SYMBOLS), figsize=(11, 5.6), sharex='col', squeeze=False)

    for j, s in enumerate(SYMBOLS):
        price = utils.read_csv(ROOT / 'market_data' / s / f'{s}_60.csv.gz')
        price.index = pd.to_datetime(price.index) + pd.Timedelta(hours=1)

        rv = features[s]['rv_1']
        smooth = rv.rolling(24 * 30, min_periods=24 * 7).mean()

        # Price
        ax[0, j].plot(price.index, price['close'], color=SCOL[s], lw=1)
        # ax[0, j].set_yscale('log')
        ax[0, j].set_title(f'{s}/USDT Price')
        ax[0, j].set_ylabel('USDT')

        # DVOL — secondary Y-axis
        if 'dvol' in features[s].columns:
            ax_dvol = ax[0, j].twinx()
            ax_dvol.plot(features[s].index, features[s]['dvol'] * 100, color='#7B2CBF', lw=1, alpha=0.8)
            ax_dvol.set_ylabel('DVOL (%)', color='#7B2CBF')
            ax_dvol.tick_params(axis='y', labelcolor='#7B2CBF')

        # Realized volatility
        ax[1, j].plot(rv, color='0.75', lw=0.5)
        ax[1, j].plot(smooth, color=SCOL[s], lw=1.5, label='30-day rolling mean')
        ax[1, j].set_title('24-hour rolling RV')
        ax[1, j].set_ylabel('Annualized volatility')
        ax[1, j].yaxis.set_major_formatter(mtick.PercentFormatter(1))
        ax[1, j].legend(fontsize=7, loc='upper right')

        for a in ax[:, j]:
            a.grid(alpha=0.25)
            a.spines[['top', 'right']].set_visible(False)

    _save(fig, 'fig1_price_rv_dvol')


def fig2_rv_dvol_evolution():
    fig, ax = plt.subplots(2, 1, figsize=(11, 5.6), sharex='col')
    for j, s in enumerate(SYMBOLS):
        df = features[s].loc['2021-01-01':'2025-12-31']

        ax[j].plot(df.index, df['rv_30'], color=SCOL[s], lw=1, label='RV30')
        ax[j].plot(df.index, df['dvol'], color='#7B2CBF', lw=1, label='DVOL')

        ax[j].set_title(s)
        ax[j].legend()
        ax[j].grid(alpha=0.3)

    fig.tight_layout()
    _save(fig, 'fig2_rv_dvol_evolution')


# Fixed algorithm order and colors shared by Figures 3 and 4.
# The order follows algorithm sheets in the original Figure 3 reports.
ALGORITHM_ORDER = ['Linear', 'Huber', 'ElNet', 'LinearSVR', 'HistGB', 'Tree', 'Forest']
ALGORITHM_COLORS = {
    name: [OI['blue'], OI['orange'], OI['green'], OI['verm'],
           OI['purple'], OI['sky'], OI['yellow']][i]
    for i, name in enumerate(ALGORITHM_ORDER)
}

def _algorithm_color(algorithm):
    # Preserve Figure 3's palette; resolve additional algorithm names consistently.
    return ALGORITHM_COLORS.get(algorithm, OI['grey'])


def fig3_validation_vs_baseline():
    reports = {}
    algorithm_order = []

    for sym in SYMBOLS:
        path = ROOT / 'reports' / f'{sym}_results.xlsx'
        if not path.exists():
            print(f'  skipping {sym}: no report at {path}')
            continue

        best = _read_report_best_rows(path)
        reports[sym] = best

        for algorithm in best:
            if algorithm not in algorithm_order:
                algorithm_order.append(algorithm)

    if not reports:
        print('  no Excel validation reports found')
        return

    colors = {name: _algorithm_color(name) for name in algorithm_order}

    symbols = list(reports)
    fig, axes = plt.subplots(1, 2 * len(symbols), figsize=(5.2 * 2 * len(symbols), 5), squeeze=False)

    for j, sym in enumerate(symbols):
        for k, metric in enumerate(('RMSE', 'QLIKE')):
            ax = axes[0, 2 * j + k]
            items = []
            for alg in algorithm_order:
                if alg in reports[sym] and metric in reports[sym][alg]:
                    row = reports[sym][alg][metric]
                    items.append((alg, row['model'], row['ratio']))

            x = np.arange(len(items))
            values = [ratio for _, _, ratio in items]
            bars = ax.bar(x, values, color=[colors[alg] for alg, _, _ in items], width=0.72)
            ax.axhline(1, color='black', linestyle='--', linewidth=1)
            ax.set_xticks(x)
            ax.set_xticklabels([f'{alg}\n{model}' for alg, model, _ in items], rotation=40, ha='right', fontsize=7)
            ax.set_title(f'{sym}: {metric} / {metric}(HAR)')
            ax.set_ylim(0, max(1.2, max(values, default=1) * 1.17))
            ax.grid(axis='x', visible=False)
            ax.grid(axis='y', alpha=0.2)

            for bar, value in zip(bars, values):
                ax.text(bar.get_x() + bar.get_width() / 2, value + 0.018,
                        f'{value:.2f}', ha='center', va='bottom', fontsize=7)
    _save(fig, 'fig3_validation_vs_baseline')


def fig4_tuning_vs_baseline():
    """
    Figure 4:
    compare BEFORE tuning vs AFTER tuning,
    both relative to OLS Baseline from the report workbook.
    """
    report_best = {}
    tuning_best = {}
    algorithm_order = []

    for sym in SYMBOLS:
        report_path = ROOT / 'reports' / f'{sym}_results.xlsx'
        tuning_path = ROOT / 'reports' / 'tuning' / f'{sym}_tuning.xlsx'

        if not report_path.exists():
            print(f'  skipping {sym}: no report file {report_path}')
            continue

        report_best[sym] = _read_report_best_rows(report_path)
        tuning_best[sym] = _read_tuning_selected_rows(tuning_path)
        reference = _reference_baseline(report_path)

        # Use the same OLS Baseline benchmark as Figure 3.
        for alg, metrics in report_best[sym].items():
            for metric, row in metrics.items():
                row['ratio'] = row['value'] / reference[metric]

        for alg, row in tuning_best[sym].items():
            row['RMSE_ratio'] = row['RMSE'] / reference['RMSE']
            row['QLIKE_ratio'] = row['QLIKE'] / reference['QLIKE']

        algs = sorted(set(report_best[sym].keys()) & set(tuning_best[sym].keys()))
        for alg in algs:
            if alg not in algorithm_order:
                algorithm_order.append(alg)

    if not any(tuning_best.values()):
        print('  no usable tuning data for tuning figure')
        return

    colors = {name: _algorithm_color(name) for name in algorithm_order}

    available_symbols = [sym for sym in SYMBOLS if sym in report_best]
    fig, axes = plt.subplots(1, 2 * len(available_symbols), figsize=(5.4 * 2 * len(available_symbols), 5.6), squeeze=False)

    for j, sym in enumerate(available_symbols):
        for k, metric in enumerate(('RMSE', 'QLIKE')):
            ax = axes[0, 2 * j + k]

            items = []
            for alg in algorithm_order:
                if alg not in report_best.get(sym, {}):
                    continue
                if alg not in tuning_best.get(sym, {}):
                    continue
                if metric not in report_best[sym][alg]:
                    continue

                before_row = report_best[sym][alg][metric]
                after_row = tuning_best[sym][alg]

                before_ratio = before_row['ratio']
                after_ratio = after_row[f'{metric}_ratio']

                before_label = before_row['features']
                after_label = after_row['features']

                items.append({
                    'algorithm': alg,
                    'before_ratio': before_ratio,
                    'after_ratio': after_ratio,
                    'before_label': before_label,
                    'after_label': after_label,
                })

            x = np.arange(len(items))
            width = 0.36

            before_vals = [it['before_ratio'] for it in items]
            after_vals = [it['after_ratio'] for it in items]

            before_bars = ax.bar(
                x - width / 2,
                before_vals,
                width=width,
                color=[_faded(colors[it['algorithm']], 0.35) for it in items],
                label='Before tuning'
            )
            after_bars = ax.bar(
                x + width / 2,
                after_vals,
                width=width,
                color=[colors[it['algorithm']] for it in items],
                label='After tuning'
            )

            ax.axhline(1, color='black', linestyle='--', linewidth=1)

            xticklabels = []
            for it in items:
                xticklabels.append(
                    f"{it['algorithm']}\n"
                    f"B: {it['before_label']}\n"
                    f"A: {it['after_label']}"
                )

            ax.set_xticks(x)
            ax.set_xticklabels(xticklabels, rotation=35, ha='right', fontsize=7)
            ax.set_title(f'{sym}: {metric} / {metric}(Baseline)')
            ymax = max(before_vals + after_vals + [1.0])
            ax.set_ylim(0, max(1.25, ymax * 1.18))
            ax.grid(axis='x', visible=False)
            ax.grid(axis='y', alpha=0.2)

            for bars in (before_bars, after_bars):
                for bar in bars:
                    value = bar.get_height()
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        value + 0.015,
                        f'{value:.2f}',
                        ha='center',
                        va='bottom',
                        fontsize=7
                    )

            if j == 0 and k == 0:
                ax.legend(fontsize=8, loc='upper left')

    fig.suptitle('Hyperparameter tuning relative to Linear Baseline (dashed = 1; lower is better)', fontsize=11)
    _save(fig, 'fig4_tuning_vs_baseline')


def _faded(color, alpha=0.35):
    return mcolors.to_rgba(color, alpha=alpha)


def _clean_columns(df):
    df = df.copy()
    df.columns = df.columns.astype(str).str.strip()
    return df


def _find_col(df, candidates):
    lower = {str(c).strip().casefold(): c for c in df.columns}
    for name in candidates:
        key = name.strip().casefold()
        if key in lower:
            return lower[key]
    return None


def _reference_baseline(path):
    with pd.ExcelFile(path) as book:
        linear = pd.read_excel(book, sheet_name='OLS')

    linear = _clean_columns(linear)

    rmse_col = _find_col(linear, ['RMSE'])
    qlike_col = _find_col(linear, ['QLIKE'])
    model_col = _find_col(linear, ['Model'])

    if rmse_col is None or qlike_col is None:
        raise ValueError(f'{path}: missing RMSE or QLIKE in Linear sheet')

    # Exclude Naive, which is not an OLS regression.
    if model_col is not None:
        linear = linear.loc[
            linear[model_col].astype(str).str.strip().str.casefold() != 'naive'
        ]

    return {
        'RMSE': pd.to_numeric(linear[rmse_col], errors='coerce').min(),
        'QLIKE': pd.to_numeric(linear[qlike_col], errors='coerce').min(),
    }


def _read_report_best_rows(path):
    """
    Возвращает:
    {
        algorithm: {
            'RMSE': {'model': ..., 'features': ..., 'value': ..., 'ratio': ...},
            'QLIKE': {'model': ..., 'features': ..., 'value': ..., 'ratio': ...},
        }
    }
    """
    reference = _reference_baseline(path)
    book = pd.ExcelFile(path)
    out = {}

    for sheet in book.sheet_names:
        if sheet in ('Validation', 'Test', 'Predictions'):
            continue

        df = pd.read_excel(book, sheet_name=sheet)
        df = _clean_columns(df)

        model_col = _find_col(df, ['Model'])
        rmse_col = _find_col(df, ['RMSE'])
        qlike_col = _find_col(df, ['QLIKE', 'Q-LIKE'])
        if model_col is None or rmse_col is None or qlike_col is None:
            continue

        algo_data = {}

        for metric, ref_key in [('RMSE', 'RMSE'), ('QLIKE', 'QLIKE')]:
            metric_col = rmse_col if metric == 'RMSE' else qlike_col
            tmp = df.copy()
            tmp[metric_col] = pd.to_numeric(tmp[metric_col], errors='coerce')
            tmp = tmp.loc[np.isfinite(tmp[metric_col])]
            if tmp.empty:
                continue

            row = tmp.loc[tmp[metric_col].idxmin()]
            algo_data[metric] = {
                'model': str(row[model_col]),
                'features': str(row[model_col]),
                'value': float(row[metric_col]),
                'ratio': float(row[metric_col]) / reference[ref_key],
            }

        if algo_data:
            out[sheet] = algo_data

    return out


def _bold_rows_from_sheet(xlsx_path, sheet_name):
    """
    Читает лист через openpyxl и возвращает индексы pandas-строк,
    которые выделены жирным хотя бы в одной ячейке строки.
    """
    wb = load_workbook(xlsx_path, data_only=True)
    if sheet_name not in wb.sheetnames:
        return []

    ws = wb[sheet_name]
    bold_rows = []

    # первая строка считаем заголовком, pandas-индекс = excel_row - 2
    for excel_row in range(2, ws.max_row + 1):
        row_is_bold = False
        for cell in ws[excel_row]:
            if cell.font is not None and cell.font.bold:
                row_is_bold = True
                break
        if row_is_bold:
            bold_rows.append(excel_row - 2)

    return bold_rows


def _read_tuning_selected_rows(path):
    """
    Возвращает:
    {
        algorithm: {
            'model': ...,
            'features': ...,
            'RMSE': ...,
            'QLIKE': ...,
        }
    }

    Логика выбора строки:
    1) если есть жирная строка -> берём первую жирную
    2) иначе -> строка с минимальным QLIKE
    """
    if not path.exists():
        return {}

    book = pd.ExcelFile(path)
    out = {}

    for sheet in book.sheet_names:
        df = pd.read_excel(book, sheet_name=sheet)
        df = _clean_columns(df)

        features_col = _find_col(df, ['Features', 'Model'])
        rmse_col = _find_col(df, ['RMSE'])
        qlike_col = _find_col(df, ['QLIKE', 'Q-LIKE'])

        if features_col is None or rmse_col is None or qlike_col is None:
            continue

        df[rmse_col] = pd.to_numeric(df[rmse_col], errors='coerce')
        df[qlike_col] = pd.to_numeric(df[qlike_col], errors='coerce')
        df = df.loc[np.isfinite(df[rmse_col]) & np.isfinite(df[qlike_col])]
        if df.empty:
            continue

        bold_rows = [idx for idx in _bold_rows_from_sheet(path, sheet) if idx in df.index]
        if len(bold_rows) > 1:
            raise ValueError(f'{path} [{sheet}]: multiple bold data rows; select exactly one')

        selected = None
        for idx in bold_rows:
            if idx in df.index:
                selected = df.loc[idx]
                break

        if selected is None:
            selected = df.loc[df[qlike_col].idxmin()]

        out[sheet] = {
            'model': str(selected[features_col]),
            'features': str(selected[features_col]),
            'RMSE': float(selected[rmse_col]),
            'QLIKE': float(selected[qlike_col]),
        }

    return out



def show_predictions(candles, sym: str, measured: pd.DataFrame, model_name: str, tf_chart: str = '60'):
    price_df = candles.get_df(sym, tf_chart)
    price_df = price_df.loc[measured.index.min():measured.index.max()]

    fig = make_subplots(rows=1, cols=1, specs=[[{'secondary_y': True}]])

    fig.add_trace(go.Candlestick(
        x=price_df.index,
        open=price_df['open'],
        high=price_df['high'],
        low=price_df['low'],
        close=price_df['close'],
        name='BTC Price'
    ), secondary_y=False)

    colors = {
        'actual': '#222222',
        'har': '#1f77b4',
        'naive': '#2ca02c',
        'predicted': '#ff7f0e'
    }

    labels = {
        'actual': 'Actual RV',
        'har': 'HAR',
        'naive': 'Naive',
        'predicted': model_name
    }

    for column in ['actual', 'har', 'naive', 'predicted']:
        fig.add_trace(go.Scatter(
            x=measured.index,
            y=measured[column] * 100,
            name=labels[column],
            mode='lines',
            line=dict(
                color=colors[column],
                width=2 if column in ('actual', 'predicted') else 1.3,
                dash='solid' if column in ('actual', 'predicted') else 'dash'
            )
        ), secondary_y=True)

    fig.update_layout(
        title=f'{sym} — {model_name}',
        height=850,
        template='plotly_white',
        hovermode='x unified',
        xaxis_rangeslider_visible=False,
        legend=dict(orientation='v', y=1, x=1.02, xanchor='left', yanchor='top'),
        margin=dict(l=70, r=160, t=100, b=50)
    )

    fig.update_yaxes(title_text='Price (USD)', secondary_y=False)
    fig.update_yaxes(title_text='Annualized Volatility (%)', secondary_y=True)

    output_dir = ROOT / 'reports'

    filename = output_dir / f'{sym}_{model_name}'
    fig.write_html(f'{filename}.html', include_plotlyjs=True)
    fig.write_image(f'{filename}.png', width=3840, height=2160, scale=1)

    return fig

def _time_axis_autoscale_script():
    """JS injected after Plotly renders Figure 5 (BTC/ETH).

    Mouse wheel zooms the time axis; dragging pans horizontally. Whenever the
    visible time window changes, both Y axes adapt to *visible* candle wicks
    and RV traces. No external JS dependency is needed.
    """
    return r"""
(function () {
    const plot = document.getElementById('{plot_id}');
    if (!plot || typeof Plotly === 'undefined') return;

    // Cache timestamps once. This avoids reparsing tens of thousands of dates
    // on every mouse-wheel tick or pan event.
    const series = (plot._fullData || plot.data || []).map(function (trace) {
        const xs = trace.x || [];
        const isCandle = trace.type === 'candlestick';
        const lower = isCandle ? trace.low : trace.y;
        const upper = isCandle ? trace.high : trace.y;
        const points = [];
        if (lower && upper) {
            for (let i = 0; i < xs.length; i++) {
                const t = new Date(xs[i]).getTime();
                const lo = Number(lower[i]);
                const hi = Number(upper[i]);
                if (Number.isFinite(t) && Number.isFinite(lo) && Number.isFinite(hi)) {
                    points.push([t, Math.min(lo, hi), Math.max(lo, hi)]);
                }
            }
        }
        return {axis: trace.yaxis || 'y', points: points, trace: trace};
    });

    let adjusting = false;
    function scaleVisibleY() {
        if (adjusting) return;
        const axis = plot._fullLayout && plot._fullLayout.xaxis;
        const range = axis && axis.range;
        if (!range || range.length !== 2) return;
        const left = new Date(range[0]).getTime();
        const right = new Date(range[1]).getTime();
        if (!Number.isFinite(left) || !Number.isFinite(right)) return;
        const start = Math.min(left, right);
        const end = Math.max(left, right);
        const limits = {y: [Infinity, -Infinity], y2: [Infinity, -Infinity]};

        for (const group of series) {
            if (group.trace.visible === false || group.trace.visible === 'legendonly') continue;
            const bound = limits[group.axis];
            if (!bound) continue;
            for (const point of group.points) {
                if (point[0] < start || point[0] > end) continue;
                if (point[1] < bound[0]) bound[0] = point[1];
                if (point[2] > bound[1]) bound[1] = point[2];
            }
        }

        const updates = {};
        for (const key of ['y', 'y2']) {
            const [low, high] = limits[key];
            if (!Number.isFinite(low) || !Number.isFinite(high)) continue;
            const padding = Math.max((high - low) * 0.08, Math.abs(high) * 0.005, 1e-7);
            const axisName = key === 'y' ? 'yaxis' : 'yaxis2';
            updates[axisName + '.range'] = [Math.max(0, low - padding), high + padding];
        }
        if (!Object.keys(updates).length) return;
        adjusting = true;
        Promise.resolve(Plotly.relayout(plot, updates)).finally(function () {
            adjusting = false;
        });
    }

    plot.on('plotly_relayout', function (changes) {
        if (adjusting || !changes) return;
        const keys = Object.keys(changes);
        if (keys.some(function (key) { return key.indexOf('xaxis.range') === 0 || key === 'xaxis.autorange'; })) {
            scaleVisibleY();
        }
    });
    plot.on('plotly_restyle', scaleVisibleY);
})();
"""


def fig5(test_results):
    colors = {
        'actual': '#000000',
        'svr': '#E69F00',
        'har': '#9A9A9A',
        'bull': '#16A34A',
        'bear': '#DC2626',
    }

    FIG.mkdir(parents=True, exist_ok=True)
    symbols = [sym for sym in ('BTC', 'ETH') if sym in test_results]
    if not symbols:
        raise ValueError('No BTC/ETH results found')

    prepared = {}

    for sym in symbols:
        results = test_results[sym]

        if 'OLS' not in results or 'LinearSVR' not in results:
            raise ValueError(f'{sym}: Linear and LinearSVR are required')

        # Actual and LinearSVR forecasts
        svr = results['LinearSVR'][1].copy().sort_index()

        # OLS HAR forecasts from the Linear model
        linear = results['OLS'][1].copy().sort_index()

        df = pd.DataFrame(index=svr.index)
        df['actual'] = svr['actual']
        df['LinearSVR'] = svr['predicted']
        df['OLS HAR'] = linear['predicted'].reindex(svr.index)

        # Forecasts refer to the realized volatility 24 hours ahead
        df.index = pd.to_datetime(df.index) + pd.Timedelta(hours=24)
        df = df.loc[df.index < TEST_END]
        df = df.dropna().sort_index()

        if df.empty:
            raise ValueError(f'{sym}: no aligned predictions')

        # Hourly OHLC, same source and timestamp convention as Figure 1
        price = utils.read_csv(
            ROOT / 'market_data' / sym / f'{sym}_60.csv.gz'
        ).copy()

        price.index = pd.to_datetime(price.index) + pd.Timedelta(hours=1)
        price = price.sort_index()

        price = price[['open', 'high', 'low', 'close']].apply(
            pd.to_numeric, errors='coerce'
        ).dropna()

        price = price.loc[df.index.min():df.index.max()]

        prepared[sym] = (df, price)

    # =========================================================
    # PNG — last 30 days, RV forecasts only
    # =========================================================
    fig, axes = plt.subplots(
        len(symbols), 1,
        figsize=(14, 7 if len(symbols) == 2 else 4),
        sharex=True,
        squeeze=False
    )
    axes = axes[:, 0]

    for i, sym in enumerate(symbols):
        df, _ = prepared[sym]

        start = df.index.max() - pd.Timedelta(days=30)
        rv = df.loc[df.index >= start]

        ax = axes[i]

        ax.plot(
            rv.index, rv['actual'],
            color=colors['actual'],
            lw=1.6,
            label='Actual RV'
        )
        ax.plot(
            rv.index, rv['LinearSVR'],
            color=colors['svr'],
            lw=1.5,
            label='LinearSVR'
        )
        ax.plot(
            rv.index, rv['OLS HAR'],
            color=colors['har'],
            lw=1.2,
            ls='--',
            alpha=0.75,
            label='OLS HAR'
        )

        ax.set_title(sym, loc='left')
        ax.set_ylabel('Annualized RV')
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(1))
        ax.grid(alpha=0.2)

    legend = [
        Line2D([0], [0], color=colors['actual'], lw=1.6, label='Actual RV'),
        Line2D([0], [0], color=colors['svr'], lw=1.5, label='LinearSVR'),
        Line2D([0], [0], color=colors['har'], lw=1.2,
               ls='--', alpha=0.75, label='OLS HAR'),
    ]

    fig.legend(
        handles=legend,
        loc='upper right',
        bbox_to_anchor=(0.98, 0.995),
        ncol=3,
        frameon=False,
        fontsize=9
    )

    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b'))
    fig.autofmt_xdate()
    fig.tight_layout(rect=(0, 0, 1, 0.95))

    fig.savefig(
        FIG / 'fig5_test_forecasts.png',
        dpi=200,
        bbox_inches='tight'
    )
    plt.close(fig)

    # =========================================================
    # HTML — separate interactive chart for each symbol
    # =========================================================
    for sym in symbols:
        df, price = prepared[sym]

        html = make_subplots(
            rows=1,
            cols=1,
            specs=[[{'secondary_y': True}]]
        )

        # Price candlesticks
        html.add_trace(
            go.Candlestick(
                x=price.index,
                open=price['open'],
                high=price['high'],
                low=price['low'],
                close=price['close'],
                increasing_line_color=colors['bull'],
                decreasing_line_color=colors['bear'],
                increasing_fillcolor=colors['bull'],
                decreasing_fillcolor=colors['bear'],
                name=f'{sym} Price'
            ),
            secondary_y=False
        )

        # RV forecasts
        for name, column, color, dash, width in [
            ('Actual RV', 'actual', colors['actual'], 'solid', 2),
            ('LinearSVR', 'LinearSVR', colors['svr'], 'solid', 2),
            ('OLS HAR', 'OLS HAR', colors['har'], 'dash', 1.4),
        ]:
            html.add_trace(
                go.Scatter(
                    x=df.index,
                    y=df[column] * 100,
                    mode='lines',
                    name=name,
                    line=dict(
                        color=color,
                        width=width,
                        dash=dash
                    ),
                    opacity=0.75 if name == 'OLS HAR' else 1
                ),
                secondary_y=True
            )

        html.update_layout(
            title=f'{sym}: Price and 24h-ahead RV forecasts',
            template='plotly_white',
            height=850,
            hovermode='x unified',
            dragmode='pan',  # drag to move along the time axis
            xaxis_rangeslider_visible=False,
            legend=dict(
                orientation='h',
                x=1,
                y=1.08,
                xanchor='right',
                yanchor='bottom'
            ),
            margin=dict(l=75, r=90, t=110, b=50)
        )

        # Keep wheel/pan focused on time. The two Y axes are scaled automatically
        # to the candles and RV predictions visible in the selected time window.
        html.update_yaxes(
            title_text='Price (USDT)',
            fixedrange=True,
            secondary_y=False
        )
        html.update_yaxes(
            title_text='Annualized RV (%)',
            fixedrange=True,
            secondary_y=True
        )

        html.write_html(
            FIG / f'fig5_{sym}_test.html',
            include_plotlyjs=True,
            config={
                'scrollZoom': True,
                'doubleClick': 'reset',
                'displaylogo': False,
                'responsive': True,
            },
            post_script=_time_axis_autoscale_script()
        )

        print(f'  wrote fig5_{sym}_test.html')
