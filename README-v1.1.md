# Volatility Forecasting v1.1

An independent ML study forecasting **BTC and ETH annualized realized volatility over the next 24 hours**. Research Note 1.1 reports hourly forecasts and examines how calendar features affect forecast error. The code also supports a separate experiment with forecasts every five minutes.

## Two ways to explore the project

### Option A — Explore the results without installing anything

[Research Note 1.1](https://volforecast.com/experiments/03-volatility-forecasting-v1.1/) presents the methodology, comparison tables and charts.

The comparison with [v1.0](https://volforecast.com/experiments/01-volatility-forecasting/) includes a held-out test on **7,272 common hourly forecast origins**. To verify the exact figures, compare the archived predictions for both runs on the same UTC forecast timestamps. A fresh run evaluates the full configured test period.

### Option B — Reproduce the workflow locally

The workflow was developed with Python 3.14 and GNU Make.

```bash
git clone --branch v1.1 https://github.com/olegkozik/volatility_forecasting.git volatility_forecasting_v1.1
cd volatility_forecasting_v1.1
```

In [config.py](config.py), set `ROOT` to a writable directory. For example, use `ROOT = Path.home() / 'volatility-results'`. The supplied settings use hourly forecasts (`RESOLUTION_INTERVALS = ['60']`) and read historical inputs from `data/market_data/` (`UPDATE_DATA = 0`).

```bash
make all
```

`make all` creates `.venv`, installs the pinned dependencies and runs **baseline validation → hyperparameter tuning and model selection → validation with the selected settings → held-out test**. For the separate five-minute experiment, use `RESOLUTION_INTERVALS = ['5']`. To run both, use `['60', '5']`.

## Run individual stages

| Command | What it runs |
| --- | --- |
| `make validate` | Monthly walk-forward validation with the starting model settings. |
| `make tune` | Searches the hyperparameter grids, saves the selected settings and validates them. Run `make validate` first to supply results for OLS, which has no tuning grid. |
| `make test` | Runs the held-out evaluation for the models listed in `ALGORITHMS_TEST`, using the selections saved by `make tune` and any explicit OLS feature sets. |
| `make run` | Runs the stages enabled by `VALIDATION`, `TUNING` and `TEST` in `config.py`. |
| `make help` | Lists the available commands. |

`OLS_TEST_EXPERIMENTS` lets you test specific OLS feature sets. The supplied list tests `HAR`, `HAR-Calendar` and `HAD-Calendar`. Set it to `[]` to use the OLS feature set selected during validation.

## Study design

- **Data.** BTC and ETH OHLCV candles from Bybit and the DVOL index from Deribit. Both forecast frequencies use five-minute candles to construct realized volatility with the five configured estimators.
- **Features.** The study compares HAR volatility lags, DVOL and calendar features. `DOW` encodes the weekday at forecast time. `HOUR` encodes the share of the next 24 hours spent in each UTC weekday, with Monday implicit. A forecast issued at 18:00 Friday spans 25% Friday and 75% Saturday. The `Calendar` variants combine both encodings. See the [feature sets](volatility/features.py).
- **Models.** Validation compares OLS, LinearSVR, histogram gradient boosting, Huber and ElasticNet. The configured held-out test evaluates LinearSVR, OLS and Huber for both assets.
- **Validation and test.** Monthly walk-forward validation uses an expanding training window. The configured test period runs from January 1 through October 31, 2026 UTC.
- **Metrics and selection.** Reports include MAE, RMSE, QLIKE and bias. The default rule minimizes QLIKE among candidates within 2.5% of the lowest MAE, 1% of the lowest RMSE and 0.5 percentage points of the lowest absolute bias. If no candidate meets all three limits, it minimizes the sum of normalized excesses and uses QLIKE to break ties.

## Find the generated results

With `EXPERIMENT_ID = '1.1'`, outputs go to `ROOT/experiments/1.1/`. For BTC with hourly forecast updates, look for these files.

| File | Contents |
| --- | --- |
| `reports/BTC_60_validation_1.1.xlsx` | Baseline validation results. |
| `reports/tuning/BTC_60_tuning.xlsx` | Hyperparameter search results. |
| `reports/tuning/BTC_60_best.json` | Saved model and feature selections. |
| `reports/BTC_60_results_1.1.xlsx` | Validation with selected settings and held-out results after testing. |
| `data/predictions/BTC_60_test_1.1.csv` | Individual held-out forecasts. Baseline validation forecasts are in `data/predictions/baseline/`. |
