# Volatility Forecasting v1.0

An independent ML learning project forecasting **BTC and ETH realized volatility 24 hours ahead**, with hourly forecast updates.

## Two ways to explore the project

### Option A — Explore the results without installing anything

- **[Read Version 1.0]([https://olegkozik.github.io/volatility_lab/articles/experiment-01.html](https://volforecast.com/experiments/01-volatility-forecasting/))** — methodology, comparison table, charts. You can also download pdf and excel reports.

### Option B — Reproduce the experiments locally

```bash
git clone --branch v1.0 https://github.com/olegkozik/volatility_forecasting.git volatility_forecasting_v1.0
cd volatility_forecasting_v1.0
make all
```
`make all` creates `.venv`, installs dependencies from `requirements.txt`, and runs the stages in this order:

**Validation → hyperparameter tuning → ensembles → held-out test**.

Reports are generated **from scratch locally** in `reports/`.

## Run individual stages

```bash
make validate     # Walk-forward validation, writes reports/{symbol}_results.xlsx
make tune         # Hyperparameter search, writes reports/tuning/{symbol}_tuning.xlsx
make ensembles    # Evaluate ensembles, writes reports/ensembles/{symbol}_ensembles.xlsx
make test         # Held-out test; appends Test and Predictions to validation report
make live         # Hourly live forecast
make run          # Use the run flags set in config.py
make help         # Print command overview
```

**Important:** tuning results are not automatically transferred into `ALGORITHMS_TEST` in `config.py`. The test evaluates the explicitly fixed test configurations, not whichever parameters happened to minimize a validation score in the immediately preceding run.

## Study design

- **Data:** Bybit OHLCV candles and Deribit DVOL for BTC/ETH;
- **Target:** next 24-hour annualized realized volatility, predicted every hour;
- **Features:** RV over 1/7/30 days, DVOL, trading volume, returns, RV percentile ranks, and day-of-week effects;
- **Models:** naive persistence, OLS HAR, Huber, ElasticNet, LinearSVR, HistGB, decision tree, and random forest;
- **Validation:** expanding-window monthly walk-forward; final held-out test from January 1 through October 31, 2026
- **Metrics:** RMSE and QLIKE.

A notable observation is that adding DVOL and weekday features improved validation RMSE while sometimes worsening QLIKE. Model and feature interactions matter; see the [experiment page](https://olegkozik.github.io/volatility_lab/articles/experiment-01.html) for the draft comparison table.

`make live` additionally requires the appropriate trained model files in `models/`.

Technical feedback, corrections and methodological critiques are welcome.
