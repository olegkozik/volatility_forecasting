# Volatility Forecasting

An independent machine learning research project forecasting **BTC and ETH realized volatility over the next 24 hours**, with hourly forecast updates.

Research website: **[Volatility Lab](https://volforecast.com/)**

## Research versions

| Version | Research | Source code | Documentation |
| --- | --- | --- | --- |
| v1.0 | Feature evaluation and regression model comparison | [Release v1.0](https://github.com/olegkozik/volatility_forecasting/releases/tag/v1.0) | [Read the study](https://volforecast.com/experiments/01-volatility-forecasting/) · [Reproduction guide](README-v1.0.md) |
| v1.1 | Calendar features, multi-criteria model selection and walk-forward testing | [Release v1.1](https://github.com/olegkozik/volatility_forecasting/releases/tag/v1.1) | [Read the study](https://volforecast.com/experiments/03-volatility-forecasting-v1.1/) · [Reproduction guide](README-v1.1.md) |

## Two ways to explore the project

### Option A — Explore the results without installing anything

Visit [Volatility Lab](https://volforecast.com/) or [read Research Note v1.0](https://volforecast.com/experiments/01-volatility-forecasting/) for the methodology, results and charts.

### Option B — Reproduce a published version locally

Use the corresponding release and its reproduction guide to reproduce a published study. For v1.1, clone the release tag and follow its [reproduction guide](README-v1.1.md):

```bash
git clone --branch v1.1 https://github.com/olegkozik/volatility_forecasting.git volatility_forecasting_v1.1
cd volatility_forecasting_v1.1
```

The `main` branch contains the current code. Published research versions are preserved as [GitHub releases](https://github.com/olegkozik/volatility_forecasting/releases).

Technical feedback and methodological critiques are welcome.
