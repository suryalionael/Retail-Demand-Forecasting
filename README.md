# Retail Demand Forecasting

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue?logo=python)](https://python.org)
[![Tests](https://github.com/suryalionael/Retail-Demand-Forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/suryalionael/Retail-Demand-Forecasting/actions)
[![Ruff](https://img.shields.io/badge/code%20style-ruff-000000)](https://github.com/astral-sh/ruff)
[![Black](https://img.shields.io/badge/code%20style-black-000000)](https://github.com/psf/black)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![Docker](https://img.shields.io/badge/docker-ready-2496ED?logo=docker)](Dockerfile)

SKU-level demand forecasting on the UCI Online Retail II dataset, with walk-forward validation across a seasonal naive baseline, a moving average, Prophet and XGBoost.

**[Live dashboard →](https://retail-forecasting-lionael.vercel.app)**

---

## Results (top 20 SKUs, like-for-like walk-forward test)

Every model forecasts the same 20 top-selling SKUs, from the same 12 forecast dates (every 14 trading days, 2011-05-25 to 2011-11-23), for the same 14 trading days ahead, using only data known on each date. 3,360 SKU-days are scored.

| Model | WAPE | Units off per day (MAE) | Total forecast vs. actual |
|-------|------|------|------|
| Seasonal naive (same weekday last week) | 1.14 | 102.7 | 96% |
| 28-day moving average | 0.98 | 87.7 | 101% |
| Prophet (repo config) | 1.05 | 94.5 | 112% |
| **XGBoost** (global, direct multi-horizon) | **0.80** | **71.9** | **61%** |

- **XGBoost cuts error by 30% against the seasonal naive baseline** (WAPE 1.14 → 0.80) and by 18% against the stronger 28-day average. It is the best model on 18 of the 20 SKUs.
- **That accuracy is bought with under-forecasting.** XGBoost is trained to minimise absolute error, so it predicts a typical day and skips the wholesale spikes that make up much of the volume: its forecasts total 61% of what customers actually ordered. A planner using it as-is would run short. The baselines land within 4% of the right total.
- **Prophet with the repo's settings loses to a plain 28-day average.**

> **Correction:** an earlier version of this README reported an 87% error reduction. That figure compared the naive baseline on the top-10 SKUs combined against XGBoost on a single SKU, one step ahead. Measured on the same SKUs, dates and horizon, the reduction is 30%. The full method and per-SKU scores are on the dashboard's Methods tab, and `web/build_data.py` reproduces them.

---

## Business Problem

Retail inventory planners currently estimate demand using:
- Manual adjustments
- Historical averages
- Human intuition

This causes overstocking, understocking, lost sales, and high markdown costs.

This project tests whether ML forecasting beats the simple rules planners already use, under rigorous walk-forward validation, and what it costs in bias when it does.

---

## Dataset

### UCI Online Retail II

Transaction-level retail data from a UK-based online retailer (2009–2011):
- **~1M transactions** across two sheets
- **4,000–5,000 unique SKUs**
- **4,300+ unique customers** across 38–40 countries
- Columns: Invoice, StockCode, Description, Quantity, InvoiceDate, Price, CustomerID, Country

> Download from [UCI ML Repository](https://archive.ics.uci.edu/dataset/502/online+retail+ii) and place `online_retail_II.xlsx` in `data/raw/`.

### Cleaning

1. Remove cancelled invoices (prefix "C")
2. Remove returns (negative quantities)
3. Remove invalid prices (≤ 0) and quantities (≤ 0)
4. Drop exact duplicate rows
5. Fill missing descriptions and customer IDs as "unknown"

### Aggregation

Transactions → daily SKU-level demand:

| Column | Description |
|--------|-------------|
| `date` | Calendar date |
| `stockcode` | SKU identifier |
| `daily_demand` | Sum of quantity sold |
| `revenue` | Sum of quantity × price |
| `num_transactions` | Unique invoices per day |
| `avg_price` | Mean unit price |

---

## Architecture

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐
│  Data       │────▶│  Feature     │────▶│  Forecasting│
│  Ingestion  │     │  Engineering │     │  Models     │
└─────────────┘     └──────────────┘     └──────┬──────┘
                                                 │
┌─────────────┐     ┌──────────────┐     ┌──────▼──────┐
│  Reporting   │◀────│  Evaluation  │◀────│  Walk-Forward│
│  & Viz      │     │  & Metrics   │     │  Validation  │
└─────────────┘     └──────────────┘     └─────────────┘
```

### Pipeline

```
online_retail_II.xlsx
  │
  ▼
Data Ingestion ──► Data Cleaning ──► Daily Aggregation
                                          │
                                          ▼
                              Feature Engineering
                              (lags, rolling stats,
                               calendar, EMA)
                                          │
                    ┌─────────────────────┼─────────────────────┐
                    ▼                     ▼                     ▼
           Naive Seasonal           Prophet              XGBoost
                    │                     │                     │
                    └─────────────────────┼─────────────────────┘
                                          ▼
                              Walk-Forward Validation
                                          │
                                          ▼
                              Metrics & Model Comparison
                                          │
                                          ▼
                              Reports & Visualizations
```

---

## Project Structure

```
retail-demand-forecasting/
├── README.md
├── LICENSE
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── requirements.txt
├── configs/
│   └── default.yaml              # YAML configuration
├── data/
│   ├── raw/                      # online_retail_II.xlsx
│   ├── interim/
│   └── processed/
├── models/                       # Saved model artifacts
├── notebooks/
│   └── eda.ipynb                 # Exploratory data analysis
├── reports/
│   ├── figures/                  # Generated visualizations
│   └── business_report.md        # Business insights report
├── src/
│   ├── data/                     # Ingestion, cleaning, validation, aggregation
│   │   ├── ingestion.py
│   │   ├── cleaning.py
│   │   ├── validation.py
│   │   └── aggregation.py
│   ├── features/
│   │   └── engineering.py        # Lag, rolling, calendar, EMA features
│   ├── forecasting/
│   │   ├── naive_model.py        # Naive seasonal baseline
│   │   ├── prophet_model.py      # Prophet with seasonality
│   │   └── xgboost_model.py      # XGBoost with feature importance
│   ├── evaluation/
│   │   ├── metrics.py            # MAE, RMSE, MAPE, SMAPE, WAPE, bias
│   │   └── backtesting.py        # Walk-forward validator
│   ├── visualization/
│   │   └── plots.py              # Matplotlib/Seaborn plotting
│   ├── pipelines/
│   │   └── training.py           # Full training pipeline
│   └── utils/
│       ├── config.py             # YAML config loader
│       └── logger.py             # Logging setup
├── web/                          # Live dashboard (static) + build_data.py
├── tests/
│   ├── test_cleaning.py
│   ├── test_validation.py
│   ├── test_features.py
│   ├── test_metrics.py
│   ├── test_backtesting.py
│   └── test_naive.py
└── .github/workflows/
    └── ci.yml                    # GitHub Actions CI
```

---

## Quick Start

```bash
# Install
pip install -r requirements.txt
pip install -e .

# Place dataset
cp /path/to/online_retail_II.xlsx data/raw/

# Run pipeline
python -c "from src.pipelines.training import main; main()"

# Run tests
pytest tests/ -v

# Run EDA
jupyter notebook notebooks/eda.ipynb
```

---

## Docker

```bash
# Full pipeline
docker compose up forecasting

# MLflow tracking
docker compose --profile mlflow up

# Jupyter
docker compose --profile jupyter up
```

---

## Feature Engineering

For each SKU, the system generates (using only historical data):

| Feature Group | Details |
|--------------|---------|
| **Lags** | Demand at t−1, t−7, t−14, t−28, t−56 |
| **Rolling stats** | Mean, median, std, min, max over 7/14/28/56 day windows |
| **EMA** | Exponential moving averages at 7/14/28 day spans |
| **Calendar** | Day of week, week of year, month, quarter, year, weekend flag |

---

## Models

### Naive Seasonal
- Same-day-last-period forecast (configurable period)
- Serves as minimum performance threshold

### Prophet
- Automatic changepoint detection
- Weekly/monthly/yearly multiplicative seasonality
- Optional hyperparameter tuning via Optuna

### XGBoost
- Trained on engineered lag/rolling/calendar features
- Early stopping to prevent overfitting
- Feature importance analysis
- Optional hyperparameter tuning via Optuna

---

## Evaluation

**Walk-forward validation** with rolling-origin:
- N folds with configurable initial window, horizon, and step
- Each fold trains on expanding window, tests on next horizon
- Prevents time-series leakage from single train/test split

**Metrics**: MAE, RMSE, MAPE, SMAPE, WAPE, Bias, Forecast Accuracy (100 − MAPE)

---

## MLflow

Experiment tracking with automatic metric logging:

```bash
mlflow ui
# or docker compose --profile mlflow up
# → http://localhost:5001
```

---

## Generated Reports

After pipeline run, `reports/figures/` contains:
- Daily sales trend, distribution, weekly/monthly seasonality
- Top 20 SKUs by total demand
- Country distribution (top 20 countries)
- Actual vs forecast scatter + residual histograms (per model)
- Feature correlation heatmap
- Feature importance (XGBoost)

---

## CI/CD

GitHub Actions automatically runs on push/PR:
1. Ruff linting
2. Black formatting check
3. Pytest (37+ tests)
4. Import verification

---

## Limitations

- Intermittent demand inflates MAPE for many SKUs
- No external regressors (holidays, promotions, weather)
- Two-year dataset limits yearly seasonality estimation
- Cold-start problem for new products

---

## Roadmap

- [x] Data ingestion & cleaning (UCI Online Retail II)
- [x] Feature engineering (lags, rolling stats, calendar)
- [x] Forecasting models (Naive, Prophet, XGBoost)
- [x] Walk-forward validation & evaluation
- [x] 37 unit tests
- [x] Docker support
- [ ] CLI (`python -m src.predict --sku 85123A --days 30`)
- [x] Live web dashboard (`web/`, deployed on Vercel)
- [ ] Bias-corrected or quantile XGBoost so total demand is not under-forecast
- [ ] Best-model-per-SKU selection
- [ ] SHAP explanations & confidence intervals
- [ ] 50+ tests

---

## License

MIT
