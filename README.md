# Day-Ahead Electricity Prices

Forecasts 24 hourly prices using historical observations and offers a Streamlit dashboard and CSV export.

[Run the project](#quick-start) · [Verification](#verification) · [Files](#repository-map)

| | |
| --- | --- |
| Stack | Python · XGBoost · Streamlit |
| Entry point | [`forecast.py`](forecast.py) |
| Focus | electricity-prices · time-series · xgboost · streamlit · backtesting |

## How it works

```mermaid
flowchart LR
    A["Solar Hijri market rows"]
    B["hourly series"]
    C["lag features"]
    D["model and baseline"]
    E["dashboard"]
    A --> B --> C --> D --> E
```

## Quick start

```sh
python -m pip install -r requirements_streamlit.txt
python electricity_price_forecast.py
streamlit run app_streamlit.py
```

Use `--date YYYY-MM-DD` to test a specific Gregorian date and `--output forecast.csv` to save the result.

## Data and validation

The model predicts the `Average` column in [data.csv](data.csv). It converts the original Solar Hijri dates to Gregorian timestamps, treats market hours 1–24 as the hourly slots beginning at 00:00, and averages multiple observations in the same settlement hour. It leaves missing hours missing. Forecasts require complete lag values from one day, two days, and one week earlier.

For each requested date, training ends before that day begins. Model inputs are calendar features and earlier prices. The previous day's same-hour prices form the baseline. When observed prices exist, the dashboard reports MAE and RMSE on those observations.

The existing plots and forecast CSV in the repository document an earlier exploratory run. Use the CLI or dashboard to generate results for the current method. Error metrics are in the original price units provided by the source file.

## Verification

On the final complete observed day, XGBoost MAE was 26,188 versus 26,512 for the previous-day baseline. Its RMSE was higher.

## Repository map

| Path | Purpose |
| --- | --- |
| [`forecast.py`](forecast.py) | Feature and forecasting logic |
| [`electricity_price_forecast.py`](electricity_price_forecast.py) | CLI |
| [`app_streamlit.py`](app_streamlit.py) | Dashboard |
| [`data.csv`](data.csv) | Bundled market data |

## Scope

That comparison covers one day. The baseline can outperform the model on some error measures. Legacy plots record earlier exploratory runs.
