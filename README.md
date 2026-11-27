# Day-Ahead Electricity Price Forecasting

A Python and Streamlit project for forecasting 24 hourly electricity prices from historical observations. The dashboard supports historical backtesting and a CSV export.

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

## Example result

On the final complete day in the bundled sample, XGBoost had a lower MAE than the previous-day baseline (**26,188 vs. 26,512**) and a higher RMSE (**41,006 vs. 40,469**). This check covers one day.
