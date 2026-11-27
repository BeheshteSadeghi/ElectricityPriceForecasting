from datetime import date
from pathlib import Path

import jdatetime
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from xgboost import XGBRegressor


DATA = Path(__file__).with_name('data.csv')
FEATURES = ['hour', 'weekday', 'month', 'lag_24', 'lag_48', 'lag_168']


def read_hourly_prices(path=DATA):
    raw = pd.read_csv(path, usecols=['PersianDate', 'Hour No', 'Average'])
    dates = {
        value: jdatetime.date(*map(int, value.split('/'))).togregorian()
        for value in raw['PersianDate'].unique()
    }
    raw['datetime'] = pd.to_datetime(raw['PersianDate'].map(dates)) + pd.to_timedelta(raw['Hour No'] - 1, unit='h')
    prices = pd.to_numeric(raw['Average'], errors='coerce').groupby(raw['datetime']).mean()
    prices.name = 'actual'
    return prices.sort_index().asfreq('h')


def design(index, known_prices):
    table = pd.DataFrame(index=index)
    table['hour'] = index.hour
    table['weekday'] = index.dayofweek
    table['month'] = index.month
    for hours in (24, 48, 168):
        past_index = index - pd.Timedelta(hours=hours)
        table[f'lag_{hours}'] = known_prices.reindex(past_index).to_numpy()
    return table


def forecast_day(prices, target_day: date):
    hours = pd.date_range(pd.Timestamp(target_day), periods=24, freq='h')
    history = prices.loc[prices.index < hours[0]]
    if len(history.dropna()) < 14 * 24:
        raise ValueError('Choose a day with at least 14 days of earlier price observations.')
    training = design(history.index, history).join(history).dropna()
    if len(training) < 7 * 24:
        raise ValueError('Not enough historical rows have a complete lag window.')
    future = design(hours, history)
    if future[FEATURES].isna().any().any():
        raise ValueError('The previous day, two days earlier, and the previous week need complete hourly prices.')
    model = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.06,
                         random_state=42, n_jobs=2, objective='reg:squarederror')
    model.fit(training[FEATURES], training['actual'])
    return pd.DataFrame({
        'actual': prices.reindex(hours),
        'xgboost': model.predict(future[FEATURES]),
        'previous_day': future['lag_24'],
    }, index=hours)


def metrics_for(frame):
    observed = frame.dropna(subset=['actual'])
    if observed.empty:
        return {}
    return {
        name: {'MAE': mean_absolute_error(observed['actual'], observed[name]),
               'RMSE': root_mean_squared_error(observed['actual'], observed[name])}
        for name in ('xgboost', 'previous_day')
    }
