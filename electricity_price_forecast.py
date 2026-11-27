import argparse
from datetime import date
from pathlib import Path

from forecast import DATA, forecast_day, metrics_for, read_hourly_prices


def main():
    parser = argparse.ArgumentParser(description='Forecast 24 hourly prices from earlier observations.')
    parser.add_argument('--data', type=Path, default=DATA, help='CSV with PersianDate, Hour No, and Average columns.')
    parser.add_argument('--date', type=date.fromisoformat, help='Gregorian forecast date, YYYY-MM-DD.')
    parser.add_argument('--output', type=Path, help='Optional output CSV path.')
    args = parser.parse_args()
    try:
        prices = read_hourly_prices(args.data)
        day = args.date or prices.last_valid_index().date()
        forecast = forecast_day(prices, day)
    except (ValueError, OSError) as error:
        parser.error(str(error))
    print(forecast.round(2).to_string())
    for model, metrics in metrics_for(forecast).items():
        print(f"{model}: MAE={metrics['MAE']:.2f}, RMSE={metrics['RMSE']:.2f}")
    if args.output:
        forecast.rename_axis('datetime').to_csv(args.output)


if __name__ == '__main__':
    main()
