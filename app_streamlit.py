from datetime import timedelta

import pandas as pd
import streamlit as st

from forecast import DATA, forecast_day, metrics_for, read_hourly_prices


@st.cache_data
def load_prices():
    return read_hourly_prices(DATA)


def main():
    st.set_page_config(page_title='Electricity Price Forecast', layout='wide')
    st.title('Day-ahead electricity price forecast')
    st.write('Compare XGBoost with prices from the same hours on the preceding day.')

    prices = load_prices()
    first_day = prices.first_valid_index().date()
    last_day = prices.last_valid_index().date()
    target = st.date_input('Forecast date', value=last_day, min_value=first_day + timedelta(days=15),
                           max_value=last_day + timedelta(days=1))
    try:
        frame = forecast_day(prices, target)
    except ValueError as error:
        st.info(str(error))
        return
    metrics = metrics_for(frame)
    if metrics:
        st.markdown('#### Backtest metrics')
        st.dataframe(pd.DataFrame.from_dict(metrics, orient='index').style.format('{:.2f}'),
                     use_container_width=True)
    st.line_chart(frame.dropna(axis=1, how='all'))
    st.download_button('Download forecast', frame.rename_axis('datetime').to_csv(),
                       file_name=f'forecast-{target}.csv', mime='text/csv')


if __name__ == '__main__':
    main()
