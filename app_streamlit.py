# -*- coding: utf-8 -*-
"""
اپلیکیشن Streamlit برای پیش‌بینی قیمت برق
"""
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, r2_score
import xgboost as xgb
import plotly.graph_objects as go
import warnings
warnings.filterwarnings('ignore')

# پارامترهای ثابت مدل (بدون Optuna برای سرعت)
DEFAULT_XGB_PARAMS = {
    'n_estimators': 400,
    'max_depth': 6,
    'learning_rate': 0.05,
    'subsample': 0.8,
    'colsample_bytree': 0.8,
    'min_child_weight': 3,
    'gamma': 0.1,
    'reg_alpha': 1.0,
    'reg_lambda': 1.0,
    'random_state': 42,
    'n_jobs': -1
}

def load_and_preprocess(df_raw, up_to_date=None):
    """
    بارگذاری و پیش‌پردازش داده‌ها (مشابه اسکریپت اصلی).
    اگر up_to_date داده شود، فقط ردیف‌های با PersianDate <= up_to_date استفاده می‌شوند.
    """
    df = df_raw.copy()
    if '#' in df.columns:
        df = df.drop('#', axis=1)
    df = df.dropna(subset=['Average'])
    df = df.sort_values(['PersianDate', 'Hour No']).reset_index(drop=True)

    df['persian_year'] = df['PersianDate'].str.split('/').str[0].astype(int)
    df['persian_month'] = df['PersianDate'].str.split('/').str[1].astype(int)
    df['persian_day'] = df['PersianDate'].str.split('/').str[2].astype(int)

    if up_to_date is not None:
        # فیلتر تا تاریخ مورد نظر (شامل آن روز)
        df = df[df['PersianDate'] <= up_to_date].copy().reset_index(drop=True)
    if len(df) == 0:
        return None, None, None, None

    start_date = pd.Timestamp('2021-03-21')
    df['datetime'] = start_date + pd.to_timedelta(df.index, unit='h')
    df = df.set_index('datetime')

    df['year'] = df.index.year
    df['month'] = df.index.month
    df['day'] = df.index.day
    df['hour'] = df.index.hour
    df['day_of_week'] = df.index.dayofweek
    df['day_of_year'] = df.index.dayofyear
    df['week_of_year'] = df.index.isocalendar().week.astype(int)

    df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
    df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

    for lag in [1, 2, 3, 6, 12, 24, 48, 72]:
        df[f'Average_lag_{lag}'] = df['Average'].shift(lag)
        df[f'Ave_Eco_lag_{lag}'] = df['Ave Eco'].shift(lag)
        df[f'Ave_Req_lag_{lag}'] = df['Ave Req'].shift(lag)

    for window in [6, 12, 24, 48]:
        df[f'Average_rolling_mean_{window}'] = df['Average'].rolling(window=window).mean()
        df[f'Average_rolling_std_{window}'] = df['Average'].rolling(window=window).std()
        df[f'Average_rolling_max_{window}'] = df['Average'].rolling(window=window).max()
        df[f'Average_rolling_min_{window}'] = df['Average'].rolling(window=window).min()

    df = df.dropna()
    if len(df) < 100:
        return None, None, None, None

    feature_cols = [c for c in df.columns if c != 'Average' and c != 'PersianDate']
    X = df[feature_cols].copy()
    y = df['Average'].copy()
    return df, X, y, feature_cols


def train_and_predict_date_in_file(df, X, y, feature_cols, target_date):
    """آموزش با داده قبل از target_date و پیش‌بینی برای 24 ساعت آن روز."""
    train_mask = df['PersianDate'] < target_date
    test_mask = df['PersianDate'] == target_date
    if not train_mask.any() or not test_mask.any():
        return None, None, None, None, None
    X_train = X.loc[train_mask]
    y_train = y.loc[train_mask]
    X_test = X.loc[test_mask]
    y_test = y.loc[test_mask]
    if len(X_test) != 24:
        return None, None, None, None, None

    scaler_X = StandardScaler()
    scaler_y = StandardScaler()
    X_train_scaled = scaler_X.fit_transform(X_train)
    X_test_scaled = scaler_X.transform(X_test)
    y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()

    model = xgb.XGBRegressor(**DEFAULT_XGB_PARAMS)
    model.fit(X_train_scaled, y_train_scaled)
    y_pred_scaled = model.predict(X_test_scaled)
    y_pred = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

    mae = mean_absolute_error(y_test.values, y_pred)
    r2 = r2_score(y_test.values, y_pred)
    return y_test, y_pred, X_test.index, mae, r2


def expert_predict_date_in_file(df, target_date, y_actual, deltas=(-3, -2, -1, 0, 1, 2, 3)):
    """
    روش کارشناس: برای هر ساعت، قیمت همان ساعت روز قبل + دلتا (۲ یا ۳ واحد کم/زیاد).
    برمی‌گرداند: (y_pred_expert, best_delta, mae_expert, r2_expert)
    """
    unique_dates = sorted(df['PersianDate'].unique().tolist())
    if target_date not in unique_dates:
        return None, None, None, None
    idx = unique_dates.index(target_date)
    if idx == 0:
        return None, None, None, None
    prev_date = unique_dates[idx - 1]
    yesterday_df = df[df['PersianDate'] == prev_date].sort_index()
    if len(yesterday_df) != 24:
        return None, None, None, None
    yesterday_24h = yesterday_df['Average'].values
    y_vals = y_actual if hasattr(y_actual, 'values') else np.asarray(y_actual)

    best_delta = None
    best_mae = float('inf')
    best_pred = None
    best_r2 = None
    for delta in deltas:
        y_pred_expert = yesterday_24h + delta
        mae_ex = mean_absolute_error(y_vals, y_pred_expert)
        r2_ex = r2_score(y_vals, y_pred_expert)
        if mae_ex < best_mae:
            best_mae = mae_ex
            best_delta = delta
            best_pred = y_pred_expert
            best_r2 = r2_ex
    return best_pred, best_delta, best_mae, best_r2


def predict_future_24h(df, X, y, feature_cols, scaler_X, scaler_y, model, target_date_str):
    """
    پیش‌بینی 24 ساعت برای تاریخی که در فایل نیست.
    از آخرین داده‌ها برای ساخت ویژگی‌ها استفاده می‌شود و ساعت‌های روز target_date ساخته می‌شوند.
    """
    try:
        from jdatetime import datetime as jdt
    except ImportError:
        jdt = None
    if jdt is not None:
        parts = target_date_str.strip().split('/')
        if len(parts) != 3:
            return None, None, None
        try:
            jy, jm, jd = int(parts[0]), int(parts[1]), int(parts[2])
            jdate = jdt(jy, jm, jd)
            gdate = jdate.togregorian()
            hours = pd.date_range(start=pd.Timestamp(gdate), periods=24, freq='H')
        except Exception:
            last_idx = df.index[-1]
            hours = pd.date_range(start=last_idx + pd.Timedelta(hours=1), periods=24, freq='H')
    else:
        last_idx = df.index[-1]
        hours = pd.date_range(start=last_idx + pd.Timedelta(hours=1), periods=24, freq='H')

    temp_df = df.copy()
    future_predictions = []
    last_24h_data = df.iloc[-24:]
    pattern_24h_ago = last_24h_data['Average'].values

    for hour_ahead in range(1, 25):
        next_datetime = hours[hour_ahead - 1]

        pattern_hour_idx = (hour_ahead - 1) % 24
        similar_hour_idx = last_24h_data.index[pattern_hour_idx]
        base_row = df.loc[[similar_hour_idx]].copy()
        base_row.index = [next_datetime]
        new_row = base_row.copy()

        new_row['year'] = next_datetime.year
        new_row['month'] = next_datetime.month
        new_row['day'] = next_datetime.day
        new_row['hour'] = next_datetime.hour
        new_row['day_of_week'] = next_datetime.dayofweek
        new_row['day_of_year'] = next_datetime.dayofyear
        new_row['week_of_year'] = next_datetime.isocalendar().week
        new_row['hour_sin'] = np.sin(2 * np.pi * new_row['hour'] / 24)
        new_row['hour_cos'] = np.cos(2 * np.pi * new_row['hour'] / 24)
        new_row['day_sin'] = np.sin(2 * np.pi * new_row['day_of_week'] / 7)
        new_row['day_cos'] = np.cos(2 * np.pi * new_row['day_of_week'] / 7)
        new_row['month_sin'] = np.sin(2 * np.pi * new_row['month'] / 12)
        new_row['month_cos'] = np.cos(2 * np.pi * new_row['month'] / 12)

        for lag in [1, 2, 3, 6, 12, 24, 48, 72]:
            if lag <= len(future_predictions):
                new_row[f'Average_lag_{lag}'] = future_predictions[-lag]
            elif lag <= len(temp_df):
                new_row[f'Average_lag_{lag}'] = temp_df['Average'].iloc[-lag]
            else:
                new_row[f'Average_lag_{lag}'] = temp_df['Average'].iloc[-1]
            if lag <= len(temp_df):
                new_row[f'Ave_Eco_lag_{lag}'] = temp_df['Ave Eco'].iloc[-lag]
                new_row[f'Ave_Req_lag_{lag}'] = temp_df['Ave Req'].iloc[-lag]
            else:
                new_row[f'Ave_Eco_lag_{lag}'] = temp_df['Ave Eco'].iloc[-1]
                new_row[f'Ave_Req_lag_{lag}'] = temp_df['Ave Req'].iloc[-1]

        historical_values = list(temp_df['Average'].iloc[-min(48, len(temp_df)):].values)
        combined_values = historical_values + future_predictions
        for window in [6, 12, 24, 48]:
            if window <= len(combined_values):
                window_data = combined_values[-window:]
                new_row[f'Average_rolling_mean_{window}'] = np.mean(window_data)
                new_row[f'Average_rolling_std_{window}'] = np.std(window_data) if len(window_data) > 1 else 0
                new_row[f'Average_rolling_max_{window}'] = np.max(window_data)
                new_row[f'Average_rolling_min_{window}'] = np.min(window_data)
            else:
                new_row[f'Average_rolling_mean_{window}'] = temp_df[f'Average_rolling_mean_{window}'].iloc[-1]
                new_row[f'Average_rolling_std_{window}'] = temp_df[f'Average_rolling_std_{window}'].iloc[-1]
                new_row[f'Average_rolling_max_{window}'] = temp_df[f'Average_rolling_max_{window}'].iloc[-1]
                new_row[f'Average_rolling_min_{window}'] = temp_df[f'Average_rolling_min_{window}'].iloc[-1]

        X_new = new_row[feature_cols].values.reshape(1, -1)
        X_new_scaled = scaler_X.transform(X_new)
        y_pred_scaled = model.predict(X_new_scaled)[0]
        y_pred_model = scaler_y.inverse_transform([[y_pred_scaled]])[0][0]

        pattern_base = pattern_24h_ago[pattern_hour_idx]
        if pattern_hour_idx > 0:
            prev_pattern = pattern_24h_ago[pattern_hour_idx - 1]
            pattern_ratio = pattern_base / prev_pattern if prev_pattern > 0 else 1.0
        else:
            pattern_ratio = pattern_base / pattern_24h_ago[-1] if pattern_24h_ago[-1] > 0 else 1.0

        if len(future_predictions) > 0:
            pattern_adjusted = future_predictions[-1] * pattern_ratio
            y_pred = 0.4 * y_pred_model + 0.6 * pattern_adjusted
        else:
            last_value = temp_df['Average'].iloc[-1]
            pattern_adjusted = last_value * pattern_ratio
            y_pred = 0.45 * y_pred_model + 0.55 * pattern_adjusted

        future_predictions.append(y_pred)
        new_row['Average'] = y_pred
        temp_df = pd.concat([temp_df, new_row])

    y_pred_24h = np.array(future_predictions)
    hour_labels = [f'{i}:00' for i in range(1, 25)]
    return y_pred_24h, hour_labels, hours


def main():
    st.set_page_config(page_title='پیش‌بینی قیمت برق', page_icon='⚡', layout='wide')
    st.title('⚡ پیش‌بینی قیمت برق')
    st.markdown('یک تاریخ انتخاب کنید. اگر تاریخ در داده باشد، مقایسهٔ واقعی با پیش‌بینی نمایش داده می‌شود؛ در غیر این صورت پیش‌بینی ۲۴ ساعت آن روز نمایش داده می‌شود.')

    @st.cache_data
    def load_data():
        df = pd.read_csv('data.csv')
        return df

    try:
        df_raw = load_data()
    except Exception as e:
        st.error(f'خطا در بارگذاری data.csv: {e}')
        return

    if '#' in df_raw.columns:
        df_raw = df_raw.drop('#', axis=1)
    unique_dates = sorted(df_raw['PersianDate'].dropna().unique().tolist())

    col1, col2 = st.columns([1, 2])
    with col1:
        mode = st.radio(
            'نوع تاریخ',
            ['انتخاب از تاریخ‌های موجود در فایل', 'ورود تاریخ دلخواه (مثلاً برای پیش‌بینی آینده)'],
            horizontal=False
        )
        if mode == 'انتخاب از تاریخ‌های موجود در فایل':
            selected_date = st.selectbox('تاریخ', unique_dates, index=max(0, len(unique_dates) - 30))
        else:
            selected_date = st.text_input(
                'تاریخ شمسی (مثال: 1401/06/15)',
                value='1401/06/15',
                help='قالب: سال/ماه/روز'
            )
            if not selected_date or '/' not in selected_date:
                st.warning('تاریخ را به صورت سال/ماه/روز وارد کنید.')
                return

    run = st.button('اجرای پیش‌بینی')

    if not run:
        st.info('تاریخ را انتخاب کرده و دکمهٔ «اجرای پیش‌بینی» را بزنید.')
        return

    date_in_file = selected_date in unique_dates

    if date_in_file:
        with st.spinner('در حال بارگذاری و پیش‌پردازش داده‌ها تا قبل از تاریخ انتخابی...'):
            df, X, y, feature_cols = load_and_preprocess(df_raw, up_to_date=selected_date)
        if df is None or len(df) < 100:
            st.error('دادهٔ کافی تا قبل از این تاریخ وجود ندارد.')
            return
        with st.spinner('در حال آموزش مدل و پیش‌بینی...'):
            y_test, y_pred, time_index, mae, r2 = train_and_predict_date_in_file(
                df, X, y, feature_cols, selected_date
            )
        if y_test is None:
            st.error('برای این تاریخ ۲۴ رکورد ساعتی در داده یافت نشد.')
            return

        # روش کارشناس: قیمت روز قبل ± ۲ یا ۳ واحد
        y_pred_expert, best_delta, mae_expert, r2_expert = expert_predict_date_in_file(df, selected_date, y_test.values)
        if y_pred_expert is None:
            y_pred_expert = np.full(24, np.nan)
            best_delta = 0
            mae_expert = r2_expert = np.nan

        st.success(f'مدل با دادهٔ قبل از {selected_date} آموزش داده شد.')

        st.subheader('مقایسهٔ مدل XGBoost با روش کارشناس (قیمت روز قبل ± ۲ یا ۳ واحد)')
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        with col_m1:
            st.metric('مدل XGBoost — MAE', f'{mae:,.0f}')
        with col_m2:
            st.metric('مدل XGBoost — R²', f'{r2:.4f}')
        with col_m3:
            st.metric('روش کارشناس — MAE', f'{mae_expert:,.0f}' if not np.isnan(mae_expert) else '—')
        with col_m4:
            st.metric('روش کارشناس — R²', f'{r2_expert:.4f}' if not np.isnan(r2_expert) else '—')
        if not np.isnan(mae_expert):
            if mae < mae_expert:
                st.success(f'در این تاریخ مدل XGBoost بهتر است (MAE کمتر به اندازهٔ {mae_expert - mae:,.0f}).')
            else:
                st.info(f'در این تاریخ روش کارشناس بهتر است (دلتای بهینه: {best_delta:+d} واحد).')

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=time_index,
            y=y_test.values,
            mode='lines+markers',
            name='مقادیر واقعی',
            line=dict(color='#1f77b4', width=2),
            marker=dict(size=6)
        ))
        fig.add_trace(go.Scatter(
            x=time_index,
            y=y_pred,
            mode='lines+markers',
            name='مدل XGBoost',
            line=dict(color='#ff7f0e', width=2, dash='dash'),
            marker=dict(size=6)
        ))
        if not np.isnan(y_pred_expert).all():
            fig.add_trace(go.Scatter(
                x=time_index,
                y=y_pred_expert,
                mode='lines+markers',
                name=f'روش کارشناس (روز قبل {best_delta:+d} واحد)',
                line=dict(color='#2ca02c', width=2, dash='dot'),
                marker=dict(size=6)
            ))
        fig.update_layout(
            title=f'مقایسهٔ واقعی، مدل XGBoost و روش کارشناس — {selected_date}',
            xaxis_title='زمان',
            yaxis_title='قیمت (Average)',
            hovermode='x unified',
            template='plotly_white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            height=500
        )
        fig.update_xaxes(tickangle=-45)
        st.plotly_chart(fig, use_container_width=True)

    else:
        with st.spinner('در حال بارگذاری و پیش‌پردازش کل داده‌ها...'):
            df, X, y, feature_cols = load_and_preprocess(df_raw, up_to_date=None)
        if df is None:
            st.error('دادهٔ کافی در فایل وجود ندارد.')
            return
        scaler_X = StandardScaler()
        scaler_y = StandardScaler()
        X_scaled = scaler_X.fit_transform(X)
        y_scaled = scaler_y.fit_transform(y.values.reshape(-1, 1)).ravel()
        with st.spinner('در حال آموزش مدل...'):
            model = xgb.XGBRegressor(**DEFAULT_XGB_PARAMS)
            model.fit(X_scaled, y_scaled)
        with st.spinner('در حال پیش‌بینی ۲۴ ساعت برای تاریخ انتخابی...'):
            y_pred_24h, hour_labels, hours = predict_future_24h(
                df, X, y, feature_cols, scaler_X, scaler_y, model, selected_date
            )
        if y_pred_24h is None:
            st.error('پیش‌بینی برای این تاریخ انجام نشد. تاریخ را به صورت سال/ماه/روز وارد کنید.')
            return

        # روش کارشناس برای آینده: همان قیمت آخرین روز (یا ± دلتا)
        delta_future = st.sidebar.number_input('دلتای روش کارشناس (واحد) برای پیش‌بینی آینده', value=0, min_value=-5, max_value=5, step=1, help='قیمت همان ساعت آخرین روز + این مقدار')
        last_24h = df['Average'].iloc[-24:].values
        y_expert_future = last_24h + delta_future

        st.success(f'پیش‌بینی قیمت برق برای ۲۴ ساعت روز {selected_date} (تاریخ در فایل نبود؛ از کل داده استفاده شد).')

        st.subheader('مقایسهٔ مدل XGBoost با روش کارشناس (آخرین روز ± دلتا)')
        fig = go.Figure()
        x_axis = hour_labels if hour_labels else list(range(1, 25))
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=y_pred_24h,
            mode='lines+markers',
            name='مدل XGBoost',
            line=dict(color='#ff7f0e', width=2),
            marker=dict(size=8)
        ))
        fig.add_trace(go.Scatter(
            x=x_axis,
            y=y_expert_future,
            mode='lines+markers',
            name=f'روش کارشناس (آخرین روز {delta_future:+d} واحد)',
            line=dict(color='#2ca02c', width=2, dash='dash'),
            marker=dict(size=8)
        ))
        fig.update_layout(
            title=f'مقایسهٔ مدل XGBoost و روش کارشناس — ۲۴ ساعت روز {selected_date}',
            xaxis_title='ساعت',
            yaxis_title='قیمت (Average)',
            hovermode='x unified',
            template='plotly_white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1),
            height=500
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander('مقادیر عددی پیش‌بینی'):
            tbl = pd.DataFrame({
                'ساعت': x_axis,
                'مدل XGBoost': y_pred_24h,
                f'روش کارشناس ({delta_future:+d})': y_expert_future
            })
            st.dataframe(tbl, use_container_width=True, hide_index=True)


if __name__ == '__main__':
    main()
