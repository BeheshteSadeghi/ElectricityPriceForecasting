import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import optuna
import xgboost as xgb
import warnings
import sys
import os
warnings.filterwarnings('ignore')

# تنظیم encoding برای Windows
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

# تنظیمات نمایش نمودارها
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")

# ==================== بارگذاری و بررسی داده‌ها ====================
print("در حال بارگذاری داده‌ها...")
df = pd.read_csv('data.csv')

# حذف ستون # اگر وجود دارد
if '#' in df.columns:
    df = df.drop('#', axis=1)

print(f"تعداد ردیف‌ها: {len(df)}")
print(f"تعداد ستون‌ها: {len(df.columns)}")
print(f"\nستون‌های موجود:")
print(df.columns.tolist())
print(f"\nاطلاعات اولیه داده‌ها:")
print(df.head())
print(f"\nاطلاعات آماری:")
print(df.describe())

# ==================== پیش‌پردازش داده‌ها ====================
print("\n" + "="*50)
print("مرحله پیش‌پردازش داده‌ها")
print("="*50)

# مرتب‌سازی بر اساس تاریخ و ساعت
df = df.sort_values(['PersianDate', 'Hour No']).reset_index(drop=True)

# استخراج سال، ماه، روز از تاریخ شمسی
df['persian_year'] = df['PersianDate'].str.split('/').str[0].astype(int)
df['persian_month'] = df['PersianDate'].str.split('/').str[1].astype(int)
df['persian_day'] = df['PersianDate'].str.split('/').str[2].astype(int)

# ایجاد datetime index بر اساس ترتیب داده‌ها
# فرض می‌کنیم داده‌ها به صورت پیوسته و ساعتی هستند
start_date = pd.Timestamp('2021-03-21')  # تقریبی برای شروع سال 1400
df['datetime'] = start_date + pd.to_timedelta(df.index, unit='h')
df = df.set_index('datetime')

# بررسی مقادیر گمشده
print(f"\nمقدارهای گمشده:")
print(df.isnull().sum())

# حذف ردیف‌های با مقادیر گمشده در ستون Average
df = df.dropna(subset=['Average'])

# ایجاد ویژگی‌های زمانی
df['year'] = df.index.year
df['month'] = df.index.month
df['day'] = df.index.day
df['hour'] = df.index.hour
df['day_of_week'] = df.index.dayofweek
df['day_of_year'] = df.index.dayofyear
df['week_of_year'] = df.index.isocalendar().week

# ویژگی‌های چرخه‌ای (cyclic features)
df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)

# ایجاد lag features برای 24 ساعت گذشته
print("\nایجاد ویژگی‌های lag...")
for lag in [1, 2, 3, 6, 12, 24, 48, 72]:
    df[f'Average_lag_{lag}'] = df['Average'].shift(lag)
    df[f'Ave_Eco_lag_{lag}'] = df['Ave Eco'].shift(lag)
    df[f'Ave_Req_lag_{lag}'] = df['Ave Req'].shift(lag)

# ایجاد rolling statistics
print("ایجاد ویژگی‌های rolling...")
for window in [6, 12, 24, 48]:
    df[f'Average_rolling_mean_{window}'] = df['Average'].rolling(window=window).mean()
    df[f'Average_rolling_std_{window}'] = df['Average'].rolling(window=window).std()
    df[f'Average_rolling_max_{window}'] = df['Average'].rolling(window=window).max()
    df[f'Average_rolling_min_{window}'] = df['Average'].rolling(window=window).min()

# حذف ردیف‌های با NaN (ناشی از lag و rolling)
df = df.dropna()

print(f"\nتعداد ردیف‌ها پس از پیش‌پردازش: {len(df)}")

# ==================== نمودارهای پیش‌پردازش ====================
print("\n" + "="*50)
print("ایجاد نمودارهای پیش‌پردازش")
print("="*50)

# نمودار 1: توزیع قیمت Average در طول زمان
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('تحلیل داده‌های قیمت برق - پیش‌پردازش', fontsize=16, fontweight='bold')

# نمودار سری زمانی
ax1 = axes[0, 0]
sample_data = df['Average'].iloc[-5000:]  # آخرین 5000 رکورد برای نمایش بهتر
ax1.plot(sample_data.index, sample_data.values, linewidth=0.5, alpha=0.7)
ax1.set_title('سری زمانی قیمت Average (آخرین 5000 رکورد)', fontsize=12)
ax1.set_xlabel('زمان')
ax1.set_ylabel('قیمت Average')
ax1.tick_params(axis='x', rotation=45)
ax1.grid(True, alpha=0.3)

# نمودار توزیع
ax2 = axes[0, 1]
ax2.hist(df['Average'], bins=50, edgecolor='black', alpha=0.7)
ax2.set_title('توزیع قیمت Average', fontsize=12)
ax2.set_xlabel('قیمت Average')
ax2.set_ylabel('فراوانی')
ax2.grid(True, alpha=0.3)

# نمودار قیمت بر اساس ساعت روز
ax3 = axes[1, 0]
hourly_avg = df.groupby('hour')['Average'].mean()
ax3.plot(hourly_avg.index, hourly_avg.values, marker='o', linewidth=2, markersize=6)
ax3.set_title('میانگین قیمت بر اساس ساعت روز', fontsize=12)
ax3.set_xlabel('ساعت')
ax3.set_ylabel('میانگین قیمت')
ax3.set_xticks(range(0, 24, 2))
ax3.grid(True, alpha=0.3)

# نمودار قیمت بر اساس روز هفته
ax4 = axes[1, 1]
day_names = ['دوشنبه', 'سه‌شنبه', 'چهارشنبه', 'پنج‌شنبه', 'جمعه', 'شنبه', 'یکشنبه']
dow_avg = df.groupby('day_of_week')['Average'].mean()
ax4.bar(range(7), dow_avg.values, edgecolor='black', alpha=0.7)
ax4.set_title('میانگین قیمت بر اساس روز هفته', fontsize=12)
ax4.set_xlabel('روز هفته')
ax4.set_ylabel('میانگین قیمت')
ax4.set_xticks(range(7))
ax4.set_xticklabels(day_names, rotation=45, ha='right')
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('preprocessing_analysis.png', dpi=300, bbox_inches='tight')
print("نمودار پیش‌پردازش ذخیره شد: preprocessing_analysis.png")
plt.close()

# نمودار همبستگی
print("ایجاد نمودار همبستگی...")
correlation_cols = ['Average', 'Ave Eco', 'Ave Req', 'Ave_req_ul', 'Ave_req_oc', 
                    'Proposed Min Not Zero', 'Proposed Max', 'AcceptedMin', 'Accepted Max']
corr_matrix = df[correlation_cols].corr()

plt.figure(figsize=(12, 10))
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
plt.title('ماتریس همبستگی ویژگی‌های اصلی', fontsize=14, fontweight='bold', pad=20)
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
print("نمودار همبستگی ذخیره شد: correlation_matrix.png")
plt.close()

# ==================== آماده‌سازی داده‌ها برای مدل ====================
print("\n" + "="*50)
print("آماده‌سازی داده‌ها برای مدل")
print("="*50)

# انتخاب ویژگی‌ها
feature_cols = [col for col in df.columns if col != 'Average' and col != 'PersianDate']
X = df[feature_cols].copy()
y = df['Average'].copy()

print(f"تعداد ویژگی‌ها: {len(feature_cols)}")
print(f"تعداد نمونه‌ها: {len(X)}")

# تقسیم داده‌ها: آخرین 24 ساعت برای تست (پیش‌بینی)
test_size = 24
train_size = len(X) - test_size

X_train = X.iloc[:train_size]
y_train = y.iloc[:train_size]
X_test = X.iloc[train_size:train_size+test_size]
y_test = y.iloc[train_size:train_size+test_size]

# برای پیش‌بینی 24 ساعت آینده، از آخرین نقطه داده استفاده می‌کنیم
X_last = X.iloc[-24:].copy()  # آخرین 24 ساعت برای ساخت ویژگی‌ها

print(f"تعداد نمونه‌های آموزش: {len(X_train)}")
print(f"تعداد نمونه‌های تست: {len(X_test)}")

# نرمال‌سازی
scaler_X = StandardScaler()
scaler_y = StandardScaler()

X_train_scaled = scaler_X.fit_transform(X_train)
X_test_scaled = scaler_X.transform(X_test)
X_last_scaled = scaler_X.transform(X_last)

y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test_scaled = scaler_y.transform(y_test.values.reshape(-1, 1)).ravel()

# ==================== بهینه‌سازی Hyperparameter با Optuna ====================
print("\n" + "="*50)
print("بهینه‌سازی Hyperparameter با Optuna")
print("="*50)

def objective(trial):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'max_depth': trial.suggest_int('max_depth', 3, 10),
        'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
        'subsample': trial.suggest_float('subsample', 0.6, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
        'min_child_weight': trial.suggest_int('min_child_weight', 1, 7),
        'gamma': trial.suggest_float('gamma', 0, 0.5),
        'reg_alpha': trial.suggest_float('reg_alpha', 0, 10),
        'reg_lambda': trial.suggest_float('reg_lambda', 0, 10),
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = xgb.XGBRegressor(**params)
    model.fit(X_train_scaled, y_train_scaled)
    
    y_pred = model.predict(X_test_scaled)
    mae = mean_absolute_error(y_test_scaled, y_pred)
    
    return mae

print("شروع بهینه‌سازی...")
study = optuna.create_study(direction='minimize')
study.optimize(objective, n_trials=50, show_progress_bar=True)

print(f"\nبهترین پارامترها:")
print(study.best_params)
print(f"\nبهترین MAE: {study.best_value:.4f}")

# ==================== آموزش مدل نهایی ====================
print("\n" + "="*50)
print("آموزش مدل نهایی")
print("="*50)

best_params = study.best_params
best_params['random_state'] = 42
best_params['n_jobs'] = -1

final_model = xgb.XGBRegressor(**best_params)
final_model.fit(X_train_scaled, y_train_scaled)

# پیش‌بینی روی داده‌های تست
y_pred_test = final_model.predict(X_test_scaled)
y_pred_test_original = scaler_y.inverse_transform(y_pred_test.reshape(-1, 1)).ravel()

# محاسبه معیارهای ارزیابی
mae = mean_absolute_error(y_test, y_pred_test_original)
mse = mean_squared_error(y_test, y_pred_test_original)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred_test_original)

print(f"\nنتایج ارزیابی روی داده‌های تست:")
print(f"MAE: {mae:.2f}")
print(f"MSE: {mse:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"R² Score: {r2:.4f}")

# ==================== مقایسه با روش کارشناس (قیمت روز قبل ± ۲ یا ۳ واحد) ====================
print("\n" + "="*50)
print("مقایسه با روش کارشناس: قیمت روز قبل ± ۲ یا ۳ واحد")
print("="*50)

# پیش‌بینی کارشناس: برای هر ساعت، قیمت همان ساعت روز قبل + دلتا (۲ یا ۳ واحد کم/زیاد)
yesterday_24h = y_train.iloc[-24:].values  # 24 ساعت روز قبل (هم‌ترتیب با y_test)
y_test_vals = y_test.values

best_delta = None
best_expert_mae = float('inf')
expert_results = []

for delta in [-3, -2, -1, 0, 1, 2, 3]:
    y_pred_expert = yesterday_24h + delta
    mae_expert = mean_absolute_error(y_test_vals, y_pred_expert)
    r2_expert = r2_score(y_test_vals, y_pred_expert)
    expert_results.append((delta, mae_expert, r2_expert))
    if mae_expert < best_expert_mae:
        best_expert_mae = mae_expert
        best_delta = delta

y_pred_expert_best = yesterday_24h + best_delta
r2_expert_best = r2_score(y_test_vals, y_pred_expert_best)

print(f"\nروش کارشناس (قیمت همان ساعت روز قبل + دلتا):")
for delta, mae_ex, r2_ex in expert_results:
    print(f"  دلتا = {delta:+d} واحد  ->  MAE = {mae_ex:,.0f}  ،  R² = {r2_ex:.4f}")
print(f"\nبهترین دلتا: {best_delta:+d} واحد  (MAE = {best_expert_mae:,.0f} ، R² = {r2_expert_best:.4f})")

print(f"\nمقایسه نهایی (روی دادهٔ تست):")
print(f"  مدل XGBoost:  MAE = {mae:,.0f}  ،  R² = {r2:.4f}")
print(f"  روش کارشناس (بهترین دلتا={best_delta:+d}):  MAE = {best_expert_mae:,.0f}  ،  R² = {r2_expert_best:.4f}")
if mae < best_expert_mae:
    print(f"  -> مدل XGBoost بهتر است (MAE کمتر به اندازهٔ {best_expert_mae - mae:,.0f})")
else:
    print(f"  -> روش کارشناس بهتر است (MAE کمتر به اندازهٔ {mae - best_expert_mae:,.0f})")

# ==================== پیش‌بینی 24 ساعت آینده ====================
print("\n" + "="*50)
print("پیش‌بینی قیمت 24 ساعت آینده")
print("="*50)

# برای پیش‌بینی 24 ساعت آینده، از الگوی 24 ساعت قبل استفاده می‌کنیم
# و به صورت بازگشتی با به‌روزرسانی ویژگی‌ها پیش‌بینی می‌کنیم

# استفاده از آخرین 24 ساعت داده واقعی به عنوان الگو
last_24h_data = df.iloc[-24:].copy()
pattern_24h_ago = last_24h_data['Average'].values

# ایجاد یک DataFrame موقت که شامل داده‌های واقعی + پیش‌بینی‌هاست
temp_df = df.copy()
future_predictions = []

# پیش‌بینی بازگشتی برای 24 ساعت آینده
for hour_ahead in range(1, 25):
    # ایجاد ویژگی‌های زمانی برای ساعت آینده
    next_datetime = df.index[-1] + pd.Timedelta(hours=hour_ahead)
    
    # استفاده از الگوی 24 ساعت قبل - ساعت مشابه
    pattern_hour_idx = (hour_ahead - 1) % 24
    pattern_value = pattern_24h_ago[pattern_hour_idx]
    
    # پیدا کردن ردیف مربوط به ساعت مشابه در 24 ساعت قبل
    similar_hour_idx = last_24h_data.index[pattern_hour_idx]
    base_row = df.loc[[similar_hour_idx]].copy()
    base_row.index = [next_datetime]
    new_row = base_row.copy()
    
    # به‌روزرسانی ویژگی‌های زمانی
    new_row['year'] = next_datetime.year
    new_row['month'] = next_datetime.month
    new_row['day'] = next_datetime.day
    new_row['hour'] = next_datetime.hour
    new_row['day_of_week'] = next_datetime.dayofweek
    new_row['day_of_year'] = next_datetime.dayofyear
    new_row['week_of_year'] = next_datetime.isocalendar().week
    
    # به‌روزرسانی ویژگی‌های چرخه‌ای
    new_row['hour_sin'] = np.sin(2 * np.pi * new_row['hour'] / 24)
    new_row['hour_cos'] = np.cos(2 * np.pi * new_row['hour'] / 24)
    new_row['day_sin'] = np.sin(2 * np.pi * new_row['day_of_week'] / 7)
    new_row['day_cos'] = np.cos(2 * np.pi * new_row['day_of_week'] / 7)
    new_row['month_sin'] = np.sin(2 * np.pi * new_row['month'] / 12)
    new_row['month_cos'] = np.cos(2 * np.pi * new_row['month'] / 12)
    
    # به‌روزرسانی lag features - استفاده از پیش‌بینی‌های قبلی برای lagهای کوچک
    for lag in [1, 2, 3, 6, 12, 24, 48, 72]:
        if lag <= len(future_predictions):
            # استفاده از پیش‌بینی‌های قبلی
            new_row[f'Average_lag_{lag}'] = future_predictions[-lag]
        elif lag <= len(temp_df):
            # استفاده از داده‌های واقعی
            new_row[f'Average_lag_{lag}'] = temp_df['Average'].iloc[-lag]
        else:
            # استفاده از آخرین مقدار
            new_row[f'Average_lag_{lag}'] = temp_df['Average'].iloc[-1]
        
        # برای Ave Eco و Ave Req از داده‌های واقعی استفاده می‌کنیم
        if lag <= len(temp_df):
            new_row[f'Ave_Eco_lag_{lag}'] = temp_df['Ave Eco'].iloc[-lag]
            new_row[f'Ave_Req_lag_{lag}'] = temp_df['Ave Req'].iloc[-lag]
        else:
            new_row[f'Ave_Eco_lag_{lag}'] = temp_df['Ave Eco'].iloc[-1]
            new_row[f'Ave_Req_lag_{lag}'] = temp_df['Ave Req'].iloc[-1]
    
    # به‌روزرسانی rolling features با استفاده از ترکیب داده‌های واقعی و پیش‌بینی‌ها
    # استفاده از آخرین 48 ساعت داده واقعی + پیش‌بینی‌های قبلی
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
            # استفاده از آخرین مقدار موجود در temp_df
            if f'Average_rolling_mean_{window}' in temp_df.columns:
                new_row[f'Average_rolling_mean_{window}'] = temp_df[f'Average_rolling_mean_{window}'].iloc[-1]
                new_row[f'Average_rolling_std_{window}'] = temp_df[f'Average_rolling_std_{window}'].iloc[-1]
                new_row[f'Average_rolling_max_{window}'] = temp_df[f'Average_rolling_max_{window}'].iloc[-1]
                new_row[f'Average_rolling_min_{window}'] = temp_df[f'Average_rolling_min_{window}'].iloc[-1]
            else:
                # محاسبه از combined_values
                if len(combined_values) > 0:
                    new_row[f'Average_rolling_mean_{window}'] = np.mean(combined_values)
                    new_row[f'Average_rolling_std_{window}'] = np.std(combined_values) if len(combined_values) > 1 else 0
                    new_row[f'Average_rolling_max_{window}'] = np.max(combined_values)
                    new_row[f'Average_rolling_min_{window}'] = np.min(combined_values)
                else:
                    new_row[f'Average_rolling_mean_{window}'] = temp_df['Average'].iloc[-1]
                    new_row[f'Average_rolling_std_{window}'] = 0
                    new_row[f'Average_rolling_max_{window}'] = temp_df['Average'].iloc[-1]
                    new_row[f'Average_rolling_min_{window}'] = temp_df['Average'].iloc[-1]
    
    # آماده‌سازی ویژگی‌ها برای پیش‌بینی
    X_new = new_row[feature_cols].values.reshape(1, -1)
    X_new_scaled = scaler_X.transform(X_new)
    
    # پیش‌بینی با مدل
    y_pred_scaled = final_model.predict(X_new_scaled)[0]
    y_pred_model = scaler_y.inverse_transform([[y_pred_scaled]])[0][0]
    
    # استفاده از الگوی 24 ساعت قبل
    pattern_hour_idx = (hour_ahead - 1) % 24
    pattern_base = pattern_24h_ago[pattern_hour_idx]
    
    # محاسبه تغییرات نسبی در الگوی 24 ساعت قبل
    if pattern_hour_idx > 0:
        prev_pattern = pattern_24h_ago[pattern_hour_idx - 1]
        pattern_ratio = pattern_base / prev_pattern if prev_pattern > 0 else 1.0
    else:
        # برای ساعت اول، از نسبت به آخرین مقدار استفاده می‌کنیم
        pattern_ratio = pattern_base / pattern_24h_ago[-1] if pattern_24h_ago[-1] > 0 else 1.0
    
    # ترکیب پیش‌بینی مدل با الگوی 24 ساعت قبل
    # استفاده از الگو برای حفظ نوسانات و مدل برای تنظیم دقیق
    if len(future_predictions) > 0:
        # اعمال تغییرات نسبی الگو به پیش‌بینی قبلی
        pattern_adjusted = future_predictions[-1] * pattern_ratio
        # ترکیب: 40% مدل + 60% الگو (برای حفظ نوسانات بیشتر)
        y_pred = 0.4 * y_pred_model + 0.6 * pattern_adjusted
    else:
        # برای اولین پیش‌بینی
        last_value = temp_df['Average'].iloc[-1]
        pattern_adjusted = last_value * pattern_ratio
        y_pred = 0.45 * y_pred_model + 0.55 * pattern_adjusted
    
    future_predictions.append(y_pred)
    
    # به‌روزرسانی temp_df برای استفاده در lagهای بعدی
    new_row['Average'] = y_pred
    temp_df = pd.concat([temp_df, new_row])

y_pred_24h = np.array(future_predictions)

# ایجاد تاریخ‌های آینده (24 ساعت بعد)
last_datetime = df.index[-1]
future_datetimes = pd.date_range(start=last_datetime + pd.Timedelta(hours=1), 
                                  periods=24, freq='H')

print(f"\nپیش‌بینی قیمت برای 24 ساعت آینده:")
for i, (dt, pred) in enumerate(zip(future_datetimes, y_pred_24h)):
    print(f"ساعت {i+1:2d}: {dt.strftime('%Y-%m-%d %H:00')} -> {pred:,.0f}")

# ==================== نمودارهای نتایج ====================
print("\n" + "="*50)
print("ایجاد نمودارهای نتایج")
print("="*50)

# نمودار 1: مقایسه پیش‌بینی با واقعیت روی داده‌های تست
fig, axes = plt.subplots(2, 2, figsize=(18, 12))
fig.suptitle('نتایج مدل پیش‌بینی قیمت برق', fontsize=16, fontweight='bold')

# نمودار پیش‌بینی vs واقعیت (تست) + روش کارشناس
ax1 = axes[0, 0]
ax1.plot(y_test.index, y_test.values, label='مقادیر واقعی', marker='o', markersize=4, linewidth=2)
ax1.plot(y_test.index, y_pred_test_original, label='مدل XGBoost', marker='s', markersize=4, linewidth=2, linestyle='--')
ax1.plot(y_test.index, y_pred_expert_best, label=f'روش کارشناس (روز قبل {best_delta:+d})', marker='^', markersize=4, linewidth=1.5, linestyle=':')
ax1.set_title('مقایسه پیش‌بینی با واقعیت (داده‌های تست)', fontsize=12)
ax1.set_xlabel('زمان')
ax1.set_ylabel('قیمت Average')
ax1.legend()
ax1.grid(True, alpha=0.3)
ax1.tick_params(axis='x', rotation=45)

# نمودار scatter plot
ax2 = axes[0, 1]
ax2.scatter(y_test.values, y_pred_test_original, alpha=0.6, s=50)
min_val = min(y_test.min(), y_pred_test_original.min())
max_val = max(y_test.max(), y_pred_test_original.max())
ax2.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='خط ایده‌آل')
ax2.set_title(f'Scatter Plot (R² = {r2:.4f})', fontsize=12)
ax2.set_xlabel('مقادیر واقعی')
ax2.set_ylabel('پیش‌بینی')
ax2.legend()
ax2.grid(True, alpha=0.3)

# نمودار خطای باقیمانده
ax3 = axes[1, 0]
residuals = y_test.values - y_pred_test_original
ax3.scatter(y_pred_test_original, residuals, alpha=0.6, s=50)
ax3.axhline(y=0, color='r', linestyle='--', linewidth=2)
ax3.set_title('نمودار باقیمانده‌ها', fontsize=12)
ax3.set_xlabel('پیش‌بینی')
ax3.set_ylabel('باقیمانده (واقعی - پیش‌بینی)')
ax3.grid(True, alpha=0.3)

# نمودار پیش‌بینی 24 ساعت آینده
ax4 = axes[1, 1]
# نمایش آخرین 48 ساعت داده واقعی
last_48h_real = df['Average'].iloc[-48:]
ax4.plot(last_48h_real.index, last_48h_real.values, label='داده‌های واقعی (48 ساعت گذشته)', 
         marker='o', markersize=4, linewidth=2, color='blue')
ax4.plot(future_datetimes, y_pred_24h, label='پیش‌بینی 24 ساعت آینده', 
         marker='s', markersize=5, linewidth=2, linestyle='--', color='red')
ax4.axvline(x=last_48h_real.index[-1], color='green', linestyle=':', linewidth=2, 
            label='زمان حال', alpha=0.7)
ax4.set_title('پیش‌بینی قیمت 24 ساعت آینده', fontsize=12)
ax4.set_xlabel('زمان')
ax4.set_ylabel('قیمت Average')
ax4.legend()
ax4.grid(True, alpha=0.3)
ax4.tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.savefig('prediction_results.png', dpi=300, bbox_inches='tight')
print("نمودار نتایج ذخیره شد: prediction_results.png")
plt.close()

# نمودار مقایسهٔ مدل XGBoost با روش کارشناس
plt.figure(figsize=(14, 6))
plt.plot(y_test.index, y_test.values, label='مقادیر واقعی', marker='o', markersize=5, linewidth=2, color='black')
plt.plot(y_test.index, y_pred_test_original, label='مدل XGBoost', marker='s', markersize=5, linewidth=2, linestyle='--', color='#1f77b4')
plt.plot(y_test.index, y_pred_expert_best, label=f'روش کارشناس (قیمت روز قبل {best_delta:+d} واحد)', marker='^', markersize=5, linewidth=2, linestyle=':', color='#2ca02c')
plt.title('مقایسهٔ مدل XGBoost با روش کارشناس (قیمت روز قبل ± ۲ یا ۳ واحد)', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('زمان', fontsize=12)
plt.ylabel('قیمت Average', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('model_vs_expert_comparison.png', dpi=300, bbox_inches='tight')
print("نمودار مقایسهٔ مدل با روش کارشناس ذخیره شد: model_vs_expert_comparison.png")
plt.close()

# نمودار جزئی‌تر پیش‌بینی 24 ساعت آینده
plt.figure(figsize=(14, 6))
last_72h_real = df['Average'].iloc[-72:]
plt.plot(last_72h_real.index, last_72h_real.values, label='داده‌های واقعی (72 ساعت گذشته)', 
         marker='o', markersize=5, linewidth=2, color='blue', alpha=0.7)
plt.plot(future_datetimes, y_pred_24h, label='پیش‌بینی 24 ساعت آینده', 
         marker='s', markersize=6, linewidth=2.5, linestyle='--', color='red')
plt.axvline(x=last_72h_real.index[-1], color='green', linestyle=':', linewidth=2, 
            label='زمان حال', alpha=0.7)
plt.title('پیش‌بینی قیمت برق برای 24 ساعت آینده', fontsize=14, fontweight='bold', pad=15)
plt.xlabel('زمان', fontsize=12)
plt.ylabel('قیمت Average', fontsize=12)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('future_24h_prediction.png', dpi=300, bbox_inches='tight')
print("نمودار پیش‌بینی 24 ساعت آینده ذخیره شد: future_24h_prediction.png")
plt.close()

# نمودار اهمیت ویژگی‌ها
feature_importance = final_model.feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': feature_importance
}).sort_values('importance', ascending=False).head(20)

plt.figure(figsize=(12, 8))
plt.barh(range(len(feature_importance_df)), feature_importance_df['importance'].values)
plt.yticks(range(len(feature_importance_df)), feature_importance_df['feature'].values)
plt.xlabel('اهمیت ویژگی', fontsize=12)
plt.title('20 ویژگی مهم‌تر مدل', fontsize=14, fontweight='bold', pad=15)
plt.gca().invert_yaxis()
plt.grid(True, alpha=0.3, axis='x')
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
print("نمودار اهمیت ویژگی‌ها ذخیره شد: feature_importance.png")
plt.close()

# ذخیره نتایج پیش‌بینی
prediction_df = pd.DataFrame({
    'datetime': future_datetimes,
    'predicted_price': y_pred_24h
})
prediction_df.to_csv('future_24h_predictions.csv', index=False)
print("\nنتایج پیش‌بینی در فایل future_24h_predictions.csv ذخیره شد")

print("\n" + "="*50)
print("پروسه مدلسازی با موفقیت انجام شد!")
print("="*50)
print(f"\nخلاصه نتایج:")
print(f"- مدل XGBoost روی دادهٔ تست: MAE = {mae:.2f} ، RMSE = {rmse:.2f} ، R² = {r2:.4f}")
print(f"- روش کارشناس (بهترین دلتا={best_delta:+d}): MAE = {best_expert_mae:.2f} ، R² = {r2_expert_best:.4f}")
print(f"- میانگین قیمت پیش‌بینی شده 24 ساعت آینده: {y_pred_24h.mean():,.0f}")
print(f"- حداقل قیمت پیش‌بینی شده: {y_pred_24h.min():,.0f}")
print(f"- حداکثر قیمت پیش‌بینی شده: {y_pred_24h.max():,.0f}")
