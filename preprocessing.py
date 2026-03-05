import os
import pandas as pd
import numpy as np
from datetime import datetime
from meteostat import Hourly
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LinearRegression
from sklearn.decomposition import PCA
import joblib
import warnings
warnings.filterwarnings("ignore")


station_id = '15120'
csv_file = 'cluj_hourly_data.csv'

if os.path.exists(csv_file):
    print(f"Loading existing CSV: {csv_file}")
    data = pd.read_csv(csv_file, parse_dates=['time'])
else:
    print(f"Fetching data from Meteostat and saving to {csv_file} ...")
    start = datetime(1936, 1, 1)
    end = datetime(2025, 3, 1)
    data = Hourly(station_id, start, end).fetch()
    data.to_csv(csv_file)


cols_median = ['temp', 'dwpt', 'rhum', 'wdir', 'wspd', 'pres']
for col in cols_median:
    data[col].fillna(data[col].median(), inplace=True)

cols_zero = ['prcp', 'snow', 'wpgt', 'tsun']
for col in cols_zero:
    data[col].fillna(0, inplace=True)

if 'coco' in data.columns:
    data['coco'].fillna(data['coco'].mode()[0], inplace=True)

data.to_csv('cluj_hourly_data_cleaned_basic.csv', index=False)


def predict_missing_values_lr(df, target_col):
    df_copy = df.copy()
    df_known = df_copy[df_copy[target_col].notnull()]
    df_missing = df_copy[df_copy[target_col].isnull()]
    if df_missing.empty:
        return df_copy

    features = ['temp', 'dwpt', 'rhum', 'wdir', 'wspd', 'pres']
    features.remove(target_col)
    df_known = df_known.dropna(subset=features)

    X_train = df_known[features]
    y_train = df_known[target_col]
    X_missing = df_missing[features]

    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_missing)

    df_copy.loc[df_copy[target_col].isnull(), target_col] = y_pred
    return df_copy

data_copy = data.copy()
cols_predict = ['temp', 'dwpt', 'rhum', 'wdir', 'wspd', 'pres']
for col in cols_predict:
    data_copy = predict_missing_values_lr(data_copy, col)

data_copy.to_csv('cluj_hourly_data_cleaned_with_ai.csv', index=False)


df_no_outliers = data_copy.copy()
cols_outliers = ['prcp', 'snow', 'wspd', 'wpgt', 'tsun']
for col in cols_outliers:
    df_no_outliers[col] = np.log1p(df_no_outliers[col])


time_col = df_no_outliers['time']
df_numeric = df_no_outliers.drop(columns=['time', 'coco'], errors='ignore')

scaler = RobustScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df_numeric), columns=df_numeric.columns)
df_scaled['time'] = time_col
joblib.dump(scaler, 'robust_scaler.pkl')

df_scaled.to_csv('cluj_hourly_data_scaled.csv', index=False)


df_scaled['date'] = pd.to_datetime(df_scaled['time']).dt.date
daily_avg = df_scaled.groupby('date').mean().reset_index()
daily_avg.to_csv('daily_averages.csv', index=False)

df_pca_input = df_scaled.drop(columns=['time', 'date'])
pca = PCA(n_components=0.95)
X_pca = pca.fit_transform(df_pca_input)
df_extracted = pd.DataFrame(X_pca)
df_extracted.to_csv('cluj_hourly_data_extracted.csv', index=False)

print("Preprocessing finished. CSV files created:")
print("- cluj_hourly_data_cleaned_basic.csv")
print("- cluj_hourly_data_cleaned_with_ai.csv")
print("- cluj_hourly_data_scaled.csv")
print("- daily_averages.csv")
print("- cluj_hourly_data_extracted.csv")