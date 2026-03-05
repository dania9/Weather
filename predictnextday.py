import pandas as pd
import numpy as np
from keras.models import load_model
import joblib
from datetime import datetime, timedelta
from meteostat import Hourly

file_path = "daily_averages.csv"
daily_avg = pd.read_csv(file_path)


df_numeric = daily_avg.select_dtypes(include=np.number)
data_np = df_numeric.to_numpy().astype('float32')


model = load_model("rnn_model.keras")


scaler = joblib.load("robust_scaler.pkl")


seq_length = 7
last_sequence = data_np[-seq_length:]
last_sequence = last_sequence.reshape(1, seq_length, data_np.shape[1])


predicted_temp_scaled = model.predict(last_sequence)


temp_index = df_numeric.columns.get_loc("temp")
temp_median = scaler.center_[temp_index]
temp_iqr = scaler.scale_[temp_index]

predicted_temp = predicted_temp_scaled[0][0] * temp_iqr + temp_median
print("Predicted temperature for next day:", predicted_temp)


last_date_used = pd.to_datetime(daily_avg["date"].iloc[-1])
predicted_date = last_date_used + timedelta(days=1)
print("Prediction is for:", predicted_date.strftime("%Y-%m-%d"))


station_id = '15120'
start = predicted_date
end = predicted_date + timedelta(days=1)
actual_data = Hourly(station_id, start, end).fetch()

if "temp" in actual_data.columns and not actual_data["temp"].isnull().all():
    actual_avg_temp = actual_data["temp"].mean()
    print(f"Actual average temperature: {actual_avg_temp:.2f}°C")
    print(f"Absolute error: {abs(actual_avg_temp - predicted_temp):.2f}°C")
else:
    print("No actual temperature data available for this date.")