import streamlit as st
import pandas as pd
import numpy as np
import joblib
from datetime import timedelta
from meteostat import Hourly
from keras.models import load_model


st.set_page_config(page_title="Weather Prediction", page_icon="☀️")


@st.cache_data
def load_model_and_scaler():
    model = load_model("rnn_model.keras")
    scaler = joblib.load("robust_scaler.pkl")
    return model, scaler


@st.cache_data
def load_data():
    daily_avg = pd.read_csv("daily_averages.csv")
    df = daily_avg.select_dtypes(include=['number']).copy()
    df = df.astype('float32')
    return daily_avg, df


def predict_for_date(model, scaler, df, daily_avg, target_date):
    seq_length = 7
    data_seq = df.to_numpy()[-seq_length:].copy()
    temp_index = df.columns.get_loc("temp")
    predicted_temp = None

    last_date = pd.to_datetime(daily_avg['date'].iloc[-1])
    days_to_predict = (target_date - last_date).days

    if days_to_predict < 0:
        st.error("Selected date is before the last available data.")
        return None, None, None


    for _ in range(days_to_predict + 1):
        seq_input = data_seq[-seq_length:].reshape(1, seq_length, df.shape[1])
        pred_scaled = model.predict(seq_input)
        predicted_temp = pred_scaled[0][0] * scaler.scale_[temp_index] + scaler.center_[temp_index]


        next_day = data_seq[-1].copy()
        next_day[temp_index] = predicted_temp
        data_seq = np.vstack([data_seq, next_day])


    station_id = '15120'
    start = target_date
    end = target_date + timedelta(days=1)
    actual_data = Hourly(station_id, start, end).fetch()
    actual_temp = actual_data["temp"].mean() if not actual_data.empty else None

    return predicted_temp, target_date, actual_temp



st.title("🌡️ Weather Prediction Interface")
st.write("Predict temperature for a selected date using the LSTM model.")


target_date = st.date_input(
    "Select date to predict (up to 2025-03-14)",
    value=pd.to_datetime("2025-01-01"),
    min_value=pd.to_datetime("1936-01-01"),
    max_value=pd.to_datetime("2025-03-14")
)

if st.button("Predict Temperature for Selected Date"):
    with st.spinner("Loading model and data..."):
        model, scaler = load_model_and_scaler()
        daily_avg, df = load_data()

    with st.spinner("Predicting..."):
        predicted_temp, pred_date, actual_temp = predict_for_date(
            model, scaler, df, daily_avg, pd.to_datetime(target_date)
        )

    if predicted_temp is not None:
        st.success(f"✅ Prediction complete for {pred_date.strftime('%Y-%m-%d')}")
        st.write(f"**Predicted temperature:** {predicted_temp:.2f} °C")
        if actual_temp is not None:
            st.write(f"**Actual average temperature:** {actual_temp:.2f} °C")
            st.write(f"**Absolute error:** {abs(actual_temp - predicted_temp):.2f} °C")
        else:
            st.warning("No actual temperature available yet for this date.")