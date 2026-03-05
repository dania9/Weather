# gradio_interface.py
import pandas as pd
import joblib
import gradio as gr
from datetime import timedelta, datetime
from keras.models import load_model



def load_model_and_scaler():
    model = load_model("rnn_model.keras")  # modelul LSTM salvat
    scaler = joblib.load("robust_scaler.pkl")
    return model, scaler


def load_data():
    daily_avg = pd.read_csv("daily_averages.csv")
    daily_avg['date'] = pd.to_datetime(daily_avg['date'])
    daily_avg = daily_avg[daily_avg['date'] <= pd.to_datetime("2025-12-25")]
    df = daily_avg.drop(columns=['date'], errors='ignore')
    df = df.astype('float32')
    return daily_avg, df

def predict_next_day(model, scaler, daily_avg, df):
    data = df.to_numpy()
    last_sequence = data[-7:].reshape(1, 7, data.shape[1])  # ultimele 7 zile
    predicted_scaled = model.predict(last_sequence)
    temp_index = df.columns.get_loc("temp")
    predicted_temp = predicted_scaled[0][0] * scaler.scale_[temp_index] + scaler.center_[temp_index]


    last_date = daily_avg['date'].iloc[-1]
    predicted_date = last_date + timedelta(days=1)
    return f"{predicted_temp:.2f} °C", predicted_date.strftime("%Y-%m-%d")


def run_gradio():
    model, scaler = load_model_and_scaler()
    daily_avg, df = load_data()

    with gr.Blocks() as demo:
        gr.Markdown("## 🌡️ Weather Prediction - Next Day Temperature")
        pred_button = gr.Button("Predict Next Day")
        output_temp = gr.Textbox(label="Predicted Temperature")
        output_date = gr.Textbox(label="Prediction Date")

        def on_predict():
            temp, date = predict_next_day(model, scaler, daily_avg, df)
            return temp, date

        pred_button.click(on_predict, inputs=[], outputs=[output_temp, output_date])

    demo.launch()