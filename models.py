import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from meteostat import Hourly
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
import joblib
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense, Dropout
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping
from keras_tuner.tuners import RandomSearch


df = pd.read_csv("daily_averages.csv")

numeric_cols = df.select_dtypes(include=np.number).columns
df_numeric = df[numeric_cols]

X = df_numeric.drop(columns=['temp'])
y = df_numeric['temp']


def create_sequences(data, target_col, seq_length=7):
    X_seq, y_seq = [], []
    for i in range(len(data) - seq_length):
        X_seq.append(data[i:i+seq_length])
        y_seq.append(data[i + seq_length, target_col])
    return np.array(X_seq), np.array(y_seq)

data_np = df_numeric.to_numpy().astype('float32')
X_seq, y_seq = create_sequences(data_np, target_col=list(df_numeric.columns).index('temp'))

split = int(0.8 * len(X_seq))
X_train, X_test = X_seq[:split], X_seq[split:]
y_train, y_test = y_seq[:split], y_seq[split:]

def build_model(hp):
    model = Sequential()
    model.add(LSTM(
        units=hp.Int('lstm_units', 32, 128, 32),
        activation='tanh',
        return_sequences=False,
        input_shape=(X_train.shape[1], X_train.shape[2])
    ))
    model.add(Dropout(hp.Float('dropout_rate', 0.0, 0.5, 0.1)))
    model.add(Dense(hp.Int('dense_units', 16, 64, 16), activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer=Adam(hp.Float('lr', 1e-4, 1e-2, sampling='log')), loss='mse')
    return model


tuner = RandomSearch(build_model, objective='val_loss', max_trials=10, executions_per_trial=1,
                     directory='tuning_results', project_name='weather_lstm_tuning')
early_stop = EarlyStopping(patience=5, restore_best_weights=True)

tuner.search(X_train, y_train, validation_data=(X_test, y_test),
             epochs=20, callbacks=[early_stop], batch_size=32)

best_model = tuner.get_best_models(num_models=1)[0]
best_model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=10,
               batch_size=32, callbacks=[early_stop])


best_model.save("rnn_model.keras")
print("RNN model saved as rnn_model.keras")

X_train_mlp, X_test_mlp, y_train_mlp, y_test_mlp = train_test_split(X, y, test_size=0.2, random_state=42)
mlp_model = MLPRegressor(hidden_layer_sizes=(64, 32), activation='relu', max_iter=500)
mlp_model.fit(X_train_mlp, y_train_mlp)
print("MLP Train Score:", mlp_model.score(X_train_mlp, y_train_mlp))
print("MLP Test Score:", mlp_model.score(X_test_mlp, y_test_mlp))