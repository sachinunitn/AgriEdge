import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

def train_lstm(data_path="/content/AgriEdge/data/fused_iot_weather.csv", save_path="/content/AgriEdge/models/agriedge_lstm.h5"):
    df = pd.read_csv(data_path).fillna(method="ffill")
    features = ["water_tds","solar_panel_battery_voltage","soil_ph","environment_light_intensity","environment_temperature","tavg","tmin","tmax","prcp","wspd","pres"]
    target = "soil_moisture"

    X = df[features].values
    y = df[target].values

    # Create rolling window samples
    seq_len = 10
    X_seq, y_seq = [], []
    for i in range(len(X) - seq_len):
        X_seq.append(X[i:i+seq_len])
        y_seq.append(y[i+seq_len])
    X_seq, y_seq = np.array(X_seq), np.array(y_seq)

    X_train, X_test, y_train, y_test = train_test_split(X_seq, y_seq, test_size=0.2, random_state=42)

    model = Sequential([
        LSTM(64, input_shape=(X_seq.shape[1], X_seq.shape[2])),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    model.compile(optimizer='adam', loss='mse', metrics=['mae'])
    model.fit(X_train, y_train, epochs=50, batch_size=8, validation_data=(X_test, y_test), verbose=1)

    model.save(save_path)
    print(f"✅ Model trained and saved at {save_path}")

if __name__ == "__main__":
    train_lstm()
