import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt
from ta.trend import SMAIndicator, MACD
from ta.momentum import RSIIndicator
from ta.volatility import BollingerBands
from xgboost import XGBRegressor

# Data with indicators
def get_historical_data_with_indicators(ticker, start_date='2013-01-01', end_date='2023-12-31'):
    stock = yf.download(ticker, start=start_date, end=end_date)
    print(stock)
    print(stock.head())
    if stock.empty:
        raise ValueError(f"No data found for {ticker}")
    
    #close_series = stock['Close']  # 1D pandas Series
    close_series = pd.Series(stock['Close'])
    if not isinstance(close_series, pd.Series):
        raise ValueError("close_series is not a pandas Series")
    
    stock['SMA_20'] = SMAIndicator(close_series, window=20).sma_indicator()
    stock['SMA_50'] = SMAIndicator(close_series, window=50).sma_indicator()
    stock['RSI'] = RSIIndicator(close_series, window=14).rsi()
    macd = MACD(close_series)
    stock['MACD'] = macd.macd()
    stock['MACD_Signal'] = macd.macd_signal()
    bb = BollingerBands(close_series)
    stock['BB_High'] = bb.bollinger_hband()
    stock['BB_Low'] = bb.bollinger_lband()
    
    stock = stock.dropna()
    features = stock[['Close', 'SMA_20', 'SMA_50', 'RSI', 'MACD', 'MACD_Signal', 'BB_High', 'BB_Low']]
    return features.values, stock.index

# Preprocessing
scaler = MinMaxScaler()
seq_length = 60

def create_sequences(data, seq_length):
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length, 0])
    return np.array(X), np.array(y)

# Evaluation function
def evaluate_predictions(y_true, y_pred, label='Model'):
    mse = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100
    direction = np.mean(np.sign(np.diff(y_true)) == np.sign(np.diff(y_pred))) * 100
    print(f"{label} - MSE: {mse:.4f}, RMSE: {rmse:.2f}, MAE: {mae:.2f}, MAPE: {mape:.2f}%, Direction: {direction:.2f}%")

# LSTM Model
model = Sequential()
model.add(LSTM(64, return_sequences=True, input_shape=(seq_length, 8)))
model.add(Dropout(0.2))
model.add(LSTM(64))
model.add(Dropout(0.2))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
model.compile(optimizer='adam', loss='mse')
early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

# Main function
def train_and_predict(ticker, start_date='2013-01-01', end_date='2023-12-31'):
    features, dates = get_historical_data_with_indicators(ticker, start_date, end_date)
    features_scaled = scaler.fit_transform(features)
    X, y = create_sequences(features_scaled, seq_length)
    
    train_size = int(len(X) * 0.7)
    val_size = int(len(X) * 0.15)
    X_train, X_val, X_test = X[:train_size], X[train_size:train_size + val_size], X[train_size + val_size:]
    y_train, y_val, y_test = y[:train_size], y[train_size:train_size + val_size], y[train_size + val_size:]
    
    # Train LSTM
    history = model.fit(X_train, y_train, epochs=100, batch_size=32, 
                        validation_data=(X_val, y_val), callbacks=[early_stopping], verbose=1)
    
    # LSTM Predictions
    predictions_scaled = model.predict(X_test)
    predictions = scaler.inverse_transform(
        np.concatenate([predictions_scaled, np.zeros((len(predictions_scaled), 7))], axis=1)
    )[:, 0]
    y_test_scaled = np.concatenate([y_test.reshape(-1, 1), np.zeros((len(y_test), 7))], axis=1)
    y_test_original = scaler.inverse_transform(y_test_scaled)[:, 0]
    
    # Naive Baseline
    naive_predictions = y_test_original[:-1]
    naive_actual = y_test_original[1:]
    
    # XGBoost Verifier
    X_train_flat = X_train.reshape((X_train.shape[0], -1))
    X_test_flat = X_test.reshape((X_test.shape[0], -1))
    xgb_model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=5)
    xgb_model.fit(X_train_flat, y_train)
    xgb_preds_scaled = xgb_model.predict(X_test_flat)
    xgb_preds = scaler.inverse_transform(
        np.concatenate([xgb_preds_scaled.reshape(-1, 1), np.zeros((len(xgb_preds_scaled), 7))], axis=1)
    )[:, 0]
    
    # Evaluate all
    evaluate_predictions(y_test_original, predictions, "LSTM")
    evaluate_predictions(naive_actual, naive_predictions, "Naive")
    evaluate_predictions(y_test_original, xgb_preds, "XGBoost")
    agreement = np.mean(np.sign(np.diff(predictions)) == np.sign(np.diff(xgb_preds))) * 100
    print(f"LSTM vs XGBoost Agreement: {agreement:.2f}%")
    
    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(y_test_original, label='Actual Price')
    plt.plot(predictions, label='LSTM Predicted')
    plt.plot(xgb_preds, label='XGBoost Predicted')
    plt.title(f'{ticker} Prediction Comparison')
    plt.legend()
    plt.show()
    
    # Next day prediction (LSTM)
    last_sequence = features_scaled[-seq_length:].reshape((1, seq_length, 8))
    next_price = scaler.inverse_transform(
        np.concatenate([model.predict(last_sequence), np.zeros((1, 7))], axis=1)
    )[0, 0]
    print(f"LSTM Predicted next day price for {ticker}: ${next_price:.2f}")

if __name__ == "__main__":
    train_and_predict('AAPL')
