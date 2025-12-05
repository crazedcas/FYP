import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import MinMaxScaler
import keras
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

tf.random.set_seed(99)

# ===============================
# 1️⃣ Load and clean dataset
# ===============================
dataFrame = pd.read_csv('Cleaned dataset 1Jan2019-31Dec2024.csv')
dataFrame['Date'] = pd.to_datetime(dataFrame['Date'], dayfirst=True)
dataFrame = dataFrame.sort_values(by='Date')

# Only Open and Price for LSTM
numeric_cols = ['Open', 'Price']
dataFrame_numeric = dataFrame[numeric_cols]

# Handle missing values
imputer = SimpleImputer()
dataFrame_numeric = pd.DataFrame(imputer.fit_transform(dataFrame_numeric), columns=numeric_cols)

# ===============================
# 2️⃣ Feature scaling
# ===============================
scaler = MinMaxScaler(feature_range=(0, 1))
df_scaled = pd.DataFrame(scaler.fit_transform(dataFrame_numeric), columns=numeric_cols)
df_scaled = df_scaled.astype(float)

# Save scaler for inverse transform
target_scaler = scaler

# ===============================
# 3️⃣ Prepare supervised sequences
# ===============================
def singleStepSampler(df, window):
    xRes, yRes = [], []
    for i in range(len(df) - window):
        xRes.append(df.iloc[i:i+window].values)
        yRes.append(df.iloc[i + window].values)
    return np.array(xRes), np.array(yRes)

WINDOW = 20
SPLIT = 0.85
xVal, yVal = singleStepSampler(df_scaled, WINDOW)

X_train, y_train = xVal[:int(SPLIT*len(xVal))], yVal[:int(SPLIT*len(yVal))]
X_test, y_test = xVal[int(SPLIT*len(xVal)):], yVal[int(SPLIT*len(yVal)):]

# ===============================
# 4️⃣ Build LSTM model
# ===============================
model = keras.Sequential([
    keras.layers.LSTM(200, input_shape=(WINDOW, 2)),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(2, activation='linear')
])

model.compile(loss='MeanSquaredError', metrics=['MAE'], optimizer='Adam')
model.summary()

# Train the model
history = model.fit(X_train, y_train, epochs=20, verbose=1)

# ===============================
# 5️⃣ Forecast on test set
# ===============================
predicted_values = model.predict(X_test)

# Inverse scale
predicted_values_inv = target_scaler.inverse_transform(predicted_values)
y_test_inv = target_scaler.inverse_transform(y_test)

d = pd.DataFrame({
    'Predicted_Open': predicted_values_inv[:, 0],
    'Predicted_Price': predicted_values_inv[:, 1],
    'Actual_Open': y_test_inv[:, 0],
    'Actual_Price': y_test_inv[:, 1],
}, index=dataFrame['Date'].iloc[-len(y_test):])

# ===============================
# 6️⃣ Predict future 2025
# ===============================
FUTURE_DAYS = 260  # number of trading days to predict

# Start with last WINDOW days
future_input = df_scaled[-WINDOW:].values.reshape(1, WINDOW, 2)
future_predictions = []

for _ in range(FUTURE_DAYS):
    next_pred = model.predict(future_input, verbose=0)[0]
    future_predictions.append(next_pred)
    
    # Slide window
    next_input = np.vstack([future_input[0,1:,:], next_pred])
    future_input = next_input.reshape(1, WINDOW, 2)

# Convert to DataFrame and inverse scale
future_predictions = np.array(future_predictions)
future_dates = pd.date_range(start=dataFrame['Date'].iloc[-1] + pd.Timedelta(days=1),
                             periods=FUTURE_DAYS, freq='B')
future_df = pd.DataFrame(future_predictions, columns=['Predicted_Open', 'Predicted_Price'], index=future_dates)
future_df[['Predicted_Open', 'Predicted_Price']] = target_scaler.inverse_transform(future_df)

# ===============================
# 7️⃣ Plot historical + forecast
# ===============================
plt.figure(figsize=(14,6))

# Last 60 days actual
plt.plot(dataFrame['Date'].iloc[-60:], dataFrame['Price'].iloc[-60:], label='Actual Price (last 60 days)', color='blue')

# Test predictions
plt.plot(d.index, d['Predicted_Price'], label='Test Set Prediction', color='red', linestyle='--')

# Future forecast
plt.plot(future_df.index, future_df['Predicted_Price'], label='Forecast 2025', color='orange', linestyle='--')

plt.title('DBS Stock Forecast (LSTM, 2025)')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


