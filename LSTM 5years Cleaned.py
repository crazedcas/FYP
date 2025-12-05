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

# Keep only numeric columns for LSTM
numeric_cols = ['Open', 'Price', 'High', 'Low', 'vol_digits', 'vol_multiplier', 'vol_clean']
dataFrame_numeric = dataFrame[numeric_cols]

# Handle missing values
imputer = SimpleImputer()
dataFrame_numeric = pd.DataFrame(imputer.fit_transform(dataFrame_numeric), columns=numeric_cols)

# ===============================
# 2️⃣ Feature scaling
# ===============================
scaler = MinMaxScaler(feature_range=(0, 1))
df_scaled = pd.DataFrame(scaler.fit_transform(dataFrame_numeric), columns=numeric_cols)

# Scale target columns separately
target_scaler = MinMaxScaler(feature_range=(0, 1))
df_scaled[['Open', 'Price']] = target_scaler.fit_transform(dataFrame_numeric[['Open', 'Price']])
df_scaled = df_scaled.astype(float)

# ===============================
# 3️⃣ Prepare supervised sequences
# ===============================
def singleStepSampler(df, window):
    xRes, yRes = [], []
    for i in range(len(df) - window):
        xRes.append(df.iloc[i:i+window].values)
        yRes.append(df[['Open', 'Price']].iloc[i + window].values)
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
    keras.layers.LSTM(200, input_shape=(X_train.shape[1], X_train.shape[2])),
    keras.layers.Dropout(0.2),
    keras.layers.Dense(2, activation='linear')
])

model.compile(loss='MeanSquaredError', metrics=['MAE'], optimizer='Adam')
model.summary()

# Train the model
history = model.fit(X_train, y_train, epochs=20, verbose=1)

# ===============================
# 5️⃣ Forecasting
# ===============================
predicted_values = model.predict(X_test)

d = pd.DataFrame({
    'Predicted_Open': predicted_values[:, 0],
    'Predicted_Price': predicted_values[:, 1],
    'Actual_Open': y_test[:, 0],
    'Actual_Price': y_test[:, 1],
})

# Assign correct date index
d.index = dataFrame['Date'].iloc[-len(y_test):]

# ===============================
# 6️⃣ Plot actual vs predicted
# ===============================
fig, ax = plt.subplots(figsize=(12, 6))
highlight_start = int(len(d)*0.9)
highlight_end = len(d)-1

plt.plot(d.index, d['Actual_Price'], label='Actual Price', color='blue')
plt.plot(d.index, d['Predicted_Price'], label='Predicted Price', color='red', linestyle='--')

# Highlight forecast portion
plt.axvspan(d.index[highlight_start], d.index[highlight_end], facecolor='lightgreen', alpha=0.5, label='Forecast')

plt.title('DBS Stock Forecast (LSTM Model)')
plt.xlabel('Date')
plt.ylabel('Normalized Price')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# ===============================
# 7️⃣ Evaluation
# ===============================
def eval(model_name):
    target = model_name.split('_')[1]
    return {
        'MSE': mean_squared_error(d[f'Actual_{target}'], d[model_name]),
        'MAE': mean_absolute_error(d[f'Actual_{target}'], d[model_name]),
        'R2': r2_score(d[f'Actual_{target}'], d[model_name])
    }

result = {m: eval(m) for m in ['Predicted_Open', 'Predicted_Price']}
print(result)

# ===============================
# 7️⃣ Evaluation & interpretation
# ===============================
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

results = {}
for col in ['Open', 'Price']:
    pred = d[f'Predicted_{col}']
    actual = d[f'Actual_{col}']
    results[f'Predicted_{col}'] = {
        'MSE': mean_squared_error(actual, pred),
        'MAE': mean_absolute_error(actual, pred),
        'R2': r2_score(actual, pred)
    }

def interpret_results(eval_dict):
    for model, metrics in eval_dict.items():
        target = model.split('_')[1]
        mse = metrics['MSE']
        mae = metrics['MAE']
        r2 = metrics['R2']
        
        print(f"--- {target} Prediction ---")
        print(f"MSE: {mse:.6f} -> {'very small' if mse < 0.001 else 'moderate'} error")
        print(f"MAE: {mae:.4f} -> {'small difference' if mae < 0.05 else 'moderate difference'} on normalized scale")
        
        if r2 > 0.95:
            r2_desc = "excellent"
        elif r2 > 0.9:
            r2_desc = "very good"
        elif r2 > 0.8:
            r2_desc = "good"
        else:
            r2_desc = "poor"
        
        print(f"R2: {r2:.3f} -> model performance is {r2_desc}, captures {r2*100:.1f}% of variance")
        print()

# Run interpretation
interpret_results(results)

