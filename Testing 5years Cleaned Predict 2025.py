import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
import matplotlib.dates as mdates

# Load and prepare data
df = pd.read_csv('Cleaned dataset 1Jan2019-31Dec2024.csv')
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.sort_values(by='Date')
df['Year'] = df['Date'].dt.year

# Prepare data for Prophet
df_prophet = df[['Date', 'Price']].rename(columns={'Date':'ds', 'Price':'y'})

# Initialize and fit Prophet model
m = Prophet(daily_seasonality=True)
m.fit(df_prophet)

# Forecast into 2025 (next 365 days from end of 2024)
future = m.make_future_dataframe(periods=365)
forecast = m.predict(future)

# Plot 2025 forecast with confidence interval
df_2025_forecast = forecast[forecast['ds'].dt.year == 2025]

plt.figure(figsize=(12, 6))
plt.plot(df_2025_forecast['ds'], df_2025_forecast['yhat'], color='blue', label='Forecast Price')
plt.fill_between(df_2025_forecast['ds'], df_2025_forecast['yhat_lower'], df_2025_forecast['yhat_upper'], 
                 color='lightblue', alpha=0.5, label='Confidence Interval')

# Format x-axis by month
plt.gca().xaxis.set_major_locator(mdates.MonthLocator())
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b'))

plt.title('DBS Closing Price Forecast for 2025')
plt.xlabel('Month')
plt.ylabel('Price (SGD)')
plt.grid(True)
plt.legend()
plt.tight_layout()
plt.show()
