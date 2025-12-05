import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

df = pd.read_csv('Cleaned dataset 1Jan2019-31Dec2024.csv')
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.sort_values(by='Date')
df['Year'] = df['Date'].dt.year

events = [
    {'date': '2019-03-01', 'label': '2019 H1 – US–China trade tensions\nDBS dipped on slowdown fears', 'year': 2019},
    {'date': '2019-08-15', 'label': 'Aug 2019 – Yield curve inversion\nRecession worries hit banks', 'year': 2019},
    {'date': '2019-12-13', 'label': 'Dec 2019 – US–China Phase-1 deal\nRelief rally', 'year': 2019},
    {'date': '2020-01-20', 'label': 'Jan 2020 – COVID-19 emerges in China\nMarket downturn begins', 'year': 2020},
    {'date': '2020-03-15', 'label': 'Mar 2020 – Global COVID crash\nDBS plunged', 'year': 2020},
    {'date': '2020-05-01', 'label': 'May 2020 – SG Circuit Breaker\nDividend guidance hit banks', 'year': 2020},
    {'date': '2020-08-06', 'label': 'Aug 2020 – Strong 1H results\nDBS recovers mildly', 'year': 2020},
    {'date': '2020-12-01', 'label': 'Dec 2020 – Vaccine optimism\nRebound rally', 'year': 2020},
    {'date': '2021-02-20', 'label': 'Feb–Mar 2021 – Global recovery\nHigher yields lift DBS', 'year': 2021},
    {'date': '2021-05-15', 'label': 'May 2021 – COVID resurgence in Asia\nShort-term dip', 'year': 2021},
    {'date': '2021-11-24', 'label': 'Nov 2021 – DBS outage (24–26 Nov)\nService failure & MAS action', 'year': 2021},
    {'date': '2022-02-24', 'label': 'Feb–Mar 2022 – Russia–Ukraine war\nMarket volatility', 'year': 2022},
    {'date': '2022-06-15', 'label': 'Mar–Dec 2022 – Fed rate hikes\nBoosted DBS profits', 'year': 2022},
    {'date': '2022-10-01', 'label': 'Oct–Dec 2022 – Recession fears\nBank stocks correct', 'year': 2022},
    {'date': '2023-03-10', 'label': 'Mar 2023 – SVB & Credit Suisse crises\nVolatility but inflows to DBS', 'year': 2023},
    {'date': '2023-05-05', 'label': 'May–Aug 2023 – Record profits\nDBS hits highs', 'year': 2023},
    {'date': '2023-10-10', 'label': 'Oct 2023 – Israel–Hamas conflict\nMild correction', 'year': 2023},
    {'date': '2023-12-10', 'label': 'Dec 2023 – Fed pause hopes\nBoost to DBS', 'year': 2023},
    {'date': '2024-01-15', 'label': 'Jan–Feb 2024 – China slowdown fears\nRegional drag', 'year': 2024},
    {'date': '2024-03-20', 'label': 'Mar 2024 – MAS stability update\nSteady outlook', 'year': 2024},
    {'date': '2024-05-03', 'label': 'Apr–May 2024 – Record Q1 profits\nStock rose', 'year': 2024},
    {'date': '2024-07-15', 'label': 'Jul 2024 – SG inflation cools\nRate-cut expectations', 'year': 2024},
    {'date': '2024-11-01', 'label': 'Oct–Dec 2024 – Global growth worries\nDBS trades sideways', 'year': 2024},
]

for e in events:
    e['date'] = pd.to_datetime(e['date'])

years = df['Year'].unique()

for year in years:
    df_year = df[df['Year'] == year]

    plt.figure(figsize=(10, 5))
    plt.plot(df_year['Date'], 
             df_year['Price'], 
             color='pink', 
             linestyle='dashed', 
             label='DBS Closing Price')

    plt.gca().xaxis.set_major_locator(mdates.MonthLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%b'))  # Jan, Feb, Mar...
    
    plt.title(f'DBS Closing Price Over Time ({year})')
    plt.xlabel('Month')
    plt.ylabel('Price (SGD)')
    plt.grid(True)

    for e in events:
        if e['year'] == year:
            plt.axvline(e['date'], color='red', linestyle='--', linewidth=1)
            plt.text(e['date'], 
                     df_year['Price'].max(), 
                     e['label'], 
                     rotation=90, 
                     va='bottom', 
                     ha='left', 
                     fontsize=8, 
                     color='red', 
                     backgroundcolor='white')

    plt.legend()
    plt.tight_layout()
    plt.show()

