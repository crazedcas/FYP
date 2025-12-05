import pandas as pd
import matplotlib.pyplot as plt

# Load and prepare data
df = pd.read_excel('DBS Stock Price History (5 Years).xlsx')
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.sort_values(by='Date')
df['Year'] = df['Date'].dt.year

# Define major events (from your list)
events = [
    {'date': '2021-11-23', 'label': 'Nov 2021 – Digital outage\n(Regulator scrutiny)', 'year': 2021},
    {'date': '2022-02-24', 'label': 'Feb–Mar 2022 – Russia-Ukraine\nMarket volatility', 'year': 2022},
    {'date': '2023-03-29', 'label': 'Mar–May 2023 – DBS outages\nMAS penalties (Nov)', 'year': 2023},
    {'date': '2024-07-15', 'label': 'Jul 2024 – HK AML fine\n(Compliance issues)', 'year': 2024},
    {'date': '2025-02-10', 'label': 'Feb–May 2025 – AI job cuts\nProfit caution', 'year': 2025}
]

# Convert event dates
for e in events:
    e['date'] = pd.to_datetime(e['date'])

# Plot each year separately
years = df['Year'].unique()

for year in years:
    df_year = df[df['Year'] == year]
    
    plt.figure(figsize=(10, 5))
    plt.plot(df_year['Date'], df_year['Price'], color='pink', linestyle='dashed', label='DBS Closing Price')
    plt.title(f'DBS Closing Price Over Time ({year})')
    plt.xlabel('Date')
    plt.ylabel('Price (SGD)')
    plt.xticks(df_year['Date'][::5], rotation=45)
    plt.grid(True)
    
    # Add annotations for events within that year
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
