import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('DBS Stock as of 10.11.2025.csv')

#Convert to datetime
df['Date'] = pd.to_datetime(df['Date'], format='%m/%d/%Y')

#Sort by date
df = df.sort_values(by='Date')

df.plot(
    x='Date', 
    y='Close', 
    title='DBS Closing Price Over Time', 
    xlabel='Date', 
    ylabel='Price (SGD)',
    xticks=df['Date'][::23],
    linestyle='dashed',
    color="pink"
)
plt.show()
