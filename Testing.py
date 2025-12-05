import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv('DBS Stock Price History.csv')

#Convert to datetime
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)

#Sort by date
df = df.sort_values(by='Date')

df.plot(
    x='Date', 
    y='Price', 
    title='DBS Closing Price Over Time', 
    xlabel='Date', 
    ylabel='Price (SGD)',
    xticks=df['Date'][::23],
    yticks=range(30,50),
    linestyle='dashed',
    color="pink"
)
plt.show()
