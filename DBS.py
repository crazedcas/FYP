import pandas as pd
import matplotlib.pyplot as plt

#Load the CSV file
df = pd.read_csv(r"C:\Users\jingg\Documents\SCHOOL\C300 FYP\DBS 2024\DBS Stock Price History.csv")

#View the first few rows
print(df.head())

#Convert the date column to datetime
df['Date'] = pd.to_datetime(df['Date'])

#Set the date as the DataFrame index
df.set_index('Date', inplace=True)

#Sort by date
df.sort_index(inplace=True)

#Check data types and summary
print(df.info())
print(df.describe())

#Convert volume strings into numeric absolute values
def parse_volume(v):
	if pd.isna(v):
		return pd.NA
	s = str(v).strip()
	# handle empty or dashes
	if s in ('', '-', '—'):
		return pd.NA
	try:
		if s.endswith('M'):
			return float(s[:-1].replace(',','')) * 1_000_000
		if s.endswith('K'):
			return float(s[:-1].replace(',','')) * 1_000
		# fallback: try to parse as plain float after removing commas
		return float(s.replace(',',''))
	except Exception:
		return pd.NA

#Convert change strings like '-0.30%' to float
def parse_change(pct):
	if pd.isna(pct):
		return pd.NA
	s = str(pct).strip()
	if s in ('', '-', '—'):
		return pd.NA
	s = s.replace('%','').replace(',','')
	try:
		return float(s)
	except Exception:
		return pd.NA

#Create cleaned columns
if 'Vol.' in df.columns:
	df['Volume'] = df['Vol.'].apply(parse_volume).astype('float')
else:
	df['Volume'] = pd.NA

if 'Change %' in df.columns:
	df['Change'] = df['Change %'].apply(parse_change).astype('float')
else:
	df['Change'] = pd.NA

#Plot three time series: Opening Price ('Open'), Volume, and Change
cols = df.columns.tolist()
fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

# 1) Opening Price over time
if 'Open' in df.columns:
	df['Open'].plot(ax=axes[0], title='Opening Price Over Time')
	axes[0].set_ylabel('Price')
else:
	axes[0].text(0.5, 0.5, 'Column "Open" not found', ha='center')

# 2) Volume traded over time
if 'Volume' in df.columns and df['Volume'].notna().any():
	# plot as a line; consider using bar if desired but many dates may clutter
	df['Volume'].plot(ax=axes[1], color='tab:orange', title='Volume Traded Over Time')
	axes[1].set_ylabel('Volume')
else:
	axes[1].text(0.5, 0.5, 'Volume data not available', ha='center')

# 3) Change over time (percentage)
if 'Change' in df.columns and df['Change'].notna().any():
	df['Change'].plot(ax=axes[2], color='tab:green', title='Change Over Time')
	axes[2].set_ylabel('Change (%)')
	axes[2].axhline(0, color='gray', linewidth=0.8)
else:
	axes[2].text(0.5, 0.5, 'Change % data not available', ha='center')

plt.tight_layout()
plt.show()
