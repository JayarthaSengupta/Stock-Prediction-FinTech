"""
Eternal Stock Analysis — Phase 1
================================

Exploratory and statistical analysis of Eternal historical stock data.

Phase 1 covers:
    1. Dataset inspection and cleaning
    2. Descriptive statistics
    3. Historical closing-price trend
    4. Daily returns and historical volatility
    5. 20-day and 60-day rolling volatility
    6. 50-day and 200-day moving averages
    7. Moving-average slopes and price-relative analysis
    8. Average True Range (ATR)
    9. Yearly performance
    10. Monthly return analysis
    11. Monthly return heatmap
    12. Calendar-based seasonal analysis

This phase is exploratory. Forecasting is implemented separately
in Phase 2.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# ================================================================
# CONFIGURATION
# ================================================================

FILE_PATH = r"C:\Users\Jayartha\Downloads\eternal-research-project\data\ETERNAL.NS_5year_history.csv"

# Rolling volatility windows
VOLATILITY_SHORT_WINDOW = 20
VOLATILITY_LONG_WINDOW = 60

# Moving-average windows
MA_SHORT_WINDOW = 20
MA_MEDIUM_WINDOW = 50
MA_LONG_WINDOW = 200

# Number of trading sessions used to calculate MA slope
SLOPE_WINDOW = 5

# Average True Range window
ATR_WINDOW = 14

# Annualisation factor for daily volatility
TRADING_DAYS_PER_YEAR = 252


# ================================================================
# 1. LOAD & CLEAN DATA
# ================================================================

print("=" * 70)
print("ETERNAL STOCK ANALYSIS — PHASE 1")
print("=" * 70)

print("\nLoading dataset...")

df = pd.read_csv(FILE_PATH)

# Handle MultiIndex columns if present
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

# Required columns
required_columns = [
    "Date",
    "Open",
    "High",
    "Low",
    "Close"
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required column(s): {missing_columns}"
    )

# Convert Date to datetime
df["Date"] = pd.to_datetime(
    df["Date"],
    errors="coerce"
)

# Convert price columns to numeric
price_columns = ["Open", "High", "Low", "Close"]

for column in price_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove rows without a valid date or closing price.
# OHLC-specific missing values are handled separately
# during ATR calculation.
df = df.dropna(
    subset=["Date", "Close"]
)

# Remove invalid closing prices
df = df[df["Close"] > 0]

# Sort chronologically
df = (
    df.sort_values("Date")
    .drop_duplicates(subset="Date", keep="last")
    .reset_index(drop=True)
)

if df.empty:
    raise ValueError("No valid observations found in the dataset.")

# Validate OHLC consistency wherever all four values exist
valid_ohlc = df[price_columns].notna().all(axis=1)

invalid_ohlc = valid_ohlc & (
    (df["High"] < df["Low"])
    | (df["High"] < df["Open"])
    | (df["High"] < df["Close"])
    | (df["Low"] > df["Open"])
    | (df["Low"] > df["Close"])
)

if invalid_ohlc.any():
    raise ValueError(
        f"Found {invalid_ohlc.sum()} inconsistent OHLC observations."
    )

print(f"\nLoaded {len(df)} observations.")

print(
    f"Date range: "
    f"{df['Date'].min().date()} → {df['Date'].max().date()}"
)

print("\nDataset columns:")
print(df.columns.tolist())


# ================================================================
# 2. DATASET INSPECTION
# ================================================================

print("\n" + "=" * 70)
print("DATASET PREVIEW")
print("=" * 70)

print("\nFirst 5 observations:")
print(df.head())

print("\nLast 5 observations:")
print(df.tail())

print("\nDataset information:")
df.info()

print("\nMissing values:")
print(df.isnull().sum())


# ================================================================
# 3. DESCRIPTIVE STATISTICS
# ================================================================

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS")
print("=" * 70)

summary_stats = df.describe()

print(summary_stats)


# ================================================================
# 4. HISTORICAL CLOSE PRICE TREND
# ================================================================

plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Close"],
    label="Close Price"
)

plt.title(
    "ETERNAL (NSE) — Historical Closing Price"
)

plt.xlabel("Date")
plt.ylabel("Close Price (INR)")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()


# ================================================================
# 5. DAILY RETURNS & HISTORICAL VOLATILITY
# ================================================================

# Daily percentage change
df["Daily Return"] = df["Close"].pct_change()

valid_returns = df["Daily Return"].dropna()

# Historical daily volatility
volatility = valid_returns.std()

print("\n" + "=" * 70)
print("DAILY RETURN & HISTORICAL VOLATILITY")
print("=" * 70)

print(
    f"\nDaily return mean: "
    f"{valid_returns.mean() * 100:.4f}%"
)

print(
    f"Daily return standard deviation: "
    f"{volatility * 100:.4f}%"
)

print(
    f"Maximum daily return: "
    f"{valid_returns.max() * 100:.2f}%"
)

print(
    f"Minimum daily return: "
    f"{valid_returns.min() * 100:.2f}%"
)

# Existing daily-return graph
plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Daily Return"] * 100,
    label="Daily Return"
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

plt.title("Eternal — Daily Returns")

plt.xlabel("Date")
plt.ylabel("Daily Return (%)")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()


# ================================================================
# 6. ROLLING VOLATILITY
# ================================================================

# Annualised rolling volatility:
#
# Rolling daily standard deviation * sqrt(252) * 100
#
# This allows short-term and medium-term volatility
# to be compared on the same percentage scale.

df["Volatility_20D"] = (
    df["Daily Return"]
    .rolling(
        window=VOLATILITY_SHORT_WINDOW,
        min_periods=VOLATILITY_SHORT_WINDOW
    )
    .std()
    * (TRADING_DAYS_PER_YEAR ** 0.5)
    * 100
)

df["Volatility_60D"] = (
    df["Daily Return"]
    .rolling(
        window=VOLATILITY_LONG_WINDOW,
        min_periods=VOLATILITY_LONG_WINDOW
    )
    .std()
    * (TRADING_DAYS_PER_YEAR ** 0.5)
    * 100
)

print("\n" + "=" * 70)
print("ROLLING VOLATILITY ANALYSIS")
print("=" * 70)

print(
    f"\nLatest 20-day annualised volatility: "
    f"{df['Volatility_20D'].iloc[-1]:.2f}%"
)

print(
    f"Latest 60-day annualised volatility: "
    f"{df['Volatility_60D'].iloc[-1]:.2f}%"
)

# Graph 1: 20-day and 60-day rolling volatility
plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["Volatility_20D"],
    label="20-Day Rolling Volatility",
    linewidth=1.2
)

plt.plot(
    df["Date"],
    df["Volatility_60D"],
    label="60-Day Rolling Volatility",
    linewidth=1.2
)

plt.title(
    "Eternal — 20-Day vs 60-Day Rolling Volatility"
)

plt.xlabel("Date")
plt.ylabel("Annualised Volatility (%)")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()


# ================================================================
# 7. MOVING AVERAGES
# ================================================================

df["20_MA"] = (
    df["Close"]
    .rolling(window=MA_SHORT_WINDOW)
    .mean()
)

df["50_MA"] = (
    df["Close"]
    .rolling(window=MA_MEDIUM_WINDOW)
    .mean()
)

df["200_MA"] = (
    df["Close"]
    .rolling(window=MA_LONG_WINDOW)
    .mean()
)

print("\n" + "=" * 70)
print("MOVING AVERAGE ANALYSIS")
print("=" * 70)

print(
    f"\nLatest Close: "
    f"₹{df['Close'].iloc[-1]:.2f}"
)

print(
    f"Latest 20-Day MA: "
    f"₹{df['20_MA'].iloc[-1]:.2f}"
)

print(
    f"Latest 50-Day MA: "
    f"₹{df['50_MA'].iloc[-1]:.2f}"
)

print(
    f"Latest 200-Day MA: "
    f"₹{df['200_MA'].iloc[-1]:.2f}"
)

# Existing 50-day vs 200-day moving-average graph
plt.figure(figsize=(12, 6))

plt.plot(
    df["Date"],
    df["Close"],
    label="Close Price"
)

plt.plot(
    df["Date"],
    df["50_MA"],
    label="50-Day Moving Average"
)

plt.plot(
    df["Date"],
    df["200_MA"],
    label="200-Day Moving Average"
)

plt.title(
    "Eternal — Closing Price with 50-Day and 200-Day Moving Averages"
)

plt.xlabel("Date")
plt.ylabel("Price (INR)")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()


# ================================================================
# 8. MOVING-AVERAGE SLOPES & PRICE RELATIVE TO MA
# ================================================================

# Moving-average slope:
#
# Percentage change in the moving average over the previous
# five trading sessions.
#
# Positive = moving average rising
# Negative = moving average falling

df["20_MA_Slope"] = (
    df["20_MA"].pct_change(periods=SLOPE_WINDOW) * 100
)

df["50_MA_Slope"] = (
    df["50_MA"].pct_change(periods=SLOPE_WINDOW) * 100
)

# Price relative to moving average:
#
# (Close / Moving Average - 1) * 100
#
# Positive = price above moving average
# Negative = price below moving average

df["Price_vs_20_MA"] = (
    (df["Close"] / df["20_MA"]) - 1
) * 100

df["Price_vs_50_MA"] = (
    (df["Close"] / df["50_MA"]) - 1
) * 100

print("\n" + "=" * 70)
print("MOVING-AVERAGE SLOPE & RELATIVE PRICE ANALYSIS")
print("=" * 70)

print(
    f"\n20-Day MA slope ({SLOPE_WINDOW}-day change): "
    f"{df['20_MA_Slope'].iloc[-1]:+.3f}%"
)

print(
    f"50-Day MA slope ({SLOPE_WINDOW}-day change): "
    f"{df['50_MA_Slope'].iloc[-1]:+.3f}%"
)

print(
    f"Price relative to 20-Day MA: "
    f"{df['Price_vs_20_MA'].iloc[-1]:+.2f}%"
)

print(
    f"Price relative to 50-Day MA: "
    f"{df['Price_vs_50_MA'].iloc[-1]:+.2f}%"
)

# Graph 2: MA slopes and price relative to moving averages
plt.figure(figsize=(14, 6))

plt.plot(
    df["Date"],
    df["20_MA_Slope"],
    label="20-Day MA Slope",
    linewidth=1.2
)

plt.plot(
    df["Date"],
    df["50_MA_Slope"],
    label="50-Day MA Slope",
    linewidth=1.2
)

plt.plot(
    df["Date"],
    df["Price_vs_20_MA"],
    label="Price Relative to 20-Day MA",
    linewidth=1.2,
    alpha=0.85
)

plt.plot(
    df["Date"],
    df["Price_vs_50_MA"],
    label="Price Relative to 50-Day MA",
    linewidth=1.2,
    alpha=0.85
)

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1,
    color="black",
    alpha=0.6
)

plt.title(
    "Eternal — Moving-Average Slopes and Relative Price"
)

plt.xlabel("Date")
plt.ylabel("Percentage (%)")

plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()

plt.show()


# ================================================================
# 9. AVERAGE TRUE RANGE (ATR)
# ================================================================

# True Range is the maximum of:
#
# 1. High - Low
# 2. Absolute(High - Previous Close)
# 3. Absolute(Low - Previous Close)
#
# ATR is the rolling average of True Range.

previous_close = df["Close"].shift(1)

true_range_components = pd.concat(
    [
        df["High"] - df["Low"],
        (df["High"] - previous_close).abs(),
        (df["Low"] - previous_close).abs()
    ],
    axis=1
)

# If OHLC data is missing for an observation,
# its True Range remains NaN rather than being fabricated.
df["True Range"] = true_range_components.max(
    axis=1,
    skipna=False
)

df["ATR_14"] = (
    df["True Range"]
    .rolling(
        window=ATR_WINDOW,
        min_periods=ATR_WINDOW
    )
    .mean()
)

# Normalise ATR against the closing price
df["ATR_Percent"] = (
    df["ATR_14"] / df["Close"]
) * 100

print("\n" + "=" * 70)
print("AVERAGE TRUE RANGE ANALYSIS")
print("=" * 70)

latest_atr = df["ATR_14"].iloc[-1]
latest_atr_percent = df["ATR_Percent"].iloc[-1]

if pd.notna(latest_atr):
    print(
        f"\nLatest {ATR_WINDOW}-Day ATR: "
        f"₹{latest_atr:.2f}"
    )

    print(
        f"ATR as percentage of closing price: "
        f"{latest_atr_percent:.2f}%"
    )
else:
    print("\nATR could not be calculated from the available OHLC data.")


# ================================================================
# 10. YEARLY PERFORMANCE
# ================================================================

df["Year"] = df["Date"].dt.year
df["Month"] = df["Date"].dt.month

# First and last trading-day close of each year
yearly_performance = (
    df.groupby("Year")["Close"]
    .agg(["first", "last"])
)

# Calculate yearly price change
yearly_performance["Yearly Return (%)"] = (
    (
        yearly_performance["last"]
        - yearly_performance["first"]
    )
    / yearly_performance["first"]
) * 100

print("\n" + "=" * 70)
print("YEARLY PERFORMANCE")
print("=" * 70)

print(yearly_performance.round(2))


# ================================================================
# 11. MONTHLY RETURNS
# ================================================================

# Calculate monthly compounded returns from daily returns.
#
# Monthly Return = PRODUCT(1 + daily returns) - 1

monthly_returns = (
    df.set_index("Date")["Daily Return"]
    .groupby(pd.Grouper(freq="ME"))
    .apply(lambda x: (1 + x.dropna()).prod() - 1)
)

monthly_returns = monthly_returns.dropna()

monthly_returns_df = monthly_returns.to_frame(
    name="Monthly Return"
)

monthly_returns_df["Year"] = monthly_returns_df.index.year
monthly_returns_df["Month"] = monthly_returns_df.index.month

print("\n" + "=" * 70)
print("MONTHLY RETURN ANALYSIS")
print("=" * 70)

print("\nMonthly return statistics:")

print(
    monthly_returns_df["Monthly Return"]
    .describe()
    .to_frame()
    .T
)


# ================================================================
# 12. MONTHLY RETURN HEATMAP
# ================================================================

monthly_heatmap = monthly_returns_df.pivot_table(
    index="Year",
    columns="Month",
    values="Monthly Return",
    aggfunc="first"
) * 100

month_names = {
    1: "Jan",
    2: "Feb",
    3: "Mar",
    4: "Apr",
    5: "May",
    6: "Jun",
    7: "Jul",
    8: "Aug",
    9: "Sep",
    10: "Oct",
    11: "Nov",
    12: "Dec"
}

monthly_heatmap = monthly_heatmap.rename(
    columns=month_names
)

plt.figure(figsize=(12, 6))

sns.heatmap(
    monthly_heatmap,
    annot=True,
    cmap="RdYlGn",
    center=0,
    fmt=".2f",
    linewidths=0.5
)

plt.title("Eternal — Monthly Returns (%)")

plt.xlabel("Month")
plt.ylabel("Year")

plt.tight_layout()

plt.show()


# ================================================================
# 13. CALENDAR-BASED SEASONAL ANALYSIS
# ================================================================

# Average monthly daily return rather than average price.
# This avoids interpreting nominal price levels as seasonality.

monthly_avg_return = (
    df.groupby("Month")["Daily Return"]
    .mean()
    * 100
)

monthly_avg_return = monthly_avg_return.rename(
    index=month_names
)

print("\n" + "=" * 70)
print("AVERAGE MONTHLY DAILY RETURN")
print("=" * 70)

print(monthly_avg_return.round(4))


# Plot average monthly return

plt.figure(figsize=(10, 6))

monthly_avg_return.plot(kind="bar")

plt.axhline(
    y=0,
    linestyle="--",
    linewidth=1
)

plt.title(
    "Eternal — Average Daily Return by Calendar Month"
)

plt.xlabel("Month")
plt.ylabel("Average Daily Return (%)")

plt.grid(
    axis="y",
    alpha=0.3
)

plt.tight_layout()

plt.show()


# ================================================================
# 14. ADDITIONAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("PHASE 1 SUMMARY")
print("=" * 70)

total_return = (
    (df["Close"].iloc[-1] - df["Close"].iloc[0])
    / df["Close"].iloc[0]
) * 100

best_year = yearly_performance["Yearly Return (%)"].idxmax()
worst_year = yearly_performance["Yearly Return (%)"].idxmin()

best_year_return = yearly_performance.loc[
    best_year,
    "Yearly Return (%)"
]

worst_year_return = yearly_performance.loc[
    worst_year,
    "Yearly Return (%)"
]

print(
    f"\nOverall price change: "
    f"{total_return:+.2f}%"
)

print(
    f"Best calendar year: "
    f"{best_year} ({best_year_return:+.2f}%)"
)

print(
    f"Worst calendar year: "
    f"{worst_year} ({worst_year_return:+.2f}%)"
)

print(
    f"Historical daily volatility: "
    f"{volatility * 100:.4f}%"
)

print(
    f"Latest 20-day rolling volatility: "
    f"{df['Volatility_20D'].iloc[-1]:.2f}%"
)

print(
    f"Latest 60-day rolling volatility: "
    f"{df['Volatility_60D'].iloc[-1]:.2f}%"
)

print(
    f"Latest closing price: "
    f"₹{df['Close'].iloc[-1]:.2f}"
)

print("\nPhase 1 analysis completed.")
print("=" * 70)
