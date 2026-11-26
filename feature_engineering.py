
import pandas as pd

# 1. Load daily sales dataset
df = pd.read_csv("datasets/daily_sales.csv")

df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# 2. Create a continuous daily calendar
date_range = pd.date_range(
    start=df["Order_Date"].min(),
    end=df["Order_Date"].max(),
    freq="D"
)

df = (
    df.set_index("Order_Date")
    .reindex(date_range)
    .rename_axis("Order_Date")
    .reset_index()
)

# 3. Fill dates without recorded transactions
df["Total_Sales"] = df["Total_Sales"].fillna(0)
df["Total_Orders"] = df["Total_Orders"].fillna(0)
df["Total_Quantity"] = df["Total_Quantity"].fillna(0)

# 4. Extract date-based features
df["Day"] = df["Order_Date"].dt.day
df["Month"] = df["Order_Date"].dt.month
df["Year"] = df["Order_Date"].dt.year
df["Day_of_Week"] = df["Order_Date"].dt.day_of_week
df["Quarter"] = df["Order_Date"].dt.quarter
df["Is_Weekend"] = (
    df["Day_of_Week"] >= 5
).astype(int)

# 5. Create historical lag features
df["Sales_Lag_1"] = df["Total_Sales"].shift(1)
df["Sales_Lag_7"] = df["Total_Sales"].shift(7)
df["Sales_Lag_14"] = df["Total_Sales"].shift(14)

# 6. Create historical rolling averages
# shift(1) prevents using the current day's sales
df["Sales_Rolling_Mean_7"] = (
    df["Total_Sales"]
    .shift(1)
    .rolling(window=7)
    .mean()
)

df["Sales_Rolling_Mean_14"] = (
    df["Total_Sales"]
    .shift(1)
    .rolling(window=14)
    .mean()
)

# 7. Remove rows without sufficient historical data
df = df.dropna().reset_index(drop=True)

# 8. Save feature-engineered dataset
df.to_csv(
    "datasets/daily_sales_features.csv",
    index=False
)

print("========== FEATURE ENGINEERING REPORT ==========")

print("Total calendar days:", len(date_range))
print("Records after feature engineering:", len(df))
print("Missing values:", df.isnull().sum().sum())

print("\nFeature columns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())

print("\nFeature-engineered dataset saved successfully!")
