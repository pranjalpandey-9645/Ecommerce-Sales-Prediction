
import pandas as pd

# 1. Load cleaned dataset
df = pd.read_csv("datasets/cleaned_sales.csv")

df["Order_Date"] = pd.to_datetime(df["Order_Date"])

print("Original transaction records:", len(df))

# 2. Aggregate transaction sales by date
daily_sales = (
    df.groupby("Order_Date")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Orders=("Order_ID", "nunique"),
        Total_Quantity=("Quantity", "sum")
    )
    .reset_index()
)

# 3. Sort by date
daily_sales = daily_sales.sort_values(
    "Order_Date"
).reset_index(drop=True)

# 4. Check date coverage
all_dates = pd.date_range(
    start=daily_sales["Order_Date"].min(),
    end=daily_sales["Order_Date"].max(),
    freq="D"
)

missing_dates = all_dates.difference(
    daily_sales["Order_Date"]
)

print("\n========== DAILY SALES REPORT ==========")
print("Days with recorded orders:", len(daily_sales))
print("Calendar days in date range:", len(all_dates))
print("Dates without recorded orders:", len(missing_dates))

print("\nFirst 10 daily records:")
print(daily_sales.head(10))

print("\nDaily sales statistics:")
print(daily_sales["Total_Sales"].describe())

# 5. Save daily aggregated dataset
daily_sales.to_csv(
    "datasets/daily_sales.csv",
    index=False
)

print("\nDaily sales dataset saved successfully!")
