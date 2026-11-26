import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Load cleaned dataset
df = pd.read_csv("datasets/cleaned_sales.csv")

# Convert date column
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# Create folder for graphs
os.makedirs("reports/figures", exist_ok=True)

sns.set_theme(style="whitegrid")

print("========== EDA REPORT ==========")

# 2. General sales statistics
print("\n1. SALES STATISTICS")
print("Total Sales:", round(df["Sales"].sum(), 2))
print("Average Sales per Order:", round(df["Sales"].mean(), 2))
print("Maximum Order Sales:", round(df["Sales"].max(), 2))
print("Minimum Order Sales:", round(df["Sales"].min(), 2))
print("Total Orders:", df["Order_ID"].nunique())

# 3. Sales by product category
category_sales = (
    df.groupby("Product_Category")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\n2. SALES BY PRODUCT CATEGORY")
print(category_sales)

plt.figure(figsize=(10, 5))
sns.barplot(x=category_sales.index, y=category_sales.values)
plt.title("Sales by Product Category")
plt.xlabel("Product Category")
plt.ylabel("Sales")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig("reports/figures/category_sales.png")
plt.close()

# 4. Sales by region
region_sales = (
    df.groupby("Region")["Sales"]
    .sum()
    .sort_values(ascending=False)
)

print("\n3. SALES BY REGION")
print(region_sales)

plt.figure(figsize=(8, 5))
sns.barplot(x=region_sales.index, y=region_sales.values)
plt.title("Sales by Region")
plt.xlabel("Region")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("reports/figures/region_sales.png")
plt.close()

# 5. Monthly sales trend
df["Year_Month"] = df["Order_Date"].dt.to_period("M").astype(str)

monthly_sales = (
    df.groupby("Year_Month")["Sales"]
    .sum()
    .reset_index()
)

print("\n4. MONTHLY SALES")
print(monthly_sales.head(12))

plt.figure(figsize=(13, 5))
sns.lineplot(
    data=monthly_sales,
    x="Year_Month",
    y="Sales",
    marker="o"
)
plt.title("Monthly Sales Trend")
plt.xlabel("Month")
plt.ylabel("Sales")
plt.xticks(rotation=60)
plt.tight_layout()
plt.savefig("reports/figures/monthly_sales.png")
plt.close()

# 6. Daily sales trend
daily_sales = (
    df.groupby("Order_Date")["Sales"]
    .sum()
    .reset_index()
)

plt.figure(figsize=(13, 5))
sns.lineplot(
    data=daily_sales,
    x="Order_Date",
    y="Sales"
)
plt.title("Daily Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.tight_layout()
plt.savefig("reports/figures/daily_sales.png")
plt.close()

# 7. Payment mode analysis
payment_counts = df["Payment_Mode"].value_counts()

print("\n5. PAYMENT MODE COUNTS")
print(payment_counts)

plt.figure(figsize=(8, 5))
sns.barplot(x=payment_counts.index, y=payment_counts.values)
plt.title("Orders by Payment Mode")
plt.xlabel("Payment Mode")
plt.ylabel("Number of Orders")
plt.xticks(rotation=20)
plt.tight_layout()
plt.savefig("reports/figures/payment_modes.png")
plt.close()

print("\nEDA COMPLETED SUCCESSFULLY!")
print("All graphs saved inside reports/figures/")
