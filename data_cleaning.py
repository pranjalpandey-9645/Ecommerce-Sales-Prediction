
import pandas as pd

# 1. Load original dataset
df = pd.read_csv(
    "datasets/ecommerce_sales_prediction_practice.csv"
)

print("Original dataset shape:", df.shape)

# 2. Convert Order_Date into datetime
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# 3. Remove exact duplicate rows
df = df.drop_duplicates()

# 4. Sort records chronologically
df = df.sort_values(
    by="Order_Date"
).reset_index(drop=True)

# 5. Save cleaned dataset
df.to_csv(
    "datasets/cleaned_sales.csv",
    index=False
)

# 6. Verify cleaned dataset
print("\n========== CLEANING REPORT ==========")
print("Cleaned dataset shape:", df.shape)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Date range:", df["Order_Date"].min(),
      "to", df["Order_Date"].max())

print("\nCleaned dataset saved successfully!")
