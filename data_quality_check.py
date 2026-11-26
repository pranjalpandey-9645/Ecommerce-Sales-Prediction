
import pandas as pd

# Load original dataset
df = pd.read_csv(
    "datasets/ecommerce_sales_prediction_practice.csv"
)

print("\n========== DATA QUALITY REPORT ==========")

# 1. Convert date into datetime
df["Order_Date"] = pd.to_datetime(
    df["Order_Date"], errors="coerce"
)

print("\n1. DATE VALIDATION")
print("Invalid dates:", df["Order_Date"].isnull().sum())
print("First date:", df["Order_Date"].min())
print("Last date:", df["Order_Date"].max())

# 2. Check Order ID uniqueness
print("\n2. ORDER ID VALIDATION")
print("Duplicate Order IDs:", df["Order_ID"].duplicated().sum())

# 3. Check numerical values
print("\n3. NUMERICAL VALIDATION")

print("Invalid quantities:", (df["Quantity"] <= 0).sum())

print("Invalid unit prices:", (df["Unit_Price"] <= 0).sum())

print("Invalid discounts:",
      ((df["Discount_Percent"] < 0) |
       (df["Discount_Percent"] > 100)).sum())

print("Invalid ratings:",
      ((df["Rating"] < 0) |
       (df["Rating"] > 5)).sum())

print("Negative stock:", (df["Stock_Available"] < 0).sum())

print("Negative sales:", (df["Sales"] < 0).sum())

# 4. Check sales calculation consistency
expected_sales = (
    df["Quantity"]
    * df["Unit_Price"]
    * (1 - df["Discount_Percent"] / 100)
)

difference = (df["Sales"] - expected_sales).abs()

print("\n4. SALES CONSISTENCY")
print("Records with sales calculation differences:",
      (difference > 0.01).sum())

print("\nSample sales differences:")
print(difference.head(10))

# 5. Check categorical values
print("\n5. CATEGORICAL VALUES")

for column in ["Product_Category", "Payment_Mode", "Region"]:
    print(f"\n{column}:")
    print(df[column].value_counts())

print("\n========== VALIDATION COMPLETED ==========")
