
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load actual and predicted values
df = pd.read_csv("datasets/daily_sales_features.csv")
results = pd.read_csv("reports/predictions.csv")

df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# Attach test dates to predictions
test_data = df.tail(len(results)).copy()

results["Order_Date"] = test_data["Order_Date"].values

actual = results["Actual_Sales"]
predicted = results["Predicted_Sales"]

# 1. Test data statistics
print("========== TEST DATA DIAGNOSTICS ==========")

print("\nActual sales statistics:")
print(actual.describe())

print("\nPredicted sales statistics:")
print(predicted.describe())

print("\nActual zero-sales days:", (actual == 0).sum())
print("Predicted negative values:", (predicted < 0).sum())

# 2. Prediction error
results["Error"] = actual - predicted
results["Absolute_Error"] = results["Error"].abs()

print("\nLargest prediction errors:")
print(
    results.nlargest(10, "Absolute_Error")[
        ["Order_Date", "Actual_Sales",
         "Predicted_Sales", "Absolute_Error"]
    ].to_string(index=False)
)

# 3. Compare actual and predicted sales over time
sns.set_theme(style="whitegrid")

plt.figure(figsize=(14, 6))
plt.plot(
    results["Order_Date"],
    actual,
    label="Actual Sales"
)
plt.plot(
    results["Order_Date"],
    predicted,
    label="Predicted Sales"
)
plt.title("Actual vs Predicted Daily Sales")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("reports/figures/actual_vs_predicted.png")
plt.close()

# 4. Prediction scatter plot
plt.figure(figsize=(7, 6))
sns.scatterplot(
    x=actual,
    y=predicted
)
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.title("Actual vs Predicted Sales Comparison")
plt.tight_layout()
plt.savefig("reports/figures/prediction_scatter.png")
plt.close()

# 5. Residual distribution
plt.figure(figsize=(8, 5))
sns.histplot(results["Error"], bins=30, kde=True)
plt.title("Prediction Error Distribution")
plt.xlabel("Actual Sales - Predicted Sales")
plt.tight_layout()
plt.savefig("reports/figures/error_distribution.png")
plt.close()

print("\nDiagnostic graphs saved successfully!")
