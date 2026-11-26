import pandas as pd
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# Load feature dataset and improved predictions
df = pd.read_csv("datasets/daily_sales_features.csv")
results = pd.read_csv("reports/improved_predictions.csv")

# Recreate the chronological training/test split
split_index = int(len(df) * 0.80)

train_sales = df["Total_Sales"].iloc[:split_index]
test_sales = df["Total_Sales"].iloc[split_index:]

# Predictions from the two-stage model
model_predictions = results["Predicted_Sales"]

# Simple baselines, using training data only
previous_day = df["Sales_Lag_1"].iloc[split_index:]

mean_prediction = np.full(
    len(test_sales), train_sales.mean()
)

median_prediction = np.full(
    len(test_sales), train_sales.median()
)

models = {
    "Two-Stage Model": model_predictions,
    "Previous-Day Baseline": previous_day,
    "Training Mean Baseline": mean_prediction,
    "Training Median Baseline": median_prediction
}

print("========== BASELINE COMPARISON ==========")

for name, predictions in models.items():

    mae = mean_absolute_error(test_sales, predictions)

    rmse = np.sqrt(
        mean_squared_error(test_sales, predictions)
    )

    r2 = r2_score(test_sales, predictions)

    print(f"\n{name}")
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R2:", round(r2, 4))

print("\nEvaluation completed!")
