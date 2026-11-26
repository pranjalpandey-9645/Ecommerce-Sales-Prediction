
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load feature-engineered dataset
df = pd.read_csv("datasets/daily_sales_features.csv")

df["Order_Date"] = pd.to_datetime(df["Order_Date"])

# 2. Define input features
features = [
    "Day",
    "Month",
    "Year",
    "Day_of_Week",
    "Quarter",
    "Is_Weekend",
    "Sales_Lag_1",
    "Sales_Lag_7",
    "Sales_Lag_14",
    "Sales_Rolling_Mean_7",
    "Sales_Rolling_Mean_14"
]

target = "Total_Sales"

X = df[features]
y = df[target]

# 3. Chronological 80:20 split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("========== DATA SPLIT ==========")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Training period:",
      df["Order_Date"].iloc[0],
      "to",
      df["Order_Date"].iloc[split_index - 1])
print("Testing period:",
      df["Order_Date"].iloc[split_index],
      "to",
      df["Order_Date"].iloc[-1])

# 4. Train Random Forest model
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    min_samples_leaf=2,
    n_jobs=-1
)

print("\nTraining Random Forest model...")
model.fit(X_train, y_train)

# 5. Generate predictions
predictions = model.predict(X_test)

# 6. Evaluate model
mae = mean_absolute_error(y_test, predictions)
rmse = np.sqrt(mean_squared_error(y_test, predictions))
r2 = r2_score(y_test, predictions)

# 7. Compare with a simple previous-day baseline
baseline_predictions = X_test["Sales_Lag_1"]

baseline_mae = mean_absolute_error(
    y_test, baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(y_test, baseline_predictions)
)

print("\n========== MODEL EVALUATION ==========")
print("Random Forest MAE:", round(mae, 2))
print("Random Forest RMSE:", round(rmse, 2))
print("Random Forest R2 Score:", round(r2, 4))

print("\nPrevious-day baseline MAE:", round(baseline_mae, 2))
print("Previous-day baseline RMSE:", round(baseline_rmse, 2))

# 8. Feature importance
importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")
print(importance.to_string(index=False))

# 9. Save model and evaluation results
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

importance.to_csv(
    "reports/feature_importance.csv",
    index=False
)

results = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": predictions
})

results.to_csv(
    "reports/predictions.csv",
    index=False
)

print("\nModel saved successfully!")
print("Predictions saved successfully!")
print("Feature importance saved successfully!")
