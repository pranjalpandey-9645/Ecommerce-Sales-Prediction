
import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    classification_report
)

# 1. Load dataset
df = pd.read_csv("datasets/daily_sales_features.csv")

features = [
    "Day", "Month", "Year", "Day_of_Week",
    "Quarter", "Is_Weekend",
    "Sales_Lag_1", "Sales_Lag_7", "Sales_Lag_14",
    "Sales_Rolling_Mean_7", "Sales_Rolling_Mean_14"
]

X = df[features]
y = df["Total_Sales"]

# 2. Create chronological split
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

# 3. Stage 1: Classify zero vs positive sales
y_train_class = (y_train > 0).astype(int)
y_test_class = (y_test > 0).astype(int)

classifier = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    min_samples_leaf=3,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

classifier.fit(X_train, y_train_class)

predicted_class = classifier.predict(X_test)

print("========== STAGE 1: CLASSIFICATION ==========")
print("Classification accuracy:",
      round(accuracy_score(y_test_class, predicted_class), 4))

print("\nClassification report:")
print(classification_report(
    y_test_class,
    predicted_class,
    zero_division=0
))

# 4. Stage 2: Train regression model only on positive-sales days
positive_mask = y_train > 0

regressor = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

regressor.fit(
    X_train.loc[positive_mask],
    np.log1p(y_train.loc[positive_mask])
)

# 5. Generate final predictions
predicted_sales = np.zeros(len(X_test))

positive_predictions = predicted_class == 1

if positive_predictions.any():
    log_predictions = regressor.predict(
        X_test.loc[positive_predictions]
    )

    predicted_sales[positive_predictions] = np.expm1(
        log_predictions
    )

# 6. Evaluate
mae = mean_absolute_error(y_test, predicted_sales)

rmse = np.sqrt(
    mean_squared_error(y_test, predicted_sales)
)

r2 = r2_score(y_test, predicted_sales)

print("\n========== TWO-STAGE MODEL RESULTS ==========")
print("MAE:", round(mae, 2))
print("RMSE:", round(rmse, 2))
print("R2 Score:", round(r2, 4))

# 7. Compare against previous-day baseline
baseline = X_test["Sales_Lag_1"]

print("\n========== BASELINE COMPARISON ==========")
print("Previous-day baseline MAE:",
      round(mean_absolute_error(y_test, baseline), 2))

print("Previous-day baseline RMSE:",
      round(np.sqrt(mean_squared_error(y_test, baseline)), 2))

# 8. Save models and predictions
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(
    classifier,
    "models/sales_classifier.pkl"
)

joblib.dump(
    regressor,
    "models/sales_regressor.pkl"
)

results = pd.DataFrame({
    "Actual_Sales": y_test.values,
    "Predicted_Sales": predicted_sales,
    "Actual_Class": y_test_class.values,
    "Predicted_Class": predicted_class
})

results.to_csv(
    "reports/improved_predictions.csv",
    index=False
)

print("\nImproved models saved successfully!")
