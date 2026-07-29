import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib
import os

df = pd.read_csv(r'D:\Workspace\Active\fluency-sprint\Scikit Learn\ford.csv')
df_cleaned = df.copy()
df_cleaned.drop_duplicates(inplace=True)
df_cleaned = pd.get_dummies(df_cleaned, columns=["model", "fuelType", "transmission"], drop_first=False)

df_cleaned["car_age"] = 2026 - df_cleaned["year"]
df_cleaned["engine_mpg"] = df_cleaned["engineSize"] * df_cleaned["mpg"]

features = ["year", "mileage", "engineSize", "mpg", "tax", "model_ Fiesta",
            "transmission_Manual", "fuelType_Petrol", "fuelType_Diesel", "car_age", "engine_mpg"]

for col in features:
    if col not in df_cleaned.columns:
        df_cleaned[col] = 0

df_final = df_cleaned[features + ["price"]].copy()
df_final = df_final.dropna()

X = df_final.drop(["price"], axis=1)
y = df_final["price"]

scaler = StandardScaler()
cols_to_scale = ["year", "mileage", "engineSize", "mpg", "tax", "car_age", "engine_mpg"]
X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

xgb = XGBRegressor(n_estimators=200, learning_rate=0.1, random_state=42)
xgb.fit(X_train, y_train)

y_pred = xgb.predict(X_test)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print(f"R² Score: {r2:.4f}")
print(f"MAE: {mae:.2f}")
print(f"RMSE: {rmse:.2f}")

model_dir = os.path.dirname(os.path.abspath(__file__))
joblib.dump(xgb, os.path.join(model_dir, "ford_model.pkl"))
joblib.dump(scaler, os.path.join(model_dir, "scaler.pkl"))
joblib.dump(features, os.path.join(model_dir, "features.pkl"))

print("Model saved successfully!")
