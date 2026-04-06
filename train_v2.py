# import pandas as pd
# from sklearn.model_selection import train_test_split
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.preprocessing import LabelEncoder
# from sklearn.metrics import r2_score, mean_squared_error
# import joblib
# import json
# import warnings

# # --- NEW LIBRARY ---
# import matplotlib.pyplot as plt 
# # ---

# # Suppress warnings for cleaner output
# warnings.filterwarnings('ignore')

# print("Starting V2 model training (with Chart Generation)...")

# # --- 1. Load The New Dataset ---
# try:
#     data = pd.read_csv('agri_price_dataset_india_2022_2025_seasonal.csv')
# except FileNotFoundError:
#     print("Error: 'agri_price_dataset_india_2022_2025_seasonal.csv' not found.")
#     exit()

# print(f"Successfully loaded {len(data)} rows.")

# # --- 2. Feature Engineering ---
# print("Performing feature engineering...")
# # NEW, CORRECTED LINE
# data['Date'] = pd.to_datetime(data['Date'], format='mixed', dayfirst=True)
# data['Year'] = data['Date'].dt.year
# data['Month'] = data['Date'].dt.month
# data['Day'] = data['Date'].dt.day

# categorical_cols = ['State', 'Crop', 'Season']
# encoders = {} 
# for col in categorical_cols:
#     le = LabelEncoder()
#     data[f'{col}_Encoded'] = le.fit_transform(data[col])
#     encoders[col] = le 

# print("Date and categorical features processed.")

# # --- 3. Define Features (X) and Target (y) ---
# features = [
#     'Year', 'Month', 'Day',
#     'State_Encoded', 'Crop_Encoded', 'Season_Encoded',
#     'Rainfall_mm', 'Temperature_C', 'Humidity_%', 
#     'Soil_Moisture_%', 'Demand_Index', 'Crop_Yield_kg_per_ha', 
#     'Fertilizer_Used_kg_per_ha'
# ]
# target = 'Modal_Price'
# X = data[features]
# y = data[target]

# # --- 4. Split Data for Training and Testing ---
# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.")

# # --- 5. Train the New Model ---
# print("Training RandomForestRegressor model... (This may take a minute)")
# model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
# model.fit(X_train, y_train)
# print("Model training complete.")

# # --- 6. Evaluate the New Model ---
# y_pred = model.predict(X_test)
# accuracy_r2 = r2_score(y_test, y_pred)
# accuracy_percent = round(accuracy_r2 * 100, 2)
# loss_mse = mean_squared_error(y_test, y_pred)

# print(f"V2 Model Accuracy (R-squared): {accuracy_percent}%")
# print(f"V2 Model Loss (MSE): {round(loss_mse, 2)}")

# # --- 7. Save the Model, Encoders, and Metrics (Unchanged) ---
# joblib.dump(model, 'price_model_v2.pkl')
# print("Saved new model to 'price_model_v2.pkl'")
# joblib.dump(encoders, 'data_encoders.pkl')
# print("Saved encoders to 'data_encoders.pkl'")
# metrics = {
#     "accuracy": f"{accuracy_percent}%",
#     "loss": f"{round(loss_mse, 2)}"
# }
# with open('metrics_v2.json', 'w') as f:
#     json.dump(metrics, f)
# print("Saved new performance metrics to 'metrics_v2.json'")

# # --- 8. NEW: Generate and Save Diagnostic Plots ---
# print("Generating diagnostic plots...")

# # Plot 1: Actual vs. Predicted Prices
# plt.figure(figsize=(10, 6))
# plt.scatter(y_test, y_pred, alpha=0.5)
# plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2) # 45-degree line
# plt.title('Actual vs. Predicted Prices')
# plt.xlabel('Actual Prices (₹)')
# plt.ylabel('Predicted Prices (₹)')
# plt.savefig('static/prediction_vs_actual.png') # Save to static folder
# print("Saved 'prediction_vs_actual.png' to static folder.")

# # Plot 2: Residuals Plot (To check for patterns in errors)
# residuals = y_test - y_pred
# plt.figure(figsize=(10, 6))
# plt.scatter(y_pred, residuals, alpha=0.5)
# plt.axhline(y=0, color='r', linestyle='--') # Zero-error line
# plt.title('Residuals Plot')
# plt.xlabel('Predicted Prices (₹)')
# plt.ylabel('Residuals (Error)')
# plt.savefig('static/residuals_plot.png') # Save to static folder
# print("Saved 'residuals_plot.png' to static folder.")

# print("\n--- V2 Training Script Finished Successfully! ---")
# # import pandas as pd
# # from sklearn.model_selection import train_test_split
# # from sklearn.ensemble import RandomForestRegressor
# # from sklearn.preprocessing import LabelEncoder
# # from sklearn.metrics import r2_score, mean_squared_error
# # import joblib
# # import json
# # import warnings

# # # --- NEW LIBRARY ---
# # import matplotlib.pyplot as plt 
# # # ---

# # # Suppress warnings for cleaner output
# # warnings.filterwarnings('ignore')

# # print("Starting V2 model training (with Chart Generation)...")

# # # --- 1. Load The New Dataset ---
# # try:
# #     data = pd.read_csv('agri_price_dataset_india_2022_2025_seasonal.csv')
# # except FileNotFoundError:
# #     print("Error: 'agri_price_dataset_india_2022_2025_seasonal.csv' not found.")
# #     exit()

# # print(f"Successfully loaded {len(data)} rows.")

# # # --- 2. Feature Engineering ---
# # print("Performing feature engineering...")
# # # NEW, CORRECTED LINE
# # data['Date'] = pd.to_datetime(data['Date'], format='mixed', dayfirst=True)
# # data['Year'] = data['Date'].dt.year
# # data['Month'] = data['Date'].dt.month
# # data['Day'] = data['Date'].dt.day

# # categorical_cols = ['State', 'Crop', 'Season']
# # encoders = {} 
# # for col in categorical_cols:
# #     le = LabelEncoder()
# #     data[f'{col}_Encoded'] = le.fit_transform(data[col])
# #     encoders[col] = le 

# # print("Date and categorical features processed.")

# # # --- 3. Define Features (X) and Target (y) ---
# # features = [
# #     'Year', 'Month', 'Day',
# #     'State_Encoded', 'Crop_Encoded', 'Season_Encoded',
# #     'Rainfall_mm', 'Temperature_C', 'Humidity_%', 
# #     'Soil_Moisture_%', 'Demand_Index', 'Crop_Yield_kg_per_ha', 
# #     'Fertilizer_Used_kg_per_ha'
# # ]
# # target = 'Modal_Price'
# # X = data[features]
# # y = data[target]

# # # --- 4. Split Data for Training and Testing ---
# # X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
# # print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.")

# # # --- 5. Train the New Model ---
# # print("Training RandomForestRegressor model... (This may take a minute)")
# # model = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
# # model.fit(X_train, y_train)
# # print("Model training complete.")

# # # --- 6. Evaluate the New Model ---
# # y_pred = model.predict(X_test)
# # accuracy_r2 = r2_score(y_test, y_pred)
# # accuracy_percent = round(accuracy_r2 * 100, 2)
# # loss_mse = mean_squared_error(y_test, y_pred)

# # print(f"V2 Model Accuracy (R-squared): {accuracy_percent}%")
# # print(f"V2 Model Loss (MSE): {round(loss_mse, 2)}")

# # # --- 7. Save the Model, Encoders, and Metrics (Unchanged) ---
# # joblib.dump(model, 'price_model_v2.pkl')
# # print("Saved new model to 'price_model_v2.pkl'")
# # joblib.dump(encoders, 'data_encoders.pkl')
# # print("Saved encoders to 'data_encoders.pkl'")
# # metrics = {
# #     "accuracy": f"{accuracy_percent}%",
# #     "loss": f"{round(loss_mse, 2)}"
# # }
# # with open('metrics_v2.json', 'w') as f:
# #     json.dump(metrics, f)
# # print("Saved new performance metrics to 'metrics_v2.json'")

# # # --- 8. NEW: Generate and Save Diagnostic Plots ---
# # print("Generating diagnostic plots...")

# # # Plot 1: Actual vs. Predicted Prices
# # plt.figure(figsize=(10, 6))
# # plt.scatter(y_test, y_pred, alpha=0.5)
# # plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2) # 45-degree line
# # plt.title('Actual vs. Predicted Prices')
# # plt.xlabel('Actual Prices (₹)')
# # plt.ylabel('Predicted Prices (₹)')
# # plt.savefig('static/prediction_vs_actual.png') # Save to static folder
# # print("Saved 'prediction_vs_actual.png' to static folder.")

# # # Plot 2: Residuals Plot (To check for patterns in errors)
# # residuals = y_test - y_pred
# # plt.figure(figsize=(10, 6))
# # plt.scatter(y_pred, residuals, alpha=0.5)
# # plt.axhline(y=0, color='r', linestyle='--') # Zero-error line
# # plt.title('Residuals Plot')
# # plt.xlabel('Predicted Prices (₹)')
# # plt.ylabel('Residuals (Error)')
# # plt.savefig('static/residuals_plot.png') # Save to static folder
# # print("Saved 'residuals_plot.png' to static folder.")

# # print("\n--- V2 Training Script Finished Successfully! ---")




import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import json
import warnings
import os
import matplotlib.pyplot as plt 

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

print("Starting Agrisence AI V2 Optimized Training...")

# --- 1. Load and Clean Dataset ---
try:
    data = pd.read_csv('agri_price_dataset_india_2022_2025_seasonal.csv')
    data = data.dropna()
except FileNotFoundError:
    print("Error: Dataset not found.")
    exit()

print(f"Successfully loaded {len(data)} rows.")

# --- 2. Feature Engineering ---
print("Performing feature engineering...")
data['Date'] = pd.to_datetime(data['Date'], format='mixed', dayfirst=True)
data['Year'] = data['Date'].dt.year
data['Month'] = data['Date'].dt.month
data['Day'] = data['Date'].dt.day

categorical_cols = ['State', 'Crop', 'Season']
encoders = {} 
for col in categorical_cols:
    le = LabelEncoder()
    data[f'{col}_Encoded'] = le.fit_transform(data[col])
    encoders[col] = le 

print("Date and categorical features processed.")

# --- 3. Define Features and Target ---
features = [
    'Year', 'Month', 'Day',
    'State_Encoded', 'Crop_Encoded', 'Season_Encoded',
    'Rainfall_mm', 'Temperature_C', 'Humidity_%', 
    'Soil_Moisture_%', 'Demand_Index', 'Crop_Yield_kg_per_ha', 
    'Fertilizer_Used_kg_per_ha'
]
target = 'Modal_Price'

X = data[features]
y = data[target]

# --- 4. Split Data ---
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Data split: {len(X_train)} training samples, {len(X_test)} testing samples.")

# --- 5. Train the OPTIMIZED Model ---
print("Training Tuned RandomForestRegressor model... (This may take a moment)")
model = RandomForestRegressor(
    n_estimators=300,        # Increased from 150 for more stability
    max_depth=25,            # Prevents the model from overfitting
    min_samples_split=5,     # Requires 5 samples to split a node
    min_samples_leaf=2,      # Ensures leaf nodes have at least 2 samples
    random_state=42, 
    n_jobs=-1
)
model.fit(X_train, y_train)
print("Model training complete.")

# --- 6. Evaluation (Calculating RMSE) ---
y_pred = model.predict(X_test)

# Accuracy
accuracy_percent = round(r2_score(y_test, y_pred) * 100, 2)

# Error Math: MSE -> RMSE (Root Mean Squared Error)
loss_mse = mean_squared_error(y_test, y_pred)
loss_rmse = round(np.sqrt(loss_mse), 2) # This gives us the error in actual Rupees!

print(f"Optimized Accuracy (R-squared): {accuracy_percent}%")
print(f"Real-World Error (RMSE): ₹{loss_rmse}")

# --- 7. Save Assets ---
os.makedirs('static', exist_ok=True)

joblib.dump(model, 'price_model_v2.pkl')
joblib.dump(encoders, 'data_encoders.pkl')

# Save RMSE as the "loss" so the Accuracy page shows the Rupee amount
metrics = {
    "accuracy": f"{accuracy_percent}%",
    "loss": f"₹ {loss_rmse}" 
}
with open('metrics_v2.json', 'w') as f:
    json.dump(metrics, f)
print("Saved model, encoders, and optimized metrics.")

# --- 8. Generate Diagnostic Plots ---
print("Generating diagnostic plots...")

# Plot 1: Actual vs. Predicted
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color='#2a9d8f')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title(f'Optimized Model: Actual vs Predicted (Accuracy: {accuracy_percent}%)')
plt.xlabel('Actual Prices (₹)')
plt.ylabel('Predicted Prices (₹)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('static/prediction_vs_actual.png')

# Plot 2: Residuals Plot
plt.figure(figsize=(10, 6))
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.5, color='#e76f51')
plt.axhline(y=0, color='r', linestyle='--')
plt.title(f'Residuals Analysis (Avg Error: ₹{loss_rmse})')
plt.xlabel('Predicted Prices (₹)')
plt.ylabel('Residuals (Error Amount in ₹)')
plt.grid(True, linestyle='--', alpha=0.7)
plt.savefig('static/residuals_plot.png')

print("--- Training Finished Successfully! ---")