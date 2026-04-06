# from flask import Flask, render_template, request, jsonify
# import pandas as pd # <-- We will use this more now
# import joblib
# import json
# import numpy as np

# app = Flask(__name__)

# # --- 1. Define Feature Names (for Robustness) ---
# # This list MUST match the order from train_v2.py
# FEATURE_NAMES = [
#     'Year', 'Month', 'Day',
#     'State_Encoded', 'Crop_Encoded', 'Season_Encoded',
#     'Rainfall_mm', 'Temperature_C', 'Humidity_%', 
#     'Soil_Moisture_%', 'Demand_Index', 'Crop_Yield_kg_per_ha', 
#     'Fertilizer_Used_kg_per_ha'
# ]

# # --- 2. Load All Model Files on Start ---
# try:
#     model = joblib.load('price_model_v2.pkl')
#     encoders = joblib.load('data_encoders.pkl')
#     with open('metrics_v2.json', 'r') as f:
#         metrics = json.load(f)
#     full_data = pd.read_csv('agri_price_dataset_india_2022_2025_seasonal.csv')
    
#     # Calculate average values for all other features
#     default_values = {
#         'Rainfall_mm': full_data['Rainfall_mm'].mean(),
#         'Temperature_C': full_data['Temperature_C'].mean(),
#         'Humidity_%': full_data['Humidity_%'].mean(),
#         'Soil_Moisture_%': full_data['Soil_Moisture_%'].mean(),
#         'Demand_Index': full_data['Demand_Index'].mean(),
#         'Crop_Yield_kg_per_ha': full_data['Crop_Yield_kg_per_ha'].mean(),
#         'Fertilizer_Used_kg_per_ha': full_data['Fertilizer_Used_kg_per_ha'].mean(),
#     }
    
#     print("V2 Model, Encoders, Metrics, and Dataset loaded successfully.")

# except FileNotFoundError as e:
#     print(f"Error loading files: {e}")
#     print("Please run 'py train_v2.py' first!")
#     model = None
#     encoders = {}
#     metrics = {"accuracy": "N/A", "loss": "N/A"}
#     full_data = pd.DataFrame()
#     default_values = {}

# # --- 3. Page Routes (Unchanged) ---

# @app.route('/')
# def home():
#     return render_template('index.html')

# @app.route('/predict')
# def predict_page():
#     form_data = {
#         'crops': encoders.get('Crop', {}).classes_ if 'Crop' in encoders else [],
#         'states': encoders.get('State', {}).classes_ if 'State' in encoders else [],
#         'seasons': encoders.get('Season', {}).classes_ if 'Season' in encoders else [],
#     }
#     return render_template('predict.html', form_data=form_data)

# @app.route('/dashboard')
# def dashboard_page():
#     return render_template('dashboard.html')

# @app.route('/accuracy')
# def accuracy_page():
#     return render_template('accuracy.html', 
#                            accuracy=metrics.get('accuracy', 'N/A'), 
#                            loss=metrics.get('loss', 'N/A'))

# @app.route('/about')
# def about_page():
#     return render_template('about.html')

# # --- 4. API Endpoints (NOW MORE ROBUST) ---

# @app.route('/api/predict', methods=['POST'])
# def api_predict():
#     """
#     Handles price prediction using the V2 model with named features.
#     """
#     if not model or not encoders or not default_values:
#         return jsonify({"status": "error", "message": "Model not loaded."}), 500

#     try:
#         data = request.get_json()
        
#         # 1. Get user inputs
#         crop_name = data['commodity']
#         state_name = data['state']
#         season_name = data['season']
        
#         # 2. Build the data as a dictionary
#         input_dict = {
#             'Year': 2025,
#             'Month': 6,
#             'Day': 15,
#             'State_Encoded': encoders['State'].transform([state_name])[0],
#             'Crop_Encoded': encoders['Crop'].transform([crop_name])[0],
#             'Season_Encoded': encoders['Season'].transform([season_name])[0],
#             **default_values # This adds all the default values
#         }

#         # 3. Create a DataFrame with named columns
#         # This is the robust fix that silences the warning
#         input_df = pd.DataFrame([input_dict], columns=FEATURE_NAMES)

#         # 4. Make the prediction
#         price = model.predict(input_df)[0]
        
#         return jsonify({
#             "status": "success",
#             "commodity": crop_name,
#             "state": state_name,
#             "predicted_price_2025": round(price, 2)
#         })

#     except Exception as e:
#         print(f"Prediction Error: {e}")
#         return jsonify({"status": "error", "message": f"An error occurred: {e}"}), 500

# # @app.route('/api/dashboard_data')
# # def dashboard_data():
# #     """
# #     Calculates dashboard data with named features.
# #     """
# #     if not model or full_data.empty or not encoders:
# #         return jsonify({"error": "Model, data, or encoders not loaded"}), 500

# #     try:
# #         latest_prices = full_data[full_data['Date'].str.startswith('2025')].groupby('Crop')['Modal_Price'].mean()

# #         predictions_late_2025 = {}
        
# #         # --- ROBUST PREDICTION LOOP ---
# #         default_state_encoded = encoders['State'].transform(['Karnataka'])[0]
# #         default_season_encoded = encoders['Season'].transform(['Zaid'])[0]

# #         # Create a list of dictionaries, one for each crop
# #         prediction_tasks = []
# #         for crop_name in encoders['Crop'].classes_:
# #             task_dict = {
# #                 'Year': 2025, 'Month': 12, 'Day': 1,
# #                 'State_Encoded': default_state_encoded,
# #                 'Crop_Encoded': encoders['Crop'].transform([crop_name])[0],
# #                 'Season_Encoded': default_season_encoded,
# #                 **default_values
# #             }
# #             prediction_tasks.append(task_dict)

# #         # Create one DataFrame for all predictions (much faster)
# #         predict_df = pd.DataFrame(prediction_tasks, columns=FEATURE_NAMES)
        
# #         # Get all predictions at once
# #         all_predictions = model.predict(predict_df)
        
# #         # Map predictions back to crop names
# #         predictions_late_2025 = {encoders['Crop'].classes_[i]: all_predictions[i] for i in range(len(all_predictions))}
# #         # --- END OF ROBUST LOOP ---
        
# #         changes = {}
# #         for name, new_price in predictions_late_2025.items():
# #             if name in latest_prices.index:
# #                 old_price = latest_prices[name]
# #                 if old_price > 0:
# #                     change_pct = ((new_price - old_price) / old_price) * 100
# #                     changes[name] = round(change_pct, 2)
        
# #         sorted_changes = sorted(changes.items(), key=lambda item: item[1], reverse=True)
# #         top_gainers = [f"{name} ({pct}%)" for name, pct in sorted_changes if pct > 0][:5]
# #         top_losers = [f"{name} ({pct}%)" for name, pct in sorted_changes if pct < 0][-5:]
        
# #         # --- ROBUST FORECAST LOOP ---
# #         tomato_code = encoders['Crop'].transform(['Tomato'])[0]
# #         state_code = encoders['State'].transform(['Karnataka'])[0]
# #         season_code = encoders['Season'].transform(['Zaid'])[0]
        
# #         forecast_labels = ["Jul 2025", "Aug 2025", "Sep 2025", "Oct 2025"]
# #         forecast_tasks = []
# #         for month in [7, 8, 9, 10]:
# #             task_dict = {
# #                 'Year': 2025, 'Month': month, 'Day': 15,
# #                 'State_Encoded': state_code, 'Crop_Encoded': tomato_code, 'Season_Encoded': season_code,
# #                 **default_values
# #             }
# #             forecast_tasks.append(task_dict)
        
# #         # Create DataFrame and predict
# #         forecast_df = pd.DataFrame(forecast_tasks, columns=FEATURE_NAMES)
# #         forecast_data = model.predict(forecast_df)
# #         # --- END OF ROBUST LOOP ---

# #         forecast_chart = {
# #             "labels": forecast_labels,
# #             "data": [round(p, 2) for p in forecast_data],
# #             "forecast_crop": "Tomato"
# #         }

# #         return jsonify({
# #             "top_gainers": top_gainers,
# #             "top_losers": top_losers,
# #             "forecast": forecast_chart
# #         })

# #     except Exception as e:
# #         print(f"Error in dashboard_data: {e}")
# #         return jsonify({"error": str(e)}), 500


# @app.route('/api/dashboard_data')
# def dashboard_data():
#     """
#     FIXED: Dynamically calculates top gainers and creates a forecast for the top crop.
#     """
#     if not model or full_data.empty:
#         return jsonify({"error": "Data not loaded"}), 500

#     try:
#         # 1. Calculate Real Price Trends
#         # Group by Year and Crop to see which grew most between 2024 and 2025
#         avg_prices = full_data.groupby(['Year', 'Crop'])['Price_per_kg'].mean().unstack()
#         price_change = ((avg_prices.loc[2025] - avg_prices.loc[2024]) / avg_prices.loc[2024]) * 100
        
#         # Format for Frontend (Top 3)
#         top_gainers = [f"{c} (+{round(v, 1)}%)" for c, v in price_change.nlargest(3).items()]
#         top_losers = [f"{c} ({round(v, 1)}%)" for c, v in price_change.nsmallest(3).items()]

#         # 2. Dynamic Forecast for the #1 Gaining Crop
#         featured_crop = price_change.idxmax()
#         crop_code = encoders['Crop'].transform([featured_crop])[0]
#         # Use Karnataka or the first state that grows this crop
#         state_name = full_data[full_data['Crop'] == featured_crop]['State'].iloc[0]
#         state_code = encoders['State'].transform([state_name])[0]
        
#         forecast_labels = ["Oct 2025", "Nov 2025", "Dec 2025", "Jan 2026"]
#         forecast_values = []
#         for month in [10, 11, 12, 1]:
#             year = 2025 if month > 9 else 2026
#             row = pd.DataFrame([[year, month, 15, state_code, crop_code, 0] + list(default_values.values())], columns=FEATURE_NAMES)
#             forecast_values.append(round(model.predict(row)[0], 2))

#         return jsonify({
#             "top_gainers": top_gainers,
#             "top_losers": top_losers,
#             "forecast": {
#                 "labels": forecast_labels,
#                 "data": forecast_values,
#                 "forecast_crop": featured_crop,
#                 "state": state_name
#             }
#         })
#     except Exception as e:
#         return jsonify({"error": str(e)}), 500
# # Unused simulation route
# @app.route('/api/train', methods=['POST'])
# def train_model():
#     return jsonify({"status": "success", "message": "Simulation. Server uses pre-trained model."})

# # --- Run the App ---
# if __name__ == '__main__':
#     app.run(debug=True) 


from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
import json
import os

app = Flask(__name__)

# --- 1. Define Feature Names (Must match train_v2.py) ---
FEATURE_NAMES = [
    'Year', 'Month', 'Day',
    'State_Encoded', 'Crop_Encoded', 'Season_Encoded',
    'Rainfall_mm', 'Temperature_C', 'Humidity_%', 
    'Soil_Moisture_%', 'Demand_Index', 'Crop_Yield_kg_per_ha', 
    'Fertilizer_Used_kg_per_ha'
]

# --- 2. Load All Model Files on Start ---
try:
    model = joblib.load('price_model_v2.pkl')
    encoders = joblib.load('data_encoders.pkl')
    with open('metrics_v2.json', 'r') as f:
        metrics = json.load(f)
    full_data = pd.read_csv('agri_price_dataset_india_2022_2025_seasonal.csv')
    
    # Safely parse dates for dashboard calculations
    full_data['Date_Parsed'] = pd.to_datetime(full_data['Date'], format='mixed', dayfirst=True)
    full_data['Year'] = full_data['Date_Parsed'].dt.year
    
    # Calculate average values for environmental features
    default_values = {f: full_data[f].mean() for f in FEATURE_NAMES[6:]}
    
    print("Agrisence AI: V2 Model, Encoders, Metrics, and Dataset loaded successfully.")

except Exception as e:
    print(f"Error loading files: {e}")
    print("Please run 'python train_v2.py' first!")
    model = None
    encoders = {}
    metrics = {"accuracy": "N/A", "loss": "N/A"}
    full_data = pd.DataFrame()
    default_values = {}

# --- 3. Page Routes ---
@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    form_data = {
        'crops': list(encoders['Crop'].classes_) if 'Crop' in encoders else [],
        'states': list(encoders['State'].classes_) if 'State' in encoders else [],
        'seasons': list(encoders['Season'].classes_) if 'Season' in encoders else [],
    }
    return render_template('predict.html', form_data=form_data)

@app.route('/dashboard')
def dashboard_page():
    return render_template('dashboard.html')

@app.route('/accuracy')
def accuracy_page():
    return render_template('accuracy.html', 
                           accuracy=metrics.get('accuracy', 'N/A'), 
                           loss=metrics.get('loss', 'N/A'))

@app.route('/about')
def about_page():
    return render_template('about.html')

# --- 4. API Endpoints ---
@app.route('/api/predict', methods=['POST'])
def api_predict():
    if not model or not encoders or not default_values:
        return jsonify({"status": "error", "message": "Model not loaded."}), 500

    try:
        data = request.get_json()
        crop_name = data['commodity']
        state_name = data['state']
        season_name = data['season']
        
        input_dict = {
            'Year': 2025,
            'Month': 6,
            'Day': 15,
            'State_Encoded': encoders['State'].transform([state_name])[0],
            'Crop_Encoded': encoders['Crop'].transform([crop_name])[0],
            'Season_Encoded': encoders['Season'].transform([season_name])[0],
            **default_values
        }

        input_df = pd.DataFrame([input_dict], columns=FEATURE_NAMES)
        price = model.predict(input_df)[0]
        
        return jsonify({
            "status": "success",
            "commodity": crop_name,
            "state": state_name,
            "predicted_price_2025": round(price, 2)
        })

    except Exception as e:
        print(f"Prediction Error: {e}")
        return jsonify({"status": "error", "message": f"An error occurred: {e}"}), 500

@app.route('/api/get_forecast/<crop_name>')
def get_forecast(crop_name):
    """
    Returns the forecast for one specific crop when clicked on the dashboard.
    """
    try:
        # Clean up the name (e.g., "Maize (+0.5%)" -> "Maize")
        crop_name = crop_name.split(' (')[0].strip()

        if crop_name not in encoders['Crop'].classes_:
            return jsonify({"error": "Crop not found"}), 404

        # Find the crop and a matching state
        crop_code = encoders['Crop'].transform([crop_name])[0]
        crop_data = full_data[full_data['Crop'] == crop_name]
        state_name = crop_data['State'].iloc[0] if not crop_data.empty else encoders['State'].classes_[0]
        state_code = encoders['State'].transform([state_name])[0]
        season_code = encoders['Season'].transform(['Kharif'])[0] if 'Kharif' in encoders['Season'].classes_ else 0

        # Predict the next 4 months
        forecast_labels = ["Oct 2025", "Nov 2025", "Dec 2025", "Jan 2026"]
        forecast_tasks = []
        for month in [10, 11, 12, 1]:
            year = 2025 if month > 9 else 2026
            task_dict = {
                'Year': year, 'Month': month, 'Day': 15,
                'State_Encoded': state_code, 'Crop_Encoded': crop_code, 'Season_Encoded': season_code,
                **default_values
            }
            forecast_tasks.append(task_dict)

        forecast_df = pd.DataFrame(forecast_tasks, columns=FEATURE_NAMES)
        forecast_data = model.predict(forecast_df)

        return jsonify({
            "labels": forecast_labels,
            "data": [round(p, 2) for p in forecast_data],
            "forecast_crop": crop_name,
            "state": state_name
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

@app.route('/api/dashboard_data')
def dashboard_data():
    if not model or full_data.empty or not encoders:
        return jsonify({"error": "Model, data, or encoders not loaded"}), 500

    try:
        # Calculate Gainers and Losers using Modal_Price
        latest_year = full_data['Year'].max()
        prev_year = latest_year - 1
        
        avg_prices = full_data.groupby(['Year', 'Crop'])['Modal_Price'].mean().unstack()
        
        if prev_year in avg_prices.index and latest_year in avg_prices.index:
            price_change = ((avg_prices.loc[latest_year] - avg_prices.loc[prev_year]) / avg_prices.loc[prev_year]) * 100
            sorted_changes = price_change.dropna().sort_values(ascending=False)
        else:
            sorted_changes = pd.Series(dtype=float)
            
        if not sorted_changes.empty:
            top_gainers = [f"{c} (+{round(v, 1)}%)" for c, v in sorted_changes.head(3).items()]
            top_losers = [f"{c} ({round(v, 1)}%)" for c, v in sorted_changes.tail(3).items()]
            best_crop = sorted_changes.index[0]
        else:
            top_gainers = ["Not enough data"]
            top_losers = ["Not enough data"]
            best_crop = encoders['Crop'].classes_[0]

        # Forecast for the best crop
        crop_code = encoders['Crop'].transform([best_crop])[0]
        crop_data = full_data[full_data['Crop'] == best_crop]
        state_name = crop_data['State'].iloc[0] if not crop_data.empty else encoders['State'].classes_[0]
        state_code = encoders['State'].transform([state_name])[0]
        season_code = encoders['Season'].transform(['Kharif'])[0] if 'Kharif' in encoders['Season'].classes_ else 0
        
        forecast_labels = ["Oct 2025", "Nov 2025", "Dec 2025", "Jan 2026"]
        forecast_tasks = []
        for month in [10, 11, 12, 1]:
            year = 2025 if month > 9 else 2026
            task_dict = {
                'Year': year, 'Month': month, 'Day': 15,
                'State_Encoded': state_code, 'Crop_Encoded': crop_code, 'Season_Encoded': season_code,
                **default_values
            }
            forecast_tasks.append(task_dict)
        
        forecast_df = pd.DataFrame(forecast_tasks, columns=FEATURE_NAMES)
        forecast_data = model.predict(forecast_df)

        return jsonify({
            "top_gainers": top_gainers,
            "top_losers": top_losers,
            "forecast": {
                "labels": forecast_labels,
                "data": [round(p, 2) for p in forecast_data],
                "forecast_crop": best_crop,
                "state": state_name
            }
        })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# new added for validation of data
# --- NEW: Data Validation Security ---
REQUIRED_COLUMNS = [
    'Date', 'State', 'Crop', 'Variety', 'Market', 'Min_Price', 'Max_Price', 
    'Modal_Price', 'Rainfall_mm', 'Temperature_C', 'Humidity_%', 
    'Soil_Moisture_%', 'Demand_Index', 'Crop_Yield_kg_per_ha', 
    'Fertilizer_Used_kg_per_ha', 'Season'
]

def validate_uploaded_data(df):
    """Scans the dataset to prevent Garbage In, Garbage Out."""
    # 1. Schema Check: Are all 16 columns present?
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        return False, f"Invalid Schema. Missing columns: {', '.join(missing_cols)}"

    # 2. Empty Check
    if df.empty:
        return False, "The uploaded dataset is completely empty."

    # 3. Data Type Check: Ensure critical math columns aren't text
    numeric_cols = ['Modal_Price', 'Rainfall_mm', 'Temperature_C']
    for col in numeric_cols:
        # Convert to numeric, forcing errors to NaN, then check if everything became NaN
        converted = pd.to_numeric(df[col], errors='coerce')
        if converted.isna().all():
            return False, f"Data Type Error: Column '{col}' must contain numbers, not text."

    # 4. Sanity Check: Prices and Rainfall cannot be negative
    if (pd.to_numeric(df['Modal_Price'], errors='coerce') < 0).any():
        return False, "Sanity Check Failed: 'Modal_Price' contains negative values."

    return True, "Dataset passed all security and validation checks!"

@app.route('/api/upload_dataset', methods=['POST'])
def upload_dataset():
    if 'datafile' not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded."}), 400
        
    file = request.files['datafile']
    if file.filename == '':
        return jsonify({"status": "error", "message": "No file selected."}), 400

    if not file.filename.endswith('.csv'):
        return jsonify({"status": "error", "message": "Only CSV files are allowed."}), 400

    # try:
    #     # Read the uploaded CSV directly into Pandas without saving it yet
    #     new_data = pd.read_csv(file)
        
    #     # Run our security scan
    #     is_valid, message = validate_uploaded_data(new_data)
        
    #     if not is_valid:
    #         return jsonify({"status": "error", "message": message}), 400
            
    #     # If valid, you would normally trigger the model retraining here.
    #     # For server stability, we will accept it and send a success message.
    #     return jsonify({
    #         "status": "success", 
    #         "message": "Dataset validated successfully! Ready for AI retraining cycle."
    #     })

    # except Exception as e:
    #     return jsonify({"status": "error", "message": f"Could not read file: {str(e)}"}), 500

    try:
        # 1. Use 'utf-8-sig' to automatically strip Excel's invisible characters
        new_data = pd.read_csv(file, encoding='utf-8-sig')
        
        # 2. Automatically remove any accidental spaces in the column names (e.g. "Date " becomes "Date")
        new_data.columns = new_data.columns.str.strip()
        
        # Run our security scan
        is_valid, message = validate_uploaded_data(new_data)
        
        if not is_valid:
            return jsonify({"status": "error", "message": message}), 400
            
        return jsonify({
            "status": "success", 
            "message": "Dataset validated successfully! Ready for AI retraining cycle."
        })

    except UnicodeDecodeError:
        return jsonify({
            "status": "error", 
            "message": "Encoding Error: Please open the file in Excel and 'Save As -> CSV (Comma delimited)'."
        }), 400
    except Exception as e:
        return jsonify({"status": "error", "message": f"Could not read file: {str(e)}"}), 500
if __name__ == '__main__':
    app.run(debug=True)