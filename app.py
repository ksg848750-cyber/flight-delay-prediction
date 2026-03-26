from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import json
import os
from datetime import datetime

import requests

app = Flask(__name__)

# Load models and metadata
MODEL_DIR = 'model'
reg_model = joblib.load(os.path.join(MODEL_DIR, 'regressor.pkl'))
clf_model = joblib.load(os.path.join(MODEL_DIR, 'classifier.pkl'))
encoders = joblib.load(os.path.join(MODEL_DIR, 'encoders.pkl'))

with open(os.path.join(MODEL_DIR, 'data_info.json'), 'r') as f:
    data_info = json.load(f)

# Airport Coordinates
AIRPORT_COORDS = {
    'BLR': (13.1986, 77.7066),
    'BOM': (19.0896, 72.8656),
    'DEL': (28.5562, 77.1000),
    'CCU': (22.6547, 88.4467),
    'HYD': (17.2403, 78.4294)
}

def get_real_time_weather(airport_code, date_obj, hour):
    """Fetch weather from Open-Meteo API, fallback to historical if unavailable."""
    if airport_code not in AIRPORT_COORDS:
        return None
    
    lat, lon = AIRPORT_COORDS[airport_code]
    # Check if date is within forecast range (next 7 days for free tier typically)
    days_diff = (date_obj.date() - datetime.now().date()).days
    if days_diff < 0 or days_diff > 7:
        return None # Out of real-time forecast range

    try:
        url = f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}&hourly=temperature_2m,relativehumidity_2m,precipitation,surface_pressure,cloudcover,windspeed_10m,visibility&forecast_days=1"
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            # Find the index for the specific hour
            # Date string in API is usually 'YYYY-MM-DDTHH:00'
            target_time_str = f"{date_obj.strftime('%Y-%m-%d')}T{hour:02d}:00"
            if target_time_str in data['hourly']['time']:
                idx = data['hourly']['time'].index(target_time_str)
                return {
                    'wind': data['hourly']['windspeed_10m'][idx],
                    'precip': data['hourly']['precipitation'][idx],
                    'humidity': data['hourly']['relativehumidity_2m'][idx],
                    'visibility': data['hourly']['visibility'][idx] / 1000.0, # Convert to km
                    'pressure': data['hourly']['surface_pressure'][idx],
                    'cloud': data['hourly']['cloudcover'][idx],
                    'temp': data['hourly']['temperature_2m'][idx],
                    'source': 'Open-Meteo API'
                }
    except Exception as e:
        print(f"Weather API Error: {e}")
    
    return None

@app.route('/')
def index():
    airports = data_info['meta']['airports']
    airlines = data_info['meta']['airlines']
    return render_template('index.html', airports=airports, airlines=airlines)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get user input
        from_airport = request.form.get('from_airport')
        to_airport = request.form.get('to_airport')
        airline = request.form.get('airline')
        date_str = request.form.get('date')
        time_str = request.form.get('time')

        # Basic validation
        if not all([from_airport, to_airport, airline, date_str, time_str]):
            return render_template('index.html', error="All fields are required.", 
                                 airports=data_info['meta']['airports'], 
                                 airlines=data_info['meta']['airlines'])

        # Same-city validation
        if from_airport == to_airport:
            return render_template('index.html', error="Error: Departure and Arrival airports must be different.", 
                                 airports=data_info['meta']['airports'], 
                                 airlines=data_info['meta']['airlines'])

        # Parse Date and Time
        date_obj = datetime.strptime(date_str, '%Y-%m-%d')
        month = date_obj.month
        day_of_week = date_obj.weekday()
        
        # Parse Time
        time_parts = time_str.split(':')
        hour = int(time_parts[0])

        # Infer features using historical averages
        route_key = f"{from_airport}_{to_airport}"
        distance = data_info['route_distance'].get(route_key, np.mean(list(data_info['route_distance'].values())))
        
        airline_stats = data_info['airline_stats'].get(airline, {})
        pass_load = airline_stats.get('Passenger Load Factor', 70.0)
        airline_rating = airline_stats.get('Airline Rating', 3.5)
        market_share = airline_stats.get('Market Share', 10.0)
        otp_index = airline_stats.get('OTP Index', 80.0)
        
        airport_rating = data_info['airport_stats'].get(from_airport, 3.5)
        
        # WEATHER LOGIC: Try API first, then fallback to historical
        weather_data = get_real_time_weather(from_airport, date_obj, hour)
        weather_source = "Historical Data"
        
        if weather_data:
            wind = weather_data['wind']
            precip = weather_data['precip']
            humidity = weather_data['humidity']
            visibility = weather_data['visibility']
            pressure = weather_data['pressure']
            cloud = weather_data['cloud']
            weather_source = "Live API"
        else:
            weather_key = f"{month}_{hour}"
            weather_stats = data_info['weather_stats'].get(weather_key, {})
            wind = weather_stats.get('weather__hourly__windspeedKmph', 10.0)
            precip = weather_stats.get('weather__hourly__precipMM', 0.0)
            humidity = weather_stats.get('weather__hourly__humidity', 50.0)
            visibility = weather_stats.get('weather__hourly__visibility', 10.0)
            pressure = weather_stats.get('weather__hourly__pressure', 1010.0)
            cloud = weather_stats.get('weather__hourly__cloudcover', 20.0)

        # Prepare features for model
        input_df = pd.DataFrame([{
            'From': from_airport, 
            'To': to_airport, 
            'Airline': airline, 
            'Month': month, 
            'DayOfWeek': day_of_week, 
            'Hour': hour, 
            'Distance': distance, 
            'Passenger Load Factor': pass_load, 
            'Airline Rating': airline_rating, 
            'Airport Rating': airport_rating, 
            'Market Share': market_share, 
            'OTP Index': otp_index,
            'weather__hourly__windspeedKmph': wind, 
            'weather__hourly__precipMM': precip, 
            'weather__hourly__humidity': humidity, 
            'weather__hourly__visibility': visibility, 
            'weather__hourly__pressure': pressure, 
            'weather__hourly__cloudcover': cloud
        }])

        # Encode categorical features
        for col in ['From', 'To', 'Airline']:
            if col in encoders:
                input_df[col] = encoders[col].transform(input_df[col])

        # Generate predictions
        expected_delay = reg_model.predict(input_df)[0]
        delay_prob = clf_model.predict_proba(input_df)[0][1] * 100
        
        confidence = 100 - abs(50 - delay_prob) * 0.5

        # Result data
        result = {
            'expected_delay': round(max(0, expected_delay), 1),
            'delay_probability': round(delay_prob, 1),
            'confidence': round(min(100, max(0, confidence)), 1),
            'weather_summary': f"{data_info['meta']['weather_desc']} ({weather_source})",
            'distance': round(distance, 1),
            'otp_index': round(otp_index, 1),
            'airline': airline,
            'from_airport': from_airport,
            'to_airport': to_airport
        }

        return render_template('result.html', result=result)

    except Exception as e:
        return render_template('index.html', error=f"Prediction failed: {str(e)}", 
                             airports=data_info['meta']['airports'], 
                             airlines=data_info['meta']['airlines'])

@app.route('/train')
def train_route():
    try:
        from model.train_model import train
        train()
        return "Model retrained successfully!"
    except Exception as e:
        return f"Training failed: {str(e)}"

if __name__ == '__main__':
    app.run(debug=True, port=5000)
