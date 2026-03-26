import pandas as pd
import json

df = pd.read_csv('Dataset.csv')

# Preprocessing to get columns right
df['Used Date'] = pd.to_datetime(df['Used Date'], format='%d-%m-%Y')
df['Month'] = df['Used Date'].dt.month
df['DayOfWeek'] = df['Used Date'].dt.dayofweek
df['Hour'] = (df['SDEP'] // 100) % 24

# 1. Distance by (From, To)
route_distance = df.groupby(['From', 'To'])['Distance'].mean().to_dict()
# Convert tuple keys to strings for JSON
route_distance = {f"{k[0]}_{k[1]}": v for k, v in route_distance.items()}

# 2. Airline stats: Rating, Market Share, OTP Index
airline_stats = df.groupby('Airline')[['Airline Rating', 'Market Share', 'OTP Index', 'Passenger Load Factor']].mean().to_dict('index')

# 3. Airport stats: Rating
airport_stats = df.groupby('From')['Airport Rating'].mean().to_dict()

# 4. Weather stats by Month and Hour
weather_cols = [
    'weather__hourly__windspeedKmph', 'weather__hourly__precipMM', 
    'weather__hourly__humidity', 'weather__hourly__visibility', 
    'weather__hourly__pressure', 'weather__hourly__cloudcover'
]
weather_stats = df.groupby(['Month', 'Hour'])[weather_cols].mean().to_dict('index')
# Convert tuple keys to strings for JSON
weather_stats = {f"{k[0]}_{k[1]}": v for k, v in weather_stats.items()}

# 5. Get unique values for dropdowns
meta = {
    'airports': sorted(df['From'].unique().tolist()),
    'airlines': sorted(df['Airline'].unique().tolist()),
    'weather_desc': df['weather__hourly__weatherDesc__value'].mode()[0] # Use mode as default
}

data_info = {
    'route_distance': route_distance,
    'airline_stats': airline_stats,
    'airport_stats': airport_stats,
    'weather_stats': weather_stats,
    'meta': meta
}

with open('model/data_info.json', 'w') as f:
    json.dump(data_info, f, indent=4)

print("Data info saved to model/data_info.json")
