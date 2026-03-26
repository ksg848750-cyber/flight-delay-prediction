import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import joblib
import os

def train():
    # Load dataset
    df = pd.read_csv('Dataset.csv')

    # Feature Engineering
    df['Used Date'] = pd.to_datetime(df['Used Date'], format='%d-%m-%Y')
    df['Month'] = df['Used Date'].dt.month
    df['DayOfWeek'] = df['Used Date'].dt.dayofweek
    df['Hour'] = (df['SDEP'] // 100) % 24

    # Target variables
    df['IsDelayed'] = (df['Arrival Delay'] > 0).astype(int)
    
    # Features to use
    features = [
        'From', 'To', 'Airline', 'Month', 'DayOfWeek', 'Hour', 
        'Distance', 'Passenger Load Factor', 'Airline Rating', 
        'Airport Rating', 'Market Share', 'OTP Index',
        'weather__hourly__windspeedKmph', 'weather__hourly__precipMM', 
        'weather__hourly__humidity', 'weather__hourly__visibility', 
        'weather__hourly__pressure', 'weather__hourly__cloudcover'
    ]
    
    X = df[features].copy()
    y_reg = df['Arrival Delay']
    y_clf = df['IsDelayed']

    # Encoding categorical features
    encoders = {}
    for col in ['From', 'To', 'Airline']:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col])
        encoders[col] = le

    # Split data
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )

    # Train Regressor
    reg_model = RandomForestRegressor(n_estimators=100, random_state=42)
    reg_model.fit(X_train, y_reg_train)

    # Train Classifier
    clf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    clf_model.fit(X_train, y_clf_train)

    # Save models and encoders
    if not os.path.exists('model'):
        os.makedirs('model')
        
    joblib.dump(reg_model, 'model/regressor.pkl')
    joblib.dump(clf_model, 'model/classifier.pkl')
    joblib.dump(encoders, 'model/encoders.pkl')
    
    print("Models and encoders saved to model/")

if __name__ == "__main__":
    train()
