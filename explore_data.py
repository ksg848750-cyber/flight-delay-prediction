import pandas as pd
import numpy as np

df = pd.read_csv('Dataset.csv')

print("--- Column Names ---")
print(df.columns.tolist())

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Missing Values ---")
print(df.isna().sum())

print("\n--- Unique Values in Categorical Columns ---")
cat_cols = ['From', 'To', 'Airline', 'Status', 'weather__hourly__weatherDesc__value', 'Category']
for col in cat_cols:
    if col in df.columns:
        print(f"{col}: {df[col].nunique()} unique values")
        print(df[col].unique()[:10])

print("\n--- Sample Data ---")
print(df.head().to_string())

print("\n--- Descriptive Statistics ---")
print(df.describe().to_string())
