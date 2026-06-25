"""
Notebook 1: Data Cleaning & Quality Check
============================================
This notebook demonstrates the data cleaning process for the Telco Customer Churn dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_excel('data/raw/Telco_customer_churn.xlsx')
print(f"Dataset shape: {df.shape}")
print(f"
Columns: {df.columns.tolist()}")

# Data quality check
print("\n=== MISSING VALUES ===")
missing = df.isnull().sum()
print(missing[missing > 0])

print("\n=== DUPLICATE CHECK ===")
print(f"Duplicate rows: {df.duplicated().sum()}")
print(f"Duplicate CustomerIDs: {df['CustomerID'].duplicated().sum()}")

print("\n=== DATA TYPES ===")
print(df.dtypes)

print("\n=== UNIQUE VALUES ===")
for col in df.columns:
    unique = df[col].nunique()
    if unique <= 10:
        print(f"{col}: {unique} unique -> {df[col].unique()}")
    else:
        print(f"{col}: {unique} unique values")

# Clean data
df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
df.loc[df['Total Charges'].isna(), 'Total Charges'] = df.loc[df['Total Charges'].isna(), 'Monthly Charges']
df = df.drop(columns=['Count', 'Country', 'State', 'Lat Long', 'Churn Label'])

print("\n=== CLEANED DATA ===")
print(f"Shape: {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")

# Save
df.to_csv('data/processed/cleaned_data.csv', index=False)
print("\nCleaned data saved!")
