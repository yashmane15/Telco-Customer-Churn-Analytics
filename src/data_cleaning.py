"""
Data Cleaning Module for Telco Customer Churn Analysis
Handles data loading, cleaning, and preprocessing
"""
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')


def load_data(filepath):
    """Load raw dataset from Excel file."""
    df = pd.read_excel(filepath)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def clean_data(df):
    """
    Clean the Telco customer churn dataset.

    Steps:
    1. Convert Total Charges to numeric
    2. Handle missing Total Charges (new customers)
    3. Drop redundant columns
    4. Standardize categorical values
    """
    df_clean = df.copy()

    # Step 1: Convert Total Charges to numeric
    df_clean['Total Charges'] = pd.to_numeric(df_clean['Total Charges'], errors='coerce')

    # Step 2: Fill missing Total Charges with Monthly Charges (new customers)
    df_clean.loc[df_clean['Total Charges'].isna(), 'Total Charges'] =         df_clean.loc[df_clean['Total Charges'].isna(), 'Monthly Charges']

    # Step 3: Drop redundant columns
    cols_to_drop = ['Count', 'Country', 'State', 'Lat Long', 'Churn Label']
    df_clean = df_clean.drop(columns=cols_to_drop, errors='ignore')

    # Step 4: Create tenure groups
    df_clean['Tenure Group'] = pd.cut(
        df_clean['Tenure Months'],
        bins=[0, 12, 24, 36, 48, 60, 100],
        labels=['0-12', '13-24', '25-36', '37-48', '49-60', '60+']
    )

    # Step 5: Create monthly charge groups
    df_clean['Monthly Charge Group'] = pd.cut(
        df_clean['Monthly Charges'],
        bins=[0, 35, 50, 70, 90, 120],
        labels=['<$35', '$35-50', '$50-70', '$70-90', '$90+']
    )

    print(f"Cleaned dataset: {df_clean.shape[0]} rows, {df_clean.shape[1]} columns")
    return df_clean


def save_cleaned_data(df, filepath):
    """Save cleaned data to CSV."""
    df.to_csv(filepath, index=False)
    print(f"Saved cleaned data to: {filepath}")


if __name__ == '__main__':
    # Example usage
    df = load_data('data/raw/Telco_customer_churn.xlsx')
    df_clean = clean_data(df)
    save_cleaned_data(df_clean, 'data/processed/cleaned_data.csv')
