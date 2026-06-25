"""
Feature Engineering Module for Telco Customer Churn Analysis
Creates new features for ML model
"""
import pandas as pd
import numpy as np


def create_features(df):
    """
    Create engineered features for churn prediction.

    New Features:
    - avg_monthly_spend: Total Charges / Tenure
    - service_count: Number of services subscribed
    - contract_loyalty: Commitment score based on contract type
    - is_high_value: High-value customer flag
    - risk_score: Combined risk factors
    - has_family: Has partner or dependents
    - is_new_customer: Tenure < 12 months
    - is_paperless_auto: Paperless + automatic payment
    """
    df = df.copy()

    # 1. Average monthly spend
    df['avg_monthly_spend'] = df['Total Charges'] / (df['Tenure Months'] + 1)

    # 2. Service count (number of "Yes" services)
    service_cols = ['Online Security', 'Online Backup', 'Device Protection',
                    'Tech Support', 'Streaming TV', 'Streaming Movies']
    df['service_count'] = df[service_cols].apply(
        lambda row: sum(1 for val in row if val == 'Yes'), axis=1
    )

    # 3. Contract loyalty score
    contract_map = {'Month-to-month': 0, 'One year': 0.5, 'Two year': 1.0}
    df['contract_loyalty'] = df['Contract'].map(contract_map)

    # 4. High-value customer flag
    df['is_high_value'] = (
        (df['Monthly Charges'] > 80) & (df['Tenure Months'] > 24)
    ).astype(int)

    # 5. Risk score (composite)
    risk_score = 0
    risk_score += (df['Contract'] == 'Month-to-month').astype(int) * 3
    risk_score += (df['Tenure Months'] < 12).astype(int) * 2
    risk_score += (df['Payment Method'] == 'Electronic check').astype(int) * 2
    risk_score += (df['Internet Service'] == 'Fiber optic').astype(int) * 1
    risk_score += (df['Online Security'] == 'No').astype(int) * 1
    risk_score += (df['Tech Support'] == 'No').astype(int) * 1
    risk_score += (df['Senior Citizen'] == 'Yes').astype(int) * 1
    risk_score += (df['Partner'] == 'No').astype(int) * 1
    df['risk_score'] = risk_score

    # 6. Has family (partner or dependents)
    df['has_family'] = (
        (df['Partner'] == 'Yes') | (df['Dependents'] == 'Yes')
    ).astype(int)

    # 7. New customer flag
    df['is_new_customer'] = (df['Tenure Months'] < 12).astype(int)

    # 8. Paperless + automatic payment (lower risk)
    auto_payments = ['Bank transfer (automatic)', 'Credit card (automatic)']
    df['is_paperless_auto'] = (
        (df['Paperless Billing'] == 'Yes') & 
        (df['Payment Method'].isin(auto_payments))
    ).astype(int)

    # 9. Internet service type encoded
    internet_map = {'DSL': 1, 'Fiber optic': 2, 'No': 0}
    df['internet_type_encoded'] = df['Internet Service'].map(internet_map)

    # 10. CLTV per month
    df['cltv_per_month'] = df['CLTV'] / (df['Tenure Months'] + 1)

    print(f"Created {10} new features. Total columns: {df.shape[1]}")
    return df


def prepare_ml_features(df):
    """
    Prepare features for machine learning.
    Encode categorical variables and select relevant features.
    """
    df_ml = df.copy()

    # Binary encoding for Yes/No columns
    binary_cols = ['Gender', 'Senior Citizen', 'Partner', 'Dependents',
                   'Phone Service', 'Paperless Billing']
    for col in binary_cols:
        df_ml[col] = (df_ml[col] == 'Yes').astype(int)

    # One-hot encoding for multi-category columns
    cat_cols = ['Contract', 'Payment Method', 'Internet Service',
                'Multiple Lines', 'Online Security', 'Online Backup',
                'Device Protection', 'Tech Support', 'Streaming TV',
                'Streaming Movies']

    df_ml = pd.get_dummies(df_ml, columns=cat_cols, drop_first=True)

    # Drop non-ML columns
    drop_cols = ['CustomerID', 'City', 'Zip Code', 'Latitude', 'Longitude',
                 'Churn Reason', 'Tenure Group', 'Monthly Charge Group']
    df_ml = df_ml.drop(columns=drop_cols, errors='ignore')

    return df_ml


if __name__ == '__main__':
    # Example usage
    df = pd.read_csv('data/processed/cleaned_data.csv')
    df = create_features(df)
    df_ml = prepare_ml_features(df)
    df_ml.to_csv('data/processed/ml_features.csv', index=False)
