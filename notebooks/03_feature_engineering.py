"""
Notebook 3: Feature Engineering
=================================
Create new features for machine learning models.
"""

import pandas as pd
import numpy as np
from src.features import create_features, prepare_ml_features

df = pd.read_csv('data/processed/cleaned_data.csv')

# Create features
df = create_features(df)
print("New features created:")
new_features = ['avg_monthly_spend', 'service_count', 'contract_loyalty', 
                'is_high_value', 'risk_score', 'has_family', 'is_new_customer',
                'is_paperless_auto', 'internet_type_encoded', 'cltv_per_month']
for f in new_features:
    print(f"  {f}: {df[f].describe().round(2).to_dict()}")

# Prepare ML features
df_ml = prepare_ml_features(df)
print(f"\nML-ready dataset: {df_ml.shape}")
print(f"Target distribution: {df_ml['Churn Value'].value_counts().to_dict()}")

# Save
df_ml.to_csv('data/processed/ml_features.csv', index=False)
print("\nML features saved!")
