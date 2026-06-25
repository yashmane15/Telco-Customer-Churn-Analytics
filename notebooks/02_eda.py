"""
Notebook 2: Exploratory Data Analysis
======================================
Comprehensive EDA for Telco Customer Churn dataset.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

plt.style.use('seaborn-v0_8-whitegrid')
df = pd.read_csv('data/processed/cleaned_data.csv')

# 1. Churn Overview
churn_rate = df['Churn Value'].mean() * 100
print(f"Overall Churn Rate: {churn_rate:.2f}%")

# 2. Demographics
for col in ['Gender', 'Senior Citizen', 'Partner', 'Dependents']:
    print(f"\n{col}:")
    print(df.groupby(col)['Churn Value'].mean() * 100)

# 3. Contract & Payment
print("\nContract Type:")
print(df.groupby('Contract')['Churn Value'].mean() * 100)
print("\nPayment Method:")
print(df.groupby('Payment Method')['Churn Value'].mean() * 100)

# 4. Tenure analysis
df['Tenure Group'] = pd.cut(df['Tenure Months'], bins=[0,12,24,36,48,60,100],
                              labels=['0-12','13-24','25-36','37-48','49-60','60+'])
print("\nTenure Groups:")
print(df.groupby('Tenure Group')['Churn Value'].mean() * 100)

# 5. Correlation heatmap
num_cols = ['Tenure Months', 'Monthly Charges', 'Total Charges', 'Churn Score', 'CLTV', 'Churn Value']
corr = df[num_cols].corr()
plt.figure(figsize=(8,6))
sns.heatmap(corr, annot=True, cmap='RdBu_r', center=0)
plt.title('Correlation Matrix')
plt.tight_layout()
plt.savefig('images/correlation_heatmap.png', dpi=150)
plt.show()

print("\nEDA Complete! Check images/ folder for visualizations.")
