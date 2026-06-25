"""
Notebook 5: Model Interpretation & Business Insights
=======================================================
Interpret model predictions and generate business recommendations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from src.model import load_model
from src.utils import get_high_risk_customers, revenue_at_risk

df = pd.read_csv('data/processed/cleaned_data.csv')

# Load model
model = load_model('models/best_model.pkl')

# Risk scoring
high_risk = get_high_risk_customers(df, threshold=0.7)
print(f"High-risk customers (top 30%): {len(high_risk)}")

# Revenue at risk
rev = revenue_at_risk(df)
print(f"\nTotal Monthly Revenue: ${rev['total_monthly_revenue']:,.2f}")
print(f"Revenue at Risk: ${rev['at_risk_revenue']:,.2f} ({rev['revenue_at_risk_pct']:.1f}%)")

# Business recommendations
print("\n=== TOP 10 RETENTION STRATEGIES ===")
strategies = [
    "1. Contract Migration: Offer 20% discount for annual contracts",
    "2. Payment Incentive: Waive fees for automatic payment setup",
    "3. Onboarding Program: Dedicated success manager for 90 days",
    "4. Senior Support: Simplified billing + dedicated support line",
    "5. Security Bundle: Free online security + backup for 6 months",
    "6. Loyalty Rewards: Tenure-based discounts at 12/24/36 months",
    "7. Price Match: Match competitor offers for high-value customers",
    "8. Family Plans: Discounts for customers with dependents",
    "9. Usage Monitoring: Proactive outreach when usage drops",
    "10. Exit Interviews: Collect feedback from churned customers"
]
for s in strategies:
    print(s)
