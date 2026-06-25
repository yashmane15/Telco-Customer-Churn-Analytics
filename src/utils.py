"""
Utility Functions for Telco Customer Churn Analysis
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def calculate_churn_rate(df, group_col, target_col='Churn Value'):
    """Calculate churn rate by group."""
    result = df.groupby(group_col)[target_col].agg(['count', 'sum', 'mean']).reset_index()
    result['churn_rate'] = result['mean'] * 100
    result = result.rename(columns={'count': 'total_customers', 'sum': 'churned_customers'})
    return result.sort_values('churn_rate', ascending=False)


def plot_churn_by_category(df, col, title, save_path=None):
    """Plot churn rate by categorical variable."""
    churn_data = calculate_churn_rate(df, col)

    plt.figure(figsize=(10, 6))
    colors = ['#e74c3c' if rate > 30 else '#f39c12' if rate > 20 else '#2ecc71' 
              for rate in churn_data['churn_rate']]

    bars = plt.bar(churn_data[col], churn_data['churn_rate'], color=colors, edgecolor='black')
    plt.ylabel('Churn Rate (%)', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.xticks(rotation=45, ha='right')

    for bar, rate in zip(bars, churn_data['churn_rate']):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                f'{rate:.1f}%', ha='center', fontsize=11, fontweight='bold')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    return churn_data


def get_high_risk_customers(df, threshold=0.7):
    """Identify high-risk customers based on risk score."""
    if 'risk_score' not in df.columns:
        raise ValueError("Risk score not calculated. Run feature engineering first.")

    max_risk = df['risk_score'].max()
    high_risk = df[df['risk_score'] / max_risk >= threshold]
    return high_risk


def revenue_at_risk(df, churned_col='Churn Value', charge_col='Monthly Charges'):
    """Calculate monthly revenue at risk from churned customers."""
    churned = df[df[churned_col] == 1]
    total_revenue = df[charge_col].sum()
    at_risk_revenue = churned[charge_col].sum()

    return {
        'total_monthly_revenue': total_revenue,
        'at_risk_revenue': at_risk_revenue,
        'revenue_at_risk_pct': (at_risk_revenue / total_revenue) * 100
    }


def generate_customer_segment(df):
    """Assign customer segment based on features."""
    def segment(row):
        if row['Tenure Months'] < 12 and row['Contract'] == 'Month-to-month':
            return 'High-Risk New'
        elif row['Tenure Months'] > 36:
            return 'Loyal Long-Term'
        elif row['Monthly Charges'] > 80 and row['Contract'] == 'Month-to-month':
            return 'High-Value At-Risk'
        elif row['Monthly Charges'] < 50 and row['Payment Method'] == 'Electronic check':
            return 'Price-Sensitive'
        else:
            return 'Standard'

    df['segment'] = df.apply(segment, axis=1)
    return df


if __name__ == '__main__':
    print("Utility functions loaded successfully.")
