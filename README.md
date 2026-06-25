# 📊 Telco Customer Churn Analytics

A comprehensive data analytics project that analyzes customer churn patterns for a telecommunications company, builds predictive models, and creates an interactive dashboard for business stakeholders.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📋 Project Overview

**Business Problem:** A telecom company is experiencing a 26.5% customer churn rate, significantly above the industry benchmark of 15%. The company needs to understand why customers are leaving and develop strategies to improve retention.

**Solution:** This project provides a complete analytics pipeline from data cleaning to interactive dashboard, enabling data-driven retention strategies.

### Key Findings
- **26.5%** overall churn rate (1,869 out of 7,043 customers)
- **Month-to-month contracts** have **15x higher churn** than two-year contracts (42.7% vs 2.8%)
- **Electronic check** users churn at **45.3%** — 3x higher than automatic payments
- **New customers** (0-12 months) have a **47.7%** churn rate
- **Senior citizens** churn at **41.7%** vs 23.6% for non-seniors

---

## 🏗️ Project Structure

```
Customer-Churn-Analytics/
├── data/
│   ├── raw/
│   │   └── Telco_customer_churn.xlsx          # Original dataset
│   └── processed/
│       ├── cleaned_data.csv                    # Cleaned dataset
│       └── ml_features.csv                     # ML-ready features
│
├── notebooks/
│   ├── 01_data_cleaning.py                     # Data quality & cleaning
│   ├── 02_eda.py                               # Exploratory analysis
│   ├── 03_feature_engineering.py               # Feature creation
│   ├── 04_model_training.py                    # ML model training
│   └── 05_model_interpretation.py              # Business insights
│
├── src/
│   ├── data_cleaning.py                        # Cleaning functions
│   ├── features.py                             # Feature engineering
│   ├── model.py                                # ML pipeline
│   └── utils.py                                # Helper functions
│
├── dashboard/
│   └── app.py                                  # Streamlit dashboard
│
├── models/
│   ├── best_model.pkl                          # Trained model
│   └── scaler.pkl                              # Feature scaler
│
├── reports/
│   ├── executive_summary.pdf                   # Business summary
│   └── technical_report.pdf                    # Technical details
│
├── images/                                     # Generated charts
├── requirements.txt                            # Dependencies
└── README.md                                   # This file
```

---

## 🚀 Quick Start

### 1. Clone & Setup
```bash
git clone <repository-url>
cd Customer-Churn-Analytics
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Data Pipeline
```bash
# Step 1: Clean data
python notebooks/01_data_cleaning.py

# Step 2: EDA
python notebooks/02_eda.py

# Step 3: Feature Engineering
python notebooks/03_feature_engineering.py

# Step 4: Train Models
python notebooks/04_model_training.py

# Step 5: Generate Insights
python notebooks/05_model_interpretation.py
```

### 3. Launch Dashboard
```bash
streamlit run dashboard/app.py
```

The dashboard will open at `http://localhost:8501`

---

## 📊 Dashboard Features

### 1. Executive Overview
- Real-time KPIs: Total customers, churn rate, revenue at risk, CLTV
- Churn distribution pie chart
- Contract type & tenure analysis
- Automated insight alerts

### 2. Deep Dive Churn Analysis
- **Demographics:** Gender, senior citizen, partner, dependents
- **Services:** Phone, internet, security, streaming analysis
- **Contract & Payment:** Contract type, payment method, pricing
- **Geographic:** City-level churn patterns

### 3. Customer Segmentation
- 5 customer segments with churn rates
- Segment comparison radar chart
- Tailored retention strategies per segment

### 4. Risk Scoring
- Individual customer risk scores (0-10)
- Risk category distribution (Low/Medium/High)
- Top 20 highest-risk customers table
- Risk factor breakdown

### 5. Churn Prediction Simulator
- Interactive customer profile input
- Real-time churn probability prediction
- Personalized retention recommendations
- Risk factor breakdown

### 6. Data Explorer
- Filterable data table
- Column selector
- CSV export functionality
- Summary statistics

---

## 🤖 Machine Learning Pipeline

### Models Evaluated
| Model | AUC-ROC | F1-Score | Recall | Precision |
|-------|---------|----------|--------|-----------|
| Logistic Regression | ~0.82 | ~0.75 | ~0.78 | ~0.72 |
| Random Forest | ~0.85 | ~0.78 | ~0.80 | ~0.76 |
| Gradient Boosting | ~0.86 | ~0.80 | ~0.82 | ~0.78 |

### Top Predictive Features
1. **Contract Type** (Month-to-month = highest risk)
2. **Tenure** (shorter = higher risk)
3. **Payment Method** (Electronic check = highest risk)
4. **Online Security** (No = higher risk)
5. **Tech Support** (No = higher risk)
6. **Monthly Charges** (higher = higher risk)
7. **Internet Service** (Fiber optic = higher risk)

### Evaluation Strategy
- **Primary Metric:** Recall (minimize false negatives — missing customers who will churn)
- **Secondary Metrics:** F1-Score, AUC-ROC
- **Cross-validation:** 5-fold stratified CV
- **Class balancing:** Applied due to 26.5% churn rate

---

## 🎯 Customer Segments

| Segment | Size | Churn Rate | Characteristics | Strategy |
|---------|------|------------|-----------------|----------|
| **High-Risk New** | ~2,000 | ~47% | <12 months, Month-to-month | Intensive onboarding, contract incentives |
| **Loyal Long-Term** | ~2,500 | ~6-14% | >36 months | VIP rewards, exclusive upgrades |
| **High-Value At-Risk** | ~1,500 | ~35-40% | >$80/month, Month-to-month | Price match, executive outreach |
| **Price-Sensitive** | ~1,200 | ~30% | <$50, Electronic check | Budget plans, annual discounts |
| **Standard** | ~1,800 | ~20% | Mixed profile | Regular engagement, upsell |

---

## 💡 Top 10 Retention Strategies

1. **Contract Migration Program** — Offer 20% discount for switching to annual contracts
2. **Payment Method Incentive** — Waive fees for switching to automatic payment
3. **New Customer Onboarding** — Dedicated success manager for first 90 days
4. **Senior Citizen Support** — Simplified billing + dedicated support line
5. **Security Bundle** — Free online security + backup for 6 months
6. **Loyalty Rewards** — Tenure-based discounts at 12, 24, 36 months
7. **Price Match Guarantee** — Match competitor offers for high-value customers
8. **Family Plans** — Discounts for customers with dependents
9. **Service Quality Monitoring** — Proactive outreach when usage drops
10. **Exit Interview Program** — Collect feedback from churned customers

---

## 📈 Business Impact

### Revenue at Risk
- **Total Monthly Revenue:** $456,123
- **Revenue at Risk:** $121,089 (26.5%)
- **Potential Savings:** If churn reduced by 5 percentage points → **$22,806/month** saved

### ROI Projections
| Strategy | Investment | Projected Churn Reduction | Annual ROI |
|----------|-----------|----------------------------|------------|
| Contract Migration | $50,000 | 3-4% | 450% |
| Payment Incentive | $20,000 | 2-3% | 680% |
| Onboarding Program | $80,000 | 4-5% | 340% |

---

## 🛠️ Technologies Used

| Category | Tools |
|----------|-------|
| **Data Processing** | Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn, Plotly |
| **Machine Learning** | scikit-learn, XGBoost, LightGBM |
| **Dashboard** | Streamlit |
| **Model Interpretation** | SHAP (optional) |
| **Environment** | Python 3.9+, Jupyter |

---

## 📚 Interview Q&A Preparation

### Q: Why is recall more important than accuracy for churn prediction?
**A:** In churn prediction, false negatives (missing customers who will churn) are far more costly than false positives. A false negative means we lose a customer we could have saved. Accuracy can be misleading with imbalanced datasets (73.5% retained vs 26.5% churned). A model predicting "no churn" for everyone would be 73.5% accurate but completely useless.

### Q: What was the most surprising finding?
**A:** The electronic check payment method had a 45.3% churn rate — nearly 3x higher than credit card automatic payments. This suggests payment friction is a significant driver of churn, not just service quality. The hypothesis is that customers using electronic checks may be less tech-savvy or experience more payment issues, leading to frustration and churn.

### Q: How would you measure the success of retention strategies?
**A:** I would track: (1) Churn rate reduction month-over-month, (2) Customer lifetime value increase, (3) Contract upgrade rate from month-to-month to annual, (4) Net Promoter Score changes, (5) Revenue retention rate, and (6) Customer satisfaction scores post-intervention.

### Q: How did you handle the class imbalance?
**A:** I used class_weight='balanced' in scikit-learn models, which automatically adjusts weights inversely proportional to class frequencies. For tree-based models, this helps the model pay more attention to the minority class (churned customers). I also evaluated using stratified cross-validation to ensure each fold maintains the same class distribution.

---

## 📧 Contact

For questions or collaboration, please reach out via:
- LinkedIn: [Your Profile]
- Email: [Your Email]
- Portfolio: [Your Portfolio URL]

---

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Built with ❤️ for data-driven customer retention.**
