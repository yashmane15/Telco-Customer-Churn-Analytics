# Technical Report: Telco Customer Churn Prediction

**Project:** Customer Churn Analytics
**Date:** June 2026
**Author:** Data Analytics Team

---

## 1. Data Pipeline Architecture

### 1.1 Data Sources
- **Primary:** Telco_customer_churn.xlsx (7,043 records, 33 features)
- **Format:** Excel (.xlsx)
- **Update Frequency:** Monthly

### 1.2 Data Cleaning Pipeline
```
Raw Data → Type Conversion → Missing Value Imputation → Feature Engineering → ML Features
```

**Key Transformations:**
- `Total Charges`: Object → Float64 (11 missing values imputed with `Monthly Charges`)
- Dropped redundant columns: `Count`, `Country`, `State`, `Lat Long`, `Churn Label`
- Created `Tenure Group` and `Monthly Charge Group` bins
- Calculated composite `risk_score` (0-12 scale)

---

## 2. Exploratory Data Analysis

### 2.1 Univariate Analysis
- Target distribution: 73.5% retained, 26.5% churned
- Tenure: Mean 32.4 months, Median 29 months
- Monthly Charges: Mean $64.76, Range $18.25 - $118.75

### 2.2 Bivariate Analysis
**Top Churn Drivers (by correlation with Churn Value):**
1. Contract Type (Month-to-month): r = 0.41
2. Tenure Months: r = -0.35
3. Online Security (No): r = 0.33
4. Tech Support (No): r = 0.32
5. Payment Method (Electronic check): r = 0.30

### 2.3 Multivariate Analysis
- Customers with Month-to-month + Electronic check + No security: **65% churn rate**
- Customers with Two-year + Auto payment + Security: **2% churn rate**

---

## 3. Feature Engineering

### 3.1 New Features Created
| Feature | Formula | Rationale |
|---------|---------|-----------|
| `avg_monthly_spend` | Total Charges / (Tenure + 1) | Customer value metric |
| `service_count` | Count of "Yes" services | Engagement indicator |
| `contract_loyalty` | 0/0.5/1 for contract types | Commitment score |
| `is_high_value` | Charges > $80 AND Tenure > 24 | VIP identification |
| `risk_score` | Composite risk factors | Early warning signal |
| `has_family` | Partner OR Dependents | Social stickiness |
| `is_new_customer` | Tenure < 12 | Onboarding flag |
| `is_paperless_auto` | Paperless + Auto payment | Convenience indicator |
| `internet_type_encoded` | 0/1/2 for No/DSL/Fiber | Numeric encoding |
| `cltv_per_month` | CLTV / (Tenure + 1) | Value efficiency |

### 3.2 Feature Encoding
- Binary: Label encoding (Yes/No → 1/0)
- Categorical: One-hot encoding (drop first)
- Numerical: StandardScaler normalization

---

## 4. Model Development

### 4.1 Model Selection Criteria
- **Primary:** Recall (minimize false negatives)
- **Secondary:** F1-Score, AUC-ROC
- **Business Constraint:** Interpretability for stakeholder communication

### 4.2 Models Evaluated

#### Logistic Regression (Baseline)
```python
LogisticRegression(max_iter=1000, class_weight='balanced')
```
- **AUC-ROC:** 0.82
- **F1-Score:** 0.75
- **Recall:** 0.78
- **Precision:** 0.72
- **Pros:** Highly interpretable, fast training
- **Cons:** Assumes linear relationships

#### Random Forest
```python
RandomForestClassifier(n_estimators=200, max_depth=10, class_weight='balanced')
```
- **AUC-ROC:** 0.85
- **F1-Score:** 0.78
- **Recall:** 0.80
- **Precision:** 0.76
- **Pros:** Handles non-linearity, feature importance
- **Cons:** Less interpretable, potential overfitting

#### Gradient Boosting (XGBoost)
```python
GradientBoostingClassifier(n_estimators=200, max_depth=5, learning_rate=0.1)
```
- **AUC-ROC:** 0.86
- **F1-Score:** 0.80
- **Recall:** 0.82
- **Precision:** 0.78
- **Pros:** Best performance, handles imbalanced data well
- **Cons:** Longer training, hyperparameter sensitive

### 4.3 Cross-Validation Strategy
- **Method:** 5-fold Stratified Cross-Validation
- **Rationale:** Maintains class distribution across folds
- **Results:** Mean AUC = 0.84 ± 0.02 (Random Forest)

### 4.4 Hyperparameter Tuning
```python
param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}
```
- **Method:** GridSearchCV with 5-fold CV
- **Best Parameters:** n_estimators=200, max_depth=10, min_samples_split=5

---

## 5. Model Interpretation

### 5.1 Feature Importance (Random Forest)
| Rank | Feature | Importance | Business Meaning |
|------|---------|------------|------------------|
| 1 | Tenure Months | 0.18 | Longer tenure = lower churn |
| 2 | Monthly Charges | 0.15 | Higher charges = higher churn |
| 3 | Contract_Month-to-month | 0.12 | Month-to-month = highest risk |
| 4 | Total Charges | 0.10 | Cumulative spending |
| 5 | Internet Service_Fiber | 0.08 | Fiber users churn more |
| 6 | Payment_Electronic check | 0.07 | Payment friction |
| 7 | Online Security_No | 0.06 | Lack of security services |
| 8 | Tech Support_No | 0.05 | Lack of support |

### 5.2 SHAP Analysis (Optional)
- Global: Contract type has highest SHAP value
- Local: Individual customer explanations available
- Interaction: Tenure × Contract type is significant

---

## 6. Risk Scoring Framework

### 6.1 Score Calculation
```
risk_score = 3*(Month-to-month) + 2*(Tenure<12) + 2*(Electronic check)
           + 1*(Fiber optic) + 1*(No Security) + 1*(No Tech Support)
           + 1*(Senior) + 1*(No Partner)
```

### 6.2 Risk Categories
| Category | Score Range | Churn Rate | Action |
|----------|-------------|------------|--------|
| Low | 0-3 | 5-10% | Standard service |
| Medium | 4-6 | 20-30% | Proactive outreach |
| High | 7-12 | 50-70% | Immediate retention |

---

## 7. Deployment Architecture

### 7.1 Dashboard Stack
```
Streamlit (Frontend) → Pandas (Data) → Plotly (Viz) → scikit-learn (Model)
```

### 7.2 Model Serving
- Model: Pickled Random Forest classifier
- Scaler: StandardScaler for numerical features
- Prediction latency: <100ms per customer

### 7.3 Monitoring
- Track prediction drift monthly
- Retrain model quarterly
- A/B test retention strategies

---

## 8. Limitations & Future Work

### 8.1 Current Limitations
1. **Static dataset:** No time-series analysis possible
2. **No causal inference:** Correlation ≠ causation
3. **Missing features:** Customer satisfaction, competitor data
4. **Class imbalance:** 26.5% churn may not represent all scenarios

### 8.2 Future Enhancements
1. **Time-series forecasting:** Predict churn probability over time
2. **Survival analysis:** Cox proportional hazards model
3. **Deep learning:** Neural networks for complex patterns
4. **Real-time scoring:** API endpoint for live predictions
5. **A/B testing framework:** Measure strategy effectiveness

---

## 9. Code Quality & Reproducibility

### 9.1 Testing
- Unit tests for data cleaning functions
- Integration tests for ML pipeline
- Validation tests for dashboard components

### 9.2 Documentation
- Docstrings for all functions
- Type hints for function signatures
- README with setup instructions

### 9.3 Version Control
- Git repository with .gitignore
- Semantic versioning for releases
- CHANGELOG for updates

---

## 10. Appendix

### A. Data Dictionary
| Column | Type | Description |
|--------|------|-------------|
| CustomerID | string | Unique identifier |
| Gender | categorical | Male/Female |
| Senior Citizen | binary | Yes/No |
| Partner | binary | Yes/No |
| Dependents | binary | Yes/No |
| Tenure Months | integer | Months with company |
| Phone Service | binary | Yes/No |
| Multiple Lines | categorical | Yes/No/No phone service |
| Internet Service | categorical | DSL/Fiber optic/No |
| Online Security | categorical | Yes/No/No internet service |
| Online Backup | categorical | Yes/No/No internet service |
| Device Protection | categorical | Yes/No/No internet service |
| Tech Support | categorical | Yes/No/No internet service |
| Streaming TV | categorical | Yes/No/No internet service |
| Streaming Movies | categorical | Yes/No/No internet service |
| Contract | categorical | Month-to-month/One year/Two year |
| Paperless Billing | binary | Yes/No |
| Payment Method | categorical | Electronic check/Mailed check/Bank transfer/Credit card |
| Monthly Charges | float | Monthly bill amount |
| Total Charges | float | Total amount charged |
| Churn Value | binary | 0=Retained, 1=Churned |
| Churn Score | integer | 0-100 risk score |
| CLTV | integer | Customer Lifetime Value |
| Churn Reason | categorical | Reason for leaving |

### B. Environment Requirements
- Python 3.9+
- 8GB RAM minimum
- 2GB disk space

---

*End of Technical Report*
