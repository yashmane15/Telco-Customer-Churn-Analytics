"""
Notebook 4: Model Training & Evaluation
========================================
Train and compare multiple ML models for churn prediction.
"""

import pandas as pd
from src.model import split_data, scale_features, train_models, plot_roc_curves, plot_feature_importance, save_model

df = pd.read_csv('data/processed/ml_features.csv')

# Split and scale
X_train, X_test, y_train, y_test = split_data(df)
X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

# Train models
results = train_models(X_train_s, y_train, X_test_s, y_test)

# Plot results
plot_roc_curves(results, y_test)

# Feature importance (Random Forest)
rf_model = results['Random Forest']['model']
feat_imp = plot_feature_importance(rf_model, X_train.columns, 'Random Forest')
print("\nTop 10 Important Features:")
print(feat_imp.head(10))

# Save best model
best = max(results, key=lambda x: results[x]['auc'])
print(f"\nBest Model: {best} (AUC = {results[best]['auc']:.4f})")

save_model(results[best]['model'], 'models/best_model.pkl')
save_model(scaler, 'models/scaler.pkl')
