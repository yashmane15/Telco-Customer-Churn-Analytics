"""
Machine Learning Model Module for Telco Customer Churn Analysis
Trains and evaluates churn prediction models
"""
import pandas as pd
import numpy as np
import pickle
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, 
                             roc_auc_score, roc_curve, precision_recall_curve,
                             f1_score, recall_score, precision_score)
import matplotlib.pyplot as plt
import seaborn as sns


def split_data(df, target_col='Churn Value', test_size=0.2, random_state=42):
    """Split data into train and test sets."""
    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    print(f"Churn rate in train: {y_train.mean():.3f}")
    print(f"Churn rate in test: {y_test.mean():.3f}")

    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    """Scale numerical features."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler


def train_models(X_train, y_train, X_test, y_test):
    """Train multiple models and evaluate."""

    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, 
                                                  random_state=42, class_weight='balanced'),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=200, max_depth=5,
                                                          learning_rate=0.1, random_state=42)
    }

    results = {}

    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training: {name}")
        print(f"{'='*60}")

        # Train
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Metrics
        auc = roc_auc_score(y_test, y_prob)
        f1 = f1_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)

        print(f"AUC-ROC: {auc:.4f}")
        print(f"F1-Score: {f1:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"\nClassification Report:")
        print(classification_report(y_test, y_pred, target_names=['Retained', 'Churned']))

        results[name] = {
            'model': model,
            'auc': auc,
            'f1': f1,
            'recall': recall,
            'precision': precision,
            'y_pred': y_pred,
            'y_prob': y_prob
        }

    return results


def plot_roc_curves(results, y_test, save_path='images/roc_curves.png'):
    """Plot ROC curves for all models."""
    plt.figure(figsize=(10, 8))

    for name, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res['y_prob'])
        plt.plot(fpr, tpr, label=f"{name} (AUC = {res['auc']:.3f})", linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('ROC Curves - Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()


def plot_feature_importance(model, feature_names, model_name, save_path='images/feature_importance.png'):
    """Plot feature importance for tree-based models."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        importances = np.abs(model.coef_[0])

    feat_imp = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(15)

    plt.figure(figsize=(10, 8))
    sns.barplot(data=feat_imp, y='feature', x='importance', palette='viridis')
    plt.title(f'Top 15 Feature Importances - {model_name}', fontsize=14, fontweight='bold')
    plt.xlabel('Importance', fontsize=12)
    plt.ylabel('Feature', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()

    return feat_imp


def save_model(model, filepath):
    """Save trained model to pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)
    print(f"Model saved to: {filepath}")


def load_model(filepath):
    """Load trained model from pickle file."""
    with open(filepath, 'rb') as f:
        model = pickle.load(f)
    print(f"Model loaded from: {filepath}")
    return model


if __name__ == '__main__':
    # Example usage
    df = pd.read_csv('data/processed/ml_features.csv')
    X_train, X_test, y_train, y_test = split_data(df)
    X_train_s, X_test_s, scaler = scale_features(X_train, X_test)

    # Train on scaled data for Logistic Regression, original for tree models
    results = train_models(X_train_s, y_train, X_test_s, y_test)
    plot_roc_curves(results, y_test)

    # Save best model
    best_model = max(results, key=lambda x: results[x]['auc'])
    save_model(results[best_model]['model'], 'models/best_model.pkl')
    save_model(scaler, 'models/scaler.pkl')
