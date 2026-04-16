"""
Evaluate model performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, roc_auc_score, precision_recall_curve
import joblib
import seaborn as sns
from sklearn.model_selection import train_test_split

from data_preprocessing import load_data, prepare_data

def evaluate_model():
    """Evaluate trained model"""
    
    print("="*60)
    print("Model Evaluation")
    print("="*60)
    
    try:
        # Load model and data
        model = joblib.load('../models/fraud_detection_model.pkl')
        print("✅ Model loaded successfully")
    except:
        print("❌ Model not found! Please run train_model.py first.")
        return
    
    df = load_data()
    X, y, scaler = prepare_data(df)
    
    # Split data
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    # Predict
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Normal', 'Fraud'],
                yticklabels=['Normal', 'Fraud'])
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig('../models/confusion_matrix.png')
    plt.show()
    
    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(10, 8))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.4f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('../models/roc_curve.png')
    plt.show()
    
    print(f"\n✅ Evaluation complete! AUC Score: {auc:.4f}")

if __name__ == "__main__":
    evaluate_model()