"""
Make predictions with trained model
"""

import pandas as pd
import numpy as np
import joblib

def load_model():
    """Load trained model and scaler"""
    model = joblib.load('../models/fraud_detection_model.pkl')
    scaler = joblib.load('../models/scaler.pkl')
    return model, scaler

def predict_transaction(amount, time, features):
    """
    Predict if a transaction is fraudulent
    
    Parameters:
    amount: transaction amount
    time: transaction time in seconds
    features: V1-V28 features as list
    
    Returns:
    prediction: 0 (normal) or 1 (fraud)
    probability: fraud probability
    """
    model, scaler = load_model()
    
    # Prepare input
    input_data = features.copy()
    input_data.append(amount)
    input_data.append(time)
    
    # Scale amount and time
    input_array = np.array(input_data).reshape(1, -1)
    
    # Predict
    prediction = model.predict(input_array)[0]
    probability = model.predict_proba(input_array)[0][1]
    
    return prediction, probability

if __name__ == "__main__":
    # Example usage
    print("Fraud Detection Prediction System")
    print("="*40)
    
    try:
        # Load model
        model, scaler = load_model()
        print("✅ Model loaded successfully")
        
        # Example prediction (using random V features)
        sample_features = [0] * 28  # Placeholder for V1-V28
        amount = 100.0
        time = 50000
        
        pred, prob = predict_transaction(amount, time, sample_features)
        print(f"\nSample Transaction:")
        print(f"Amount: ${amount}")
        print(f"Prediction: {'🚨 FRAUD' if pred == 1 else '✅ NORMAL'}")
        print(f"Fraud Probability: {prob:.4f}")
    except:
        print("❌ Model not found. Please run train_model.py first!")