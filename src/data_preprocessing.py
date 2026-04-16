"""
Data preprocessing for credit card fraud detection
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def load_data(filepath='../data/creditcard.csv'):
    """Load the credit card dataset"""
    df = pd.read_csv(filepath)
    print(f"Data loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df

def prepare_data(df):
    """Prepare features and target"""
    X = df.drop('Class', axis=1)
    y = df['Class']
    
    # Scale Amount and Time
    scaler = StandardScaler()
    X['Amount_scaled'] = scaler.fit_transform(X[['Amount']])
    X['Time_scaled'] = scaler.fit_transform(X[['Time']])
    X = X.drop(['Amount', 'Time'], axis=1)
    
    return X, y, scaler

def get_class_distribution(y):
    """Get class distribution"""
    fraud = y.sum()
    normal = len(y) - fraud
    return normal, fraud, (fraud/len(y))*100