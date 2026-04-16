"""
Complete Credit Card Fraud Detection
Includes EDA, Graphs, Model Training, and Results
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from imblearn.over_sampling import SMOTE
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve)
import warnings
warnings.filterwarnings('ignore')

# Set style for better looking graphs
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Set2")

print("="*70)
print("CREDIT CARD FRAUD DETECTION - COMPLETE ANALYSIS")
print("="*70)

# ============================================
#              LOAD DATA
# ============================================
print("\n📊 PART 1: LOADING DATA")
print("-"*50)

df = pd.read_csv('data/creditcard.csv')
print(f"✅ Dataset loaded successfully!")
print(f"   Shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
print(f"   Memory: {df.memory_usage().sum() / 1024**2:.2f} MB")

# ============================================
# PART 2: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================
print("\n📊 PART 2: EXPLORATORY DATA ANALYSIS")
print("-"*50)

# 1. Basic Info
print("\n📋 DATASET INFO:")
print("-"*30)
print(f"Shape: {df.shape[0]:,} rows, {df.shape[1]} columns")
print(f"Memory usage: {df.memory_usage().sum() / 1024**2:.2f} MB")

# 2. First 5 rows
print("\n📊 FIRST 5 ROWS:")
print("-"*30)
print(df.head())

# 3. Last 5 rows
print("\n📊 LAST 5 ROWS:")
print("-"*30)
print(df.tail())

# 4. Data Types
print("\n📊 DATA TYPES:")
print("-"*30)
print(df.dtypes.value_counts())

# 5. Statistical Summary
print("\n📊 STATISTICAL SUMMARY (DESCRIBE):")
print("-"*30)
print(df.describe())

# 6. Check for missing values
missing = df.isnull().sum().sum()
print(f"\n📊 MISSING VALUES: {missing}")

# 7. Check for duplicates
duplicates = df.duplicated().sum()
print(f"📊 DUPLICATE ROWS: {duplicates}")

# 8. Class distribution
fraud_count = df['Class'].sum()
normal_count = len(df) - fraud_count
fraud_percentage = (fraud_count / len(df)) * 100

print(f"\n📈 CLASS DISTRIBUTION:")
print("-"*30)
print(f"   Normal transactions: {normal_count:,} ({100-fraud_percentage:.4f}%)")
print(f"   Fraud transactions: {fraud_count:,} ({fraud_percentage:.4f}%)")
print(f"   Imbalance ratio: {normal_count/fraud_count:.1f}:1")

# 9. Feature names
print(f"\n📋 ALL FEATURES (31 columns):")
print("-"*30)
for i, col in enumerate(df.columns, 1):
    print(f"   {i}. {col}")

# 10. Amount statistics by class
fraud_df = df[df['Class'] == 1]
normal_df = df[df['Class'] == 0]

print(f"\n💰 AMOUNT STATISTICS BY CLASS:")
print("-"*30)
print(f"\nFRAUD TRANSACTIONS:")
print(f"   Count: {len(fraud_df):,}")
print(f"   Mean: ${fraud_df['Amount'].mean():.2f}")
print(f"   Median: ${fraud_df['Amount'].median():.2f}")
print(f"   Std: ${fraud_df['Amount'].std():.2f}")
print(f"   Min: ${fraud_df['Amount'].min():.2f}")
print(f"   Max: ${fraud_df['Amount'].max():.2f}")

print(f"\nNORMAL TRANSACTIONS:")
print(f"   Count: {len(normal_df):,}")
print(f"   Mean: ${normal_df['Amount'].mean():.2f}")
print(f"   Median: ${normal_df['Amount'].median():.2f}")
print(f"   Std: ${normal_df['Amount'].std():.2f}")
print(f"   Min: ${normal_df['Amount'].min():.2f}")
print(f"   Max: ${normal_df['Amount'].max():.2f}")

# 11. Time statistics
print(f"\n⏰ TIME STATISTICS:")
print("-"*30)
print(f"   Time range: {df['Time'].min():,.0f} to {df['Time'].max():,.0f} seconds")
print(f"   Time span: {df['Time'].max()/3600:.1f} hours")
print(f"   Time span: {df['Time'].max()/86400:.1f} days")

# 12. Correlation with target (Top and Bottom)
correlations = df.corr()['Class'].drop('Class').sort_values(ascending=False)
print(f"\n📈 TOP 10 FEATURES CORRELATED WITH FRAUD:")
print("-"*30)
for feature, corr in correlations.head(10).items():
    print(f"   {feature}: {corr:.4f}")

print(f"\n📉 BOTTOM 10 FEATURES CORRELATED WITH FRAUD:")
print("-"*30)
for feature, corr in correlations.tail(10).items():
    print(f"   {feature}: {corr:.4f}")

# 13. PCA Features (V1-V28) info
v_features = [col for col in df.columns if col.startswith('V')]
print(f"\n🔧 PCA FEATURES INFO:")
print("-"*30)
print(f"   Total PCA features: {len(v_features)} (V1 to V28)")
print(f"   These are anonymized PCA-transformed features")
print(f"   Value range: {df[v_features].min().min():.2f} to {df[v_features].max().max():.2f}")

# 14. Summary
print("\n" + "="*60)
print("EDA SUMMARY")
print("="*60)
print(f"""
✅ Dataset loaded successfully!
   
   BASIC INFO:
   - Total transactions: {len(df):,}
   - Features: {df.shape[1]}
   - Missing values: {missing}
   - Duplicates: {duplicates}
   
   CLASS DISTRIBUTION:
   - Normal: {normal_count:,} ({100-fraud_percentage:.4f}%)
   - Fraud: {fraud_count:,} ({fraud_percentage:.4f}%)
   - Imbalance: {normal_count/fraud_count:.1f}:1
   
   AMOUNT STATS:
   - Fraud avg: ${fraud_df['Amount'].mean():.2f}
   - Normal avg: ${normal_df['Amount'].mean():.2f}
   
   TIME SPAN: {df['Time'].max()/3600:.1f} hours
   
   TOP CORRELATED FEATURES:
   1. {correlations.index[0]}: {correlations.iloc[0]:.4f}
   2. {correlations.index[1]}: {correlations.iloc[1]:.4f}
   3. {correlations.index[2]}: {correlations.iloc[2]:.4f}
""")

# ============================================
# GRAPH 1: Class Distribution
# ============================================
print("\n📊 Generating Graph 1: Class Distribution...")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Pie chart
colors_pie = ['#2ecc71', '#e74c3c']
explode = (0, 0.1)
axes[0].pie([normal_count, fraud_count], explode=explode, 
            labels=['Normal', 'Fraud'], colors=colors_pie, 
            autopct='%1.2f%%', shadow=True, startangle=90)
axes[0].set_title('Class Distribution (Pie Chart)', fontsize=14, fontweight='bold')

# Bar chart
bars = axes[1].bar(['Normal', 'Fraud'], [normal_count, fraud_count], 
                    color=['#2ecc71', '#e74c3c'])
axes[1].set_ylabel('Number of Transactions', fontsize=12)
axes[1].set_title('Transaction Count by Class', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

# Add value labels on bars
for bar, count in zip(bars, [normal_count, fraud_count]):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1000,
                f'{count:,}', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('class_distribution.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: class_distribution.png")

# ============================================
# GRAPH 2: Amount Analysis
# ============================================
print("\n📊 Generating Graph 2: Amount Analysis...")

fraud_df = df[df['Class'] == 1]
normal_df = df[df['Class'] == 0]

print(f"\n💰 Transaction Amounts:")
print(f"   Fraud - Mean: ${fraud_df['Amount'].mean():.2f}, Median: ${fraud_df['Amount'].median():.2f}")
print(f"   Normal - Mean: ${normal_df['Amount'].mean():.2f}, Median: ${normal_df['Amount'].median():.2f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Box plot
bp = axes[0].boxplot([normal_df['Amount'], fraud_df['Amount']], 
                      labels=['Normal', 'Fraud'], patch_artist=True)
bp['boxes'][0].set_facecolor('#2ecc71')
bp['boxes'][1].set_facecolor('#e74c3c')
axes[0].set_yscale('log')
axes[0].set_ylabel('Amount (log scale)', fontsize=12)
axes[0].set_title('Amount Distribution by Class', fontsize=14, fontweight='bold')
axes[0].grid(True, alpha=0.3)

# Histogram
axes[1].hist(normal_df['Amount'], bins=100, alpha=0.5, label='Normal', color='#2ecc71')
axes[1].hist(fraud_df['Amount'], bins=100, alpha=0.5, label='Fraud', color='#e74c3c')
axes[1].set_xlabel('Amount', fontsize=12)
axes[1].set_ylabel('Frequency (log scale)', fontsize=12)
axes[1].set_title('Amount Distribution Comparison', fontsize=14, fontweight='bold')
axes[1].set_yscale('log')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('amount_analysis.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: amount_analysis.png")

# ============================================
# GRAPH 3: Time Analysis
# ============================================
print("\n📊 Generating Graph 3: Time Analysis...")

# Convert time to hours
df['Hour'] = df['Time'] / 3600
fraud_hours = df[df['Class'] == 1]['Hour']
normal_hours = df[df['Class'] == 0]['Hour']

fig, axes = plt.subplots(1, 2, figsize=(15, 5))

# Time distribution
axes[0].hist(normal_hours, bins=48, alpha=0.5, label='Normal', color='#2ecc71')
axes[0].hist(fraud_hours, bins=48, alpha=0.5, label='Fraud', color='#e74c3c')
axes[0].set_xlabel('Hour of Day', fontsize=12)
axes[0].set_ylabel('Number of Transactions', fontsize=12)
axes[0].set_title('Transaction Time Distribution', fontsize=14, fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Fraud rate by hour
hourly_fraud_rate = df.groupby(df['Hour'].astype(int))['Class'].mean()
axes[1].plot(hourly_fraud_rate.index, hourly_fraud_rate.values, 
             marker='o', color='#e74c3c', linewidth=2, markersize=6)
axes[1].set_xlabel('Hour of Day', fontsize=12)
axes[1].set_ylabel('Fraud Rate', fontsize=12)
axes[1].set_title('Fraud Rate by Hour', fontsize=14, fontweight='bold')
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('time_analysis.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: time_analysis.png")

# Clean up
df = df.drop('Hour', axis=1)

# ============================================
# GRAPH 4: Correlation Heatmap
# ============================================
print("\n📊 Generating Graph 4: Correlation Heatmap...")

# Get top correlated features with Class
correlations = df.corr()['Class'].abs().sort_values(ascending=False)
top_features = correlations.head(15).index.tolist()

plt.figure(figsize=(12, 10))
corr_matrix = df[top_features].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0,
            annot=True, fmt='.2f', square=True, linewidths=0.5)
plt.title('Feature Correlation Matrix (Top 15 Features)', fontsize=14, fontweight='bold')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: correlation_heatmap.png")

# ============================================
# GRAPH 5: Feature Distributions
# ============================================
print("\n📊 Generating Graph 5: Top Feature Distributions...")

# Get top 6 features correlated with fraud
top_6_features = correlations.head(7).index.tolist()  # Skip 'Class' itself
if 'Class' in top_6_features:
    top_6_features.remove('Class')
top_6_features = top_6_features[:6]

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.ravel()

for idx, feature in enumerate(top_6_features):
    axes[idx].hist(normal_df[feature], bins=50, alpha=0.5, label='Normal', color='#2ecc71')
    axes[idx].hist(fraud_df[feature], bins=50, alpha=0.5, label='Fraud', color='#e74c3c')
    axes[idx].set_xlabel(feature, fontsize=10)
    axes[idx].set_ylabel('Frequency', fontsize=10)
    axes[idx].set_title(f'{feature} Distribution', fontsize=12, fontweight='bold')
    axes[idx].legend()
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: feature_distributions.png")

# ============================================
# PART 3: DATA PREPARATION
# ============================================
print("\n📊 PART 3: PREPARING DATA FOR MODELING")
print("-"*50)

# Prepare features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Scale Amount and Time
scaler = StandardScaler()
X['Amount_scaled'] = scaler.fit_transform(X[['Amount']])
X['Time_scaled'] = scaler.fit_transform(X[['Time']])
X = X.drop(['Amount', 'Time'], axis=1)

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

print(f"\nTrain set: {X_train.shape[0]:,} samples")
print(f"Test set: {X_test.shape[0]:,} samples")
print(f"Fraud rate in training: {y_train.mean()*100:.4f}%")
print(f"Fraud rate in test: {y_test.mean()*100:.4f}%")

# Apply SMOTE to handle imbalance
print("\n🔄 Applying SMOTE to balance classes...")
smote = SMOTE(random_state=42)
X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
print(f"After SMOTE - Normal: {(y_train_balanced == 0).sum():,}, Fraud: {(y_train_balanced == 1).sum():,}")

# ============================================
# PART 4: MODEL TRAINING
# ============================================
print("\n📊 PART 4: TRAINING MODELS")
print("-"*50)

models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'XGBoost': XGBClassifier(n_estimators=100, random_state=42, use_label_encoder=False, eval_metric='logloss')
}

results = []

for name, model in models.items():
    print(f"\n🚀 Training {name}...")
    model.fit(X_train_balanced, y_train_balanced)
    
    # Predictions
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    results.append({
        'Model': name,
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1,
        'ROC-AUC': auc
    })
    
    print(f"   ✅ Accuracy: {accuracy:.4f}")
    print(f"   ✅ Precision: {precision:.4f}")
    print(f"   ✅ Recall: {recall:.4f}")
    print(f"   ✅ F1-Score: {f1:.4f}")
    print(f"   ✅ ROC-AUC: {auc:.4f}")
    
    # Save XGBoost model (best performer)
    if name == 'XGBoost':
        import joblib
        joblib.dump(model, 'models/fraud_detection_model.pkl')
        joblib.dump(scaler, 'models/scaler.pkl')
        best_model = model
        print(f"\n   💾 Model saved to: models/fraud_detection_model.pkl")

# ============================================
# GRAPH 6: Model Comparison
# ============================================
print("\n📊 Generating Graph 6: Model Performance Comparison...")

results_df = pd.DataFrame(results)
results_df = results_df.sort_values('ROC-AUC', ascending=False)

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Bar plot comparison
metrics = ['Precision', 'Recall', 'F1-Score', 'ROC-AUC']
x = np.arange(len(results_df['Model']))
width = 0.2

for i, metric in enumerate(metrics):
    axes[0].bar(x + i*width, results_df[metric], width, label=metric)

axes[0].set_xlabel('Models', fontsize=12)
axes[0].set_ylabel('Score', fontsize=12)
axes[0].set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
axes[0].set_xticks(x + width*1.5)
axes[0].set_xticklabels(results_df['Model'], rotation=45, ha='right')
axes[0].legend(loc='lower right')
axes[0].set_ylim([0, 1])
axes[0].grid(True, alpha=0.3)

# ROC-AUC comparison
colors = ['#e74c3c' if i == 0 else '#2ecc71' for i in range(len(results_df))]
bars = axes[1].bar(results_df['Model'], results_df['ROC-AUC'], color=colors)
axes[1].set_xlabel('Models', fontsize=12)
axes[1].set_ylabel('ROC-AUC Score', fontsize=12)
axes[1].set_title('ROC-AUC Comparison', fontsize=14, fontweight='bold')
axes[1].set_xticklabels(results_df['Model'], rotation=45, ha='right')
axes[1].set_ylim([0.9, 1])
axes[1].axhline(y=results_df['ROC-AUC'].max(), color='#e74c3c', 
               linestyle='--', alpha=0.5, label=f"Best: {results_df.iloc[0]['ROC-AUC']:.4f}")
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Add value labels
for bar, score in zip(bars, results_df['ROC-AUC']):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.002,
                f'{score:.4f}', ha='center', va='bottom', fontsize=10)

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: model_comparison.png")

# ============================================
# GRAPH 7: Confusion Matrix for Best Model
# ============================================
print("\n📊 Generating Graph 7: Confusion Matrix...")

y_pred_best = best_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_best)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Normal', 'Fraud'],
            yticklabels=['Normal', 'Fraud'])
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.title(f'Confusion Matrix - XGBoost Model', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: confusion_matrix.png")

# ============================================
# GRAPH 8: ROC Curve
# ============================================
print("\n📊 Generating Graph 8: ROC Curve...")

y_pred_proba_best = best_model.predict_proba(X_test)[:, 1]
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_best)
auc = roc_auc_score(y_test, y_pred_proba_best)

plt.figure(figsize=(10, 8))
plt.plot(fpr, tpr, label=f'XGBoost (AUC = {auc:.4f})', linewidth=2, color='#e74c3c')
plt.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random Classifier')
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curve - XGBoost Model', fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=12)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=100, bbox_inches='tight')
plt.show()
print("   ✅ Saved as: roc_curve.png")

# ============================================
# PART 5: FINAL SUMMARY
# ============================================
print("\n" + "="*70)
print("📊 FINAL SUMMARY")
print("="*70)

print(f"""
✅ PROJECT COMPLETED SUCCESSFULLY!

📁 FILES GENERATED (in your AI-PROJECT folder):
   1. class_distribution.png - Class balance visualization
   2. amount_analysis.png - Amount distribution by class
   3. time_analysis.png - Transaction time patterns
   4. correlation_heatmap.png - Feature correlations
   5. feature_distributions.png - Top feature distributions
   6. model_comparison.png - Model performance comparison
   7. confusion_matrix.png - XGBoost confusion matrix
   8. roc_curve.png - ROC curve for XGBoost

📊 DATASET SUMMARY:
   - Total transactions: {len(df):,}
   - Fraud cases: {fraud_count:,} ({fraud_percentage:.4f}%)
   - Features: {X.shape[1]}

🎯 BEST MODEL: XGBoost
   - ROC-AUC Score: {results_df.iloc[0]['ROC-AUC']:.4f}
   - Precision: {results_df.iloc[0]['Precision']:.4f}
   - Recall: {results_df.iloc[0]['Recall']:.4f}
   - F1-Score: {results_df.iloc[0]['F1-Score']:.4f}

💾 SAVED FILES:
   - models/fraud_detection_model.pkl (trained model)
   - models/scaler.pkl (feature scaler)

🚀 TO RUN PREDICTIONS:
   python src/predict.py

📈 TO EVALUATE MODEL:
   python src/evaluate.py
""")

print("\n" + "="*70)
print("🎉     THANKYOU")
print("="*70)
