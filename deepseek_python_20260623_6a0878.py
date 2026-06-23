# ============================================================================
# SINGLE CELL EXECUTION - DECISION TREE CLASSIFIER FOR CUSTOMER PURCHASE
# ============================================================================

# Import all necessary libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve,
    precision_score, recall_score, f1_score
)
from sklearn.impute import SimpleImputer
import warnings
import zipfile
import io
import requests
import pickle

warnings.filterwarnings('ignore')

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Display settings for Jupyter
%matplotlib inline
pd.set_option('display.max_columns', None)

print("="*80)
print("DECISION TREE CLASSIFIER FOR CUSTOMER PURCHASE PREDICTION")
print("="*80)

# ============================================================================
# STEP 1: LOAD AND EXPLORE THE DATA
# ============================================================================

print("\n1. LOADING DATA...")
print("-" * 50)

# Load the Bank Marketing dataset from UCI
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"

try:
    response = requests.get(url, timeout=30)
    z = zipfile.ZipFile(io.BytesIO(response.content))
    data = pd.read_csv(z.open('bank-additional/bank-additional-full.csv'), sep=';')
    print("✓ Data loaded successfully from UCI repository")
except Exception as e:
    print(f"⚠ Download failed: {e}")
    print("Generating sample data for demonstration...")
    np.random.seed(42)
    n_samples = 10000
    
    data = pd.DataFrame({
        'age': np.random.randint(18, 70, n_samples),
        'job': np.random.choice(['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 
                                 'management', 'retired', 'self-employed', 'services', 
                                 'student', 'technician', 'unemployed', 'unknown'], n_samples),
        'marital': np.random.choice(['divorced', 'married', 'single', 'unknown'], n_samples),
        'education': np.random.choice(['basic.4y', 'basic.6y', 'basic.9y', 'high.school', 
                                       'illiterate', 'professional.course', 'university.degree', 
                                       'unknown'], n_samples),
        'default': np.random.choice(['no', 'yes', 'unknown'], n_samples, p=[0.85, 0.05, 0.10]),
        'housing': np.random.choice(['no', 'yes', 'unknown'], n_samples, p=[0.40, 0.50, 0.10]),
        'loan': np.random.choice(['no', 'yes', 'unknown'], n_samples, p=[0.60, 0.30, 0.10]),
        'contact': np.random.choice(['cellular', 'telephone'], n_samples),
        'month': np.random.choice(['jan', 'feb', 'mar', 'apr', 'may', 'jun', 
                                   'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], n_samples),
        'day_of_week': np.random.choice(['mon', 'tue', 'wed', 'thu', 'fri'], n_samples),
        'duration': np.random.randint(10, 500, n_samples),
        'campaign': np.random.randint(1, 15, n_samples),
        'pdays': np.random.randint(-1, 100, n_samples),
        'previous': np.random.randint(0, 10, n_samples),
        'poutcome': np.random.choice(['failure', 'nonexistent', 'success'], n_samples),
        'emp.var.rate': np.random.uniform(-3, 5, n_samples),
        'cons.price.idx': np.random.uniform(92, 95, n_samples),
        'cons.conf.idx': np.random.uniform(-50, -30, n_samples),
        'euribor3m': np.random.uniform(0.5, 5, n_samples),
        'nr.employed': np.random.uniform(4900, 5200, n_samples),
        'y': np.random.choice(['no', 'yes'], n_samples, p=[0.85, 0.15])
    })
    print("✓ Sample dataset generated")

print(f"✓ Dataset shape: {data.shape[0]} rows, {data.shape[1]} columns")
print(f"✓ Target variable distribution:")
print(data['y'].value_counts())

# ============================================================================
# STEP 2: DATA PREPROCESSING
# ============================================================================

print("\n2. PREPROCESSING DATA...")
print("-" * 50)

X = data.drop('y', axis=1)
y = data['y'].map({'yes': 1, 'no': 0})

categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
numerical_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()

print(f"✓ Categorical features: {len(categorical_cols)}")
print(f"✓ Numerical features: {len(numerical_cols)}")

# Encode categorical variables
label_encoders = {}
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    label_encoders[col] = le

print(f"✓ Categorical features encoded")

# ============================================================================
# STEP 3: EXPLORATORY DATA ANALYSIS
# ============================================================================

print("\n3. EXPLORATORY DATA ANALYSIS...")
print("-" * 50)

fig, axes = plt.subplots(2, 3, figsize=(15, 10))

# Target distribution
ax = axes[0, 0]
y.value_counts().plot(kind='bar', ax=ax, color=['#FF6B6B', '#4ECDC4'])
ax.set_title('Target Distribution (Purchase)', fontsize=12, fontweight='bold')
ax.set_xlabel('Purchase')
ax.set_ylabel('Count')
ax.set_xticklabels(['No', 'Yes'], rotation=0)

# Age distribution by target
ax = axes[0, 1]
for target in [0, 1]:
    data_subset = data[data['y'].map({'yes': 1, 'no': 0}) == target]
    ax.hist(data_subset['age'], alpha=0.5, label=f'Purchase: {"No" if target==0 else "Yes"}', bins=30)
ax.set_title('Age Distribution by Purchase', fontsize=12, fontweight='bold')
ax.set_xlabel('Age')
ax.set_ylabel('Frequency')
ax.legend()

# Duration distribution by target
ax = axes[0, 2]
for target in [0, 1]:
    data_subset = data[data['y'].map({'yes': 1, 'no': 0}) == target]
    ax.hist(data_subset['duration'], alpha=0.5, label=f'Purchase: {"No" if target==0 else "Yes"}', bins=30)
ax.set_title('Duration Distribution by Purchase', fontsize=12, fontweight='bold')
ax.set_xlabel('Duration (seconds)')
ax.set_ylabel('Frequency')
ax.legend()

# Job vs Purchase
ax = axes[1, 0]
job_purchase = pd.crosstab(data['job'], data['y'], normalize='index') * 100
job_purchase['yes'].sort_values(ascending=False).head(10).plot(kind='bar', ax=ax, color='#45B7D1')
ax.set_title('Purchase Rate by Job', fontsize=12, fontweight='bold')
ax.set_xlabel('Job')
ax.set_ylabel('Purchase Rate (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

# Education vs Purchase
ax = axes[1, 1]
edu_purchase = pd.crosstab(data['education'], data['y'], normalize='index') * 100
edu_purchase['yes'].sort_values(ascending=False).plot(kind='bar', ax=ax, color='#96CEB4')
ax.set_title('Purchase Rate by Education', fontsize=12, fontweight='bold')
ax.set_xlabel('Education')
ax.set_ylabel('Purchase Rate (%)')
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha='right')

# Correlation heatmap
ax = axes[1, 2]
X_copy_for_corr = X.copy()
X_copy_for_corr['y'] = y.values
correlation_matrix_full = X_copy_for_corr.corr()
corr_with_target = correlation_matrix_full['y'].abs().sort_values(ascending=False)
top_features = corr_with_target.index[1:11].tolist()
if 'y' not in top_features:
    top_features.insert(0, 'y')
corr_matrix_to_plot = X_copy_for_corr[top_features].corr()
sns.heatmap(corr_matrix_to_plot, ax=ax, cmap='coolwarm', annot=True, fmt='.2f', square=True, cbar_kws={"shrink": 0.8})
ax.set_title('Correlation Matrix (Top 10 Features with Target)', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.show()

# ============================================================================
# STEP 4: TRAIN-TEST SPLIT
# ============================================================================

print("\n4. SPLITTING DATA...")
print("-" * 50)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"✓ Training set: {X_train.shape[0]} samples")
print(f"✓ Test set: {X_test.shape[0]} samples")

# Feature scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
X_train = pd.DataFrame(X_train_scaled, columns=X.columns)
X_test = pd.DataFrame(X_test_scaled, columns=X.columns)

# ============================================================================
# STEP 5: BUILD AND TRAIN DECISION TREE CLASSIFIER
# ============================================================================

print("\n5. TRAINING DECISION TREE...")
print("-" * 50)

dt_clf = DecisionTreeClassifier(random_state=42)

param_grid = {
    'max_depth': [3, 5, 7, 10, 15, 20],
    'min_samples_split': [2, 5, 10, 20],
    'min_samples_leaf': [1, 2, 4, 8],
    'max_features': [None, 'sqrt', 'log2'],
    'criterion': ['gini', 'entropy']
}

print("Performing Grid Search with 5-fold CV...")
grid_search = GridSearchCV(
    dt_clf, param_grid, cv=5, scoring='roc_auc',
    n_jobs=-1, verbose=1
)
grid_search.fit(X_train, y_train)

print(f"\n✓ Best parameters: {grid_search.best_params_}")
print(f"✓ Best cross-validation ROC-AUC: {grid_search.best_score_:.4f}")

best_dt = grid_search.best_estimator_
simple_dt = DecisionTreeClassifier(max_depth=5, random_state=42)
simple_dt.fit(X_train, y_train)

# ============================================================================
# STEP 6: MODEL EVALUATION
# ============================================================================

print("\n6. MODEL EVALUATION...")
print("-" * 50)

y_pred = best_dt.predict(X_test)
y_pred_proba = best_dt.predict_proba(X_test)[:, 1]
y_pred_simple = simple_dt.predict(X_test)
y_pred_proba_simple = simple_dt.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_pred_proba)
cv_scores = cross_val_score(best_dt, X_train, y_train, cv=5, scoring='roc_auc')

print("BEST MODEL PERFORMANCE:")
print("-" * 35)
print(f"✓ Accuracy: {accuracy:.4f}")
print(f"✓ ROC-AUC: {roc_auc:.4f}")
print(f"✓ Cross-validation ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['No Purchase', 'Purchase']))

cm = confusion_matrix(y_test, y_pred)
print(f"Confusion Matrix:")
print(f"  True Negatives: {cm[0,0]:,}  |  False Positives: {cm[0,1]:,}")
print(f"  False Negatives: {cm[1,0]:,}  |  True Positives: {cm[1,1]:,}")

# ============================================================================
# STEP 7: VISUALIZATIONS
# ============================================================================

print("\n7. VISUALIZING RESULTS...")
print("-" * 50)

fig = plt.figure(figsize=(20, 16))

# 1. Confusion Matrix
ax1 = plt.subplot(3, 3, 1)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['No Purchase', 'Purchase'],
            yticklabels=['No Purchase', 'Purchase'],
            ax=ax1, cbar=False)
ax1.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
ax1.set_xlabel('Predicted')
ax1.set_ylabel('Actual')

# 2. ROC Curve
ax2 = plt.subplot(3, 3, 2)
fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
fpr_simple, tpr_simple, _ = roc_curve(y_test, y_pred_proba_simple)
ax2.plot(fpr, tpr, color='darkorange', lw=2, label=f'Best Model (AUC = {roc_auc:.3f})')
ax2.plot(fpr_simple, tpr_simple, color='blue', lw=2, linestyle='--', 
         label=f'Simple Model (AUC = {roc_auc_score(y_test, y_pred_proba_simple):.3f})')
ax2.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='-.', label='Random')
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.05])
ax2.set_xlabel('False Positive Rate')
ax2.set_ylabel('True Positive Rate')
ax2.set_title('ROC Curves', fontsize=14, fontweight='bold')
ax2.legend(loc="lower right")

# 3. Precision-Recall Curve
ax3 = plt.subplot(3, 3, 3)
precision, recall, _ = precision_recall_curve(y_test, y_pred_proba)
ax3.plot(recall, precision, color='green', lw=2)
ax3.set_xlabel('Recall')
ax3.set_ylabel('Precision')
ax3.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
ax3.grid(True, alpha=0.3)

# 4. Feature Importance
ax4 = plt.subplot(3, 3, 4)
feature_importance = pd.DataFrame({
    'feature': X.columns,
    'importance': best_dt.feature_importances_
}).sort_values('importance', ascending=True).tail(10)

ax4.barh(feature_importance['feature'], feature_importance['importance'], 
         color=plt.cm.viridis(np.linspace(0, 1, 10)))
ax4.set_title('Top 10 Feature Importances', fontsize=14, fontweight='bold')
ax4.set_xlabel('Importance Score')
ax4.grid(True, alpha=0.3)

# 5. Decision Tree Visualization
ax5 = plt.subplot(3, 3, (5, 6))
plot_tree(best_dt, 
          feature_names=X.columns, 
          class_names=['No', 'Yes'], 
          filled=True, 
          rounded=True,
          max_depth=3,
          fontsize=8,
          ax=ax5)
ax5.set_title('Decision Tree Structure (First 3 Levels)', fontsize=14, fontweight='bold')

# 6. Cross-validation scores
ax6 = plt.subplot(3, 3, 7)
cv_scores_all = cross_val_score(best_dt, X_train, y_train, cv=10, scoring='roc_auc')
ax6.bar(range(1, 11), cv_scores_all, color='#FF6B6B', alpha=0.7)
ax6.axhline(y=cv_scores_all.mean(), color='black', linestyle='--', 
            label=f'Mean: {cv_scores_all.mean():.4f}')
ax6.set_xlabel('Fold')
ax6.set_ylabel('ROC-AUC Score')
ax6.set_title('10-Fold Cross-Validation Scores', fontsize=14, fontweight='bold')
ax6.set_xticks(range(1, 11))
ax6.legend()
ax6.grid(True, alpha=0.3)

# 7. Performance metrics comparison
ax7 = plt.subplot(3, 3, 8)

simple_accuracy = accuracy_score(y_test, y_pred_simple)
simple_precision = precision_score(y_test, y_pred_simple)
simple_recall = recall_score(y_test, y_pred_simple)
simple_f1 = f1_score(y_test, y_pred_simple)

best_accuracy = accuracy_score(y_test, y_pred)
best_precision = precision_score(y_test, y_pred)
best_recall = recall_score(y_test, y_pred)
best_f1 = f1_score(y_test, y_pred)

x = np.arange(len(metrics))
width = 0.35

bars1 = ax7.bar(x - width/2, [simple_accuracy, simple_precision, simple_recall, simple_f1], 
                width, label='Simple Model', color='#4ECDC4')
bars2 = ax7.bar(x + width/2, [best_accuracy, best_precision, best_recall, best_f1], 
                width, label='Tuned Model', color='#FF6B6B')

ax7.set_xlabel('Metrics')
ax7.set_ylabel('Score')
ax7.set_title('Model Performance Comparison', fontsize=14, fontweight='bold')
ax7.set_xticks(x)
ax7.set_xticklabels(['Accuracy', 'Precision', 'Recall', 'F1-Score'])
ax7.legend()
ax7.grid(True, alpha=0.3)
ax7.set_ylim(0, 1.05)

# 8. Prediction probability distribution
ax8 = plt.subplot(3, 3, 9)
ax8.hist(y_pred_proba[y_test == 0], bins=30, alpha=0.5, label='No Purchase (Actual)', color='blue')
ax8.hist(y_pred_proba[y_test == 1], bins=30, alpha=0.5, label='Purchase (Actual)', color='red')
ax8.axvline(x=0.5, color='black', linestyle='--', label='Decision Threshold')
ax8.set_xlabel('Predicted Probability of Purchase')
ax8.set_ylabel('Frequency')
ax8.set_title('Prediction Probability Distribution', fontsize=14, fontweight='bold')
ax8.legend()
ax8.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# ============================================================================
# STEP 8: SAVE MODEL AND MAKE PREDICTIONS
# ============================================================================

print("\n8. SAVING MODEL & MAKING PREDICTIONS...")
print("-" * 50)

try:
    with open('decision_tree_model.pkl', 'wb') as f:
        pickle.dump(best_dt, f)
    print("✓ Model saved as 'decision_tree_model.pkl'")
    
    with open('preprocessing_objects.pkl', 'wb') as f:
        pickle.dump({
            'scaler': scaler,
            'label_encoders': label_encoders,
            'feature_names': X.columns.tolist()
        }, f)
    print("✓ Preprocessing objects saved as 'preprocessing_objects.pkl'")
except:
    print("⚠ Could not save model files")

# Prediction function
def predict_purchase(features):
    if isinstance(features, dict):
        features = pd.DataFrame([features])
    
    for col in categorical_cols:
        if col in features.columns:
            features[col] = label_encoders[col].transform(features[col].astype(str))
    
    features_scaled = scaler.transform(features[X.columns])
    pred = best_dt.predict(features_scaled)
    proba = best_dt.predict_proba(features_scaled)[:, 1]
    
    return pred[0], proba[0]

# Example prediction
sample_customer = {
    'age': 35,
    'job': 'management',
    'marital': 'married',
    'education': 'university.degree',
    'default': 'no',
    'housing': 'yes',
    'loan': 'no',
    'contact': 'cellular',
    'month': 'may',
    'day_of_week': 'mon',
    'duration': 250,
    'campaign': 1,
    'pdays': 999,
    'previous': 0,
    'poutcome': 'nonexistent',
    'emp.var.rate': 1.1,
    'cons.price.idx': 93.994,
    'cons.conf.idx': -36.4,
    'euribor3m': 4.857,
    'nr.employed': 5191.0
}

print("\nExample Prediction:")
print("-" * 35)
print(f"Customer profile: {sample_customer}")
prediction, probability = predict_purchase(sample_customer)
print(f"\n✓ Prediction: {'Purchase' if prediction == 1 else 'No Purchase'}")
print(f"✓ Probability: {probability:.2%}")

# ============================================================================
# STEP 9: INTERPRETATION & CONCLUSIONS
# ============================================================================

print("\n9. KEY INSIGHTS & CONCLUSIONS...")
print("-" * 50)

print("Key Findings:")
print("-" * 30)

top_features = feature_importance.tail(5)
print(f"\n1. Most Important Features for Predicting Purchase:")
for idx, row in top_features.iterrows():
    print(f"   - {row['feature']}: {row['importance']:.3f}")

print(f"\n2. Model Performance:")
print(f"   - Accuracy: {accuracy:.2%}")
print(f"   - ROC-AUC: {roc_auc:.3f}")
print(f"   - Precision: {best_precision:.3f}")
print(f"   - Recall: {best_recall:.3f}")

print(f"\n3. Business Insights:")
if best_recall > 0.5:
    print(f"   ✓ Model identifies {best_recall:.1%} of potential purchasers")
else:
    print(f"   ⚠ Model needs improvement in identifying purchasers")

if best_precision > 0.5:
    print(f"   ✓ {best_precision:.1%} of predicted purchasers actually buy")
else:
    print(f"   ⚠ Many false positives - refine targeting")

print(f"\n4. Recommendations:")
print("   - Focus marketing efforts on customers with:")
print("     * High duration calls")
print("     * Previous successful contacts")
print("     * Specific job categories (management, technician)")
print("   - Consider seasonality (month and day of week effects)")
print("   - Implement targeted campaigns based on feature importance")

print("\n" + "="*80)
print("DECISION TREE CLASSIFICATION COMPLETE!")
print("="*80)