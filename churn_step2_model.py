import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

# ── 1. Load data ─────────────────────────────────────────────────
df = pd.read_csv('churn_cleaned.csv')

# ── 2. Encode categorical columns ────────────────────────────────
le = LabelEncoder()
cat_cols = ['gender', 'Partner', 'Dependents', 'PhoneService', 'MultipleLines',
            'InternetService', 'OnlineSecurity', 'TechSupport', 'Contract',
            'PaperlessBilling', 'PaymentMethod']

for col in cat_cols:
    df[col] = le.fit_transform(df[col])

df['Churn'] = (df['Churn'] == 'Yes').astype(int)

# ── 3. Features and target ───────────────────────────────────────
features = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
            'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
            'TechSupport', 'Contract', 'PaperlessBilling', 'PaymentMethod',
            'MonthlyCharges', 'TotalCharges']

X = df[features]
y = df['Churn']

# ── 4. Split data ────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Training: {len(X_train)} samples, Testing: {len(X_test)} samples")

# ── 5. Logistic Regression ───────────────────────────────────────
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)
lr_acc = accuracy_score(y_test, lr_pred) * 100

# Cross validation for more realistic accuracy
lr_cv = cross_val_score(lr, X, y, cv=5).mean() * 100
print(f"\nLogistic Regression:")
print(f"  Test Accuracy: {lr_acc:.1f}%")
print(f"  Cross-Validated Accuracy: {lr_cv:.1f}%")

# ── 6. Random Forest with limited depth to avoid overfitting ─────
rf = RandomForestClassifier(n_estimators=100, max_depth=4, min_samples_leaf=3, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred) * 100

rf_cv = cross_val_score(rf, X, y, cv=5).mean() * 100
print(f"\nRandom Forest:")
print(f"  Test Accuracy: {rf_acc:.1f}%")
print(f"  Cross-Validated Accuracy: {rf_cv:.1f}%")

print("\nDetailed Report (Random Forest):")
print(classification_report(y_test, rf_pred, target_names=['Retained', 'Churned']))

# ── 7. Confusion Matrix ──────────────────────────────────────────
cm = confusion_matrix(y_test, rf_pred)
plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks([0,1], ['Retained', 'Churned'])
plt.yticks([0,1], ['Retained', 'Churned'])
for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i][j]), ha='center', va='center', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
print("\nConfusion matrix saved!")

# ── 8. Feature Importance ────────────────────────────────────────
importance = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)

plt.figure(figsize=(10, 5))
importance.plot(kind='bar', color='steelblue')
plt.title('Top Churn Predictors - Random Forest')
plt.ylabel('Importance Score')
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.savefig('churn_predictors.png')
print("Feature importance chart saved!")

# ── 9. Model comparison ──────────────────────────────────────────
plt.figure(figsize=(7, 5))
plt.bar(['Logistic Regression', 'Random Forest'], [lr_cv, rf_cv], color=['blue', 'green'])
plt.title('Model Accuracy Comparison (Cross-Validated)')
plt.ylabel('Accuracy (%)')
plt.ylim(0, 100)
for i, v in enumerate([lr_cv, rf_cv]):
    plt.text(i, v + 1, f"{v:.1f}%", ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('model_comparison.png')
print("Model comparison chart saved!")

print(f"\nBest Model: Random Forest with {rf_cv:.1f}% cross-validated accuracy")
print(f"Top churn predictor: {importance.index[0]}")
print(f"2nd predictor: {importance.index[1]}")
print(f"3rd predictor: {importance.index[2]}")
