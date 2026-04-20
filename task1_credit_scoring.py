# ============================================================
# TASK 1: Credit Scoring Model — CodeAlpha ML Internship
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, roc_curve, ConfusionMatrixDisplay)

# ── 1. Generate realistic credit dataset ──────────────────────────────────────
np.random.seed(42)
n = 1000

data = pd.DataFrame({
    'age':             np.random.randint(20, 70, n),
    'income':          np.random.randint(20000, 120000, n),
    'loan_amount':     np.random.randint(1000, 50000, n),
    'num_credit_lines':np.random.randint(1, 10, n),
    'debt_to_income':  np.round(np.random.uniform(0.05, 0.8, n), 2),
    'payment_history': np.random.randint(0, 100, n),   # 0=bad, 100=perfect
    'months_employed': np.random.randint(0, 300, n),
    'num_defaults':    np.random.randint(0, 5, n),
})

# Target: creditworthy (1) or not (0)
score = (
    0.3 * (data['payment_history'] / 100)
  + 0.2 * (data['income'] / 120000)
  - 0.2 * data['debt_to_income']
  - 0.15 * (data['num_defaults'] / 5)
  + 0.15 * (data['months_employed'] / 300)
)
data['creditworthy'] = (score + np.random.normal(0, 0.1, n) > 0.3).astype(int)

print("Dataset shape:", data.shape)
print("\nClass distribution:\n", data['creditworthy'].value_counts())
print("\nSample data:\n", data.head())

# ── 2. Feature Engineering ─────────────────────────────────────────────────────
data['loan_to_income'] = data['loan_amount'] / data['income']
data['credit_score_proxy'] = (
    data['payment_history'] * 0.5
  - data['num_defaults'] * 10
  + data['months_employed'] * 0.05
)

X = data.drop('creditworthy', axis=1)
y = data['creditworthy']

# ── 3. Train/Test Split & Scaling ─────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── 4. Train 3 Models ──────────────────────────────────────────────────────────
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Decision Tree':       DecisionTreeClassifier(max_depth=5, random_state=42),
    'Random Forest':       RandomForestClassifier(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred = model.predict(X_test_sc)
    y_prob = model.predict_proba(X_test_sc)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    results[name] = {'model': model, 'pred': y_pred, 'prob': y_prob, 'auc': auc}
    print(f"\n{'='*50}")
    print(f"Model: {name}  |  ROC-AUC: {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=['Not Creditworthy','Creditworthy']))

# ── 5. Visualisations ──────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Credit Scoring Model — CodeAlpha', fontsize=16, fontweight='bold')

colors = ['#3498db', '#e74c3c', '#2ecc71']

for i, (name, res) in enumerate(results.items()):
    # Confusion Matrix
    cm = confusion_matrix(y_test, res['pred'])
    disp = ConfusionMatrixDisplay(cm, display_labels=['Not Credit', 'Credit'])
    disp.plot(ax=axes[0, i], colorbar=False, cmap='Blues')
    axes[0, i].set_title(f'{name}\nConfusion Matrix')

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, res['prob'])
    axes[1, i].plot(fpr, tpr, color=colors[i], lw=2,
                    label=f'AUC = {res["auc"]:.3f}')
    axes[1, i].plot([0,1],[0,1],'k--', lw=1)
    axes[1, i].set_xlabel('False Positive Rate')
    axes[1, i].set_ylabel('True Positive Rate')
    axes[1, i].set_title(f'{name}\nROC Curve')
    axes[1, i].legend()

plt.tight_layout()
plt.savefig('/mnt/user-data/outputs/task1_credit_scoring.png', dpi=150, bbox_inches='tight')
plt.close()

# Feature importance (Random Forest)
rf = results['Random Forest']['model']
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print("\nTop Feature Importances (Random Forest):\n", feat_imp)

print("\n✅ Task 1 Complete! Plot saved.")
