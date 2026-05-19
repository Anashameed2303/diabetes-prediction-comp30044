import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report,
                             roc_curve, auc)
import warnings
warnings.filterwarnings('ignore')

# ── Load ──────────────────────────────────────────────────────────────────────
df = pd.read_csv('/mnt/user-data/uploads/diabetes.csv')
print("Shape:", df.shape)
print(df.describe())
print("\nMissing values:\n", df.isnull().sum())

# ── EDA 1: Class distribution ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(6,4))
counts = df['Outcome'].value_counts()
ax.bar(['Non-Diabetic (0)', 'Diabetic (1)'], counts.values, color=['#4C72B0','#DD8452'])
for i, v in enumerate(counts.values):
    ax.text(i, v+5, str(v), ha='center', fontweight='bold')
ax.set_title('Class Distribution - Diabetes Outcome', fontsize=13, fontweight='bold')
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/01_class_distribution.png', dpi=150)
plt.close()
print("Saved 01_class_distribution.png")

# ── EDA 2: Correlation Heatmap ────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9,7))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', mask=mask,
            linewidths=0.5, ax=ax, annot_kws={'size':9})
ax.set_title('Correlation Matrix - Diabetes Dataset', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/02_correlation_heatmap.png', dpi=150)
plt.close()
print("Saved 02_correlation_heatmap.png")

# ── EDA 3: Boxplots ───────────────────────────────────────────────────────────
features = ['Glucose','BloodPressure','BMI','Age','Insulin']
fig, axes = plt.subplots(1, 5, figsize=(16, 5))
for i, feat in enumerate(features):
    df.boxplot(column=feat, by='Outcome', ax=axes[i], patch_artist=True)
    axes[i].set_title(feat, fontsize=10, fontweight='bold')
    axes[i].set_xlabel('Outcome (0=No, 1=Yes)')
plt.suptitle('Boxplots by Diabetes Outcome', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/03_boxplots.png', dpi=150)
plt.close()
print("Saved 03_boxplots.png")

# ── EDA 4: Histogram distribution ────────────────────────────────────────────
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
cols = df.columns[:-1]
for i, col in enumerate(cols):
    ax = axes[i//4][i%4]
    df[df['Outcome']==0][col].hist(ax=ax, alpha=0.6, label='Non-Diabetic', bins=20, color='#4C72B0')
    df[df['Outcome']==1][col].hist(ax=ax, alpha=0.6, label='Diabetic', bins=20, color='#DD8452')
    ax.set_title(col, fontweight='bold')
    ax.legend(fontsize=8)
plt.suptitle('Feature Distributions by Outcome', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/04_histograms.png', dpi=150)
plt.close()
print("Saved 04_histograms.png")

# ── EDA 5: Regression plot (Glucose vs BMI) ───────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (x, y) in zip(axes, [('Glucose','BMI'), ('Age','Glucose')]):
    for outcome, color, label in [(0,'#4C72B0','Non-Diabetic'),(1,'#DD8452','Diabetic')]:
        subset = df[df['Outcome']==outcome]
        ax.scatter(subset[x], subset[y], alpha=0.5, c=color, label=label, s=30)
    ax.set_xlabel(x); ax.set_ylabel(y)
    ax.set_title(f'{x} vs {y}', fontweight='bold')
    ax.legend()
plt.suptitle('Regression / Scatter Plots', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/05_regression_plots.png', dpi=150)
plt.close()
print("Saved 05_regression_plots.png")

# ── Preprocessing ─────────────────────────────────────────────────────────────
# Replace zeros in medical columns with median (they are biologically impossible)
zero_cols = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
df_clean = df.copy()
for col in zero_cols:
    median_val = df_clean[col].replace(0, np.nan).median()
    df_clean[col] = df_clean[col].replace(0, median_val)

print("\nZero counts BEFORE cleaning:")
print((df[zero_cols] == 0).sum())
print("\nZero counts AFTER cleaning:")
print((df_clean[zero_cols] == 0).sum())

# Before/after preprocessing comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, data, title in zip(axes, [df, df_clean], ['BEFORE Preprocessing (with zeros)', 'AFTER Preprocessing (zeros replaced)']):
    data[zero_cols].boxplot(ax=ax)
    ax.set_title(title, fontweight='bold')
    ax.tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/06_before_after_preprocessing.png', dpi=150)
plt.close()
print("Saved 06_before_after_preprocessing.png")

# Feature/target split + scaling
X = df_clean.drop('Outcome', axis=1)
y = df_clean['Outcome']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ── Model 1: Logistic Regression ──────────────────────────────────────────────
lr = LogisticRegression(random_state=42, max_iter=1000)
lr.fit(X_train_sc, y_train)
y_pred_lr = lr.predict(X_test_sc)

# ── Model 2: Random Forest ────────────────────────────────────────────────────
param_grid = {'n_estimators':[50,100,200], 'max_depth':[None,5,10], 'min_samples_split':[2,5]}
rf_base = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(rf_base, param_grid, cv=5, scoring='f1', n_jobs=-1)
grid_search.fit(X_train_sc, y_train)
rf = grid_search.best_estimator_
y_pred_rf = rf.predict(X_test_sc)
print("Best RF params:", grid_search.best_params_)

# ── Metrics ───────────────────────────────────────────────────────────────────
def get_metrics(y_true, y_pred, name):
    return {
        'Model': name,
        'Accuracy':  round(accuracy_score(y_true, y_pred)*100, 2),
        'Precision': round(precision_score(y_true, y_pred)*100, 2),
        'Recall':    round(recall_score(y_true, y_pred)*100, 2),
        'F1-Score':  round(f1_score(y_true, y_pred)*100, 2),
    }

results = pd.DataFrame([
    get_metrics(y_test, y_pred_lr, 'Logistic Regression'),
    get_metrics(y_test, y_pred_rf, 'Random Forest'),
])
print("\n=== MODEL COMPARISON ===")
print(results.to_string(index=False))

# ── Evaluation 1: Confusion Matrices ─────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, y_pred, title in zip(axes,
    [y_pred_lr, y_pred_rf],
    ['Logistic Regression - Confusion Matrix', 'Random Forest - Confusion Matrix']):
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Non-Diabetic','Diabetic'],
                yticklabels=['Non-Diabetic','Diabetic'])
    ax.set_title(title, fontweight='bold')
    ax.set_xlabel('Predicted'); ax.set_ylabel('Actual')
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/07_confusion_matrices.png', dpi=150)
plt.close()
print("Saved 07_confusion_matrices.png")

# ── Evaluation 2: Metrics bar chart ──────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 5))
metrics = ['Accuracy','Precision','Recall','F1-Score']
x = np.arange(len(metrics))
w = 0.35
bars1 = ax.bar(x - w/2, results[results['Model']=='Logistic Regression'][metrics].values[0], w, label='Logistic Regression', color='#4C72B0')
bars2 = ax.bar(x + w/2, results[results['Model']=='Random Forest'][metrics].values[0], w, label='Random Forest', color='#DD8452')
for bar in bars1: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
for bar in bars2: ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5, f'{bar.get_height():.1f}%', ha='center', va='bottom', fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(metrics)
ax.set_ylabel('Score (%)'); ax.set_ylim(0, 105)
ax.set_title('Model Performance Comparison', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/08_model_comparison.png', dpi=150)
plt.close()
print("Saved 08_model_comparison.png")

# ── Evaluation 3: ROC Curve ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 6))
for model, name, color in [(lr,'Logistic Regression','#4C72B0'), (rf,'Random Forest','#DD8452')]:
    prob = model.predict_proba(X_test_sc)[:,1]
    fpr, tpr, _ = roc_curve(y_test, prob)
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2, label=f'{name} (AUC={roc_auc:.3f})')
ax.plot([0,1],[0,1],'k--', lw=1)
ax.set_xlabel('False Positive Rate'); ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves', fontsize=13, fontweight='bold')
ax.legend()
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/09_roc_curves.png', dpi=150)
plt.close()
print("Saved 09_roc_curves.png")

# ── Feature Importance ────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=True)
importances.plot.barh(ax=ax, color='#4C72B0')
ax.set_title('Feature Importance - Random Forest', fontsize=13, fontweight='bold')
ax.set_xlabel('Importance Score')
plt.tight_layout()
plt.savefig('/home/claude/diabetes_project/graphs/10_feature_importance.png', dpi=150)
plt.close()
print("Saved 10_feature_importance.png")

print("\nAll graphs generated successfully!")
print(results)
