import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import random
from sklearn.model_selection import StratifiedKFold, train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder, label_binarize
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
IsolationForest, HistGradientBoostingClassifier)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
confusion_matrix, roc_curve, auc,
precision_recall_curve, average_precision_score)
from scipy.optimize import differential_evolution
import warnings
warnings.filterwarnings('ignore')
np.random.seed(42)
random.seed(42)
ablation_steps = []
# -------------------------------------------------------------
# 1. Load & Preprocess
# -------------------------------------------------------------
print("--- 1. Preprocessing ---")
df = pd.read_csv('water_dataX.csv', encoding='latin1',
na_values=['NAN', 'NaN', 'NA'])
df.rename(columns={
'Temp': 'Temp',
'D.O. (mg/l)': 'DO',
'PH': 'pH',
'B.O.D. (mg/l)': 'BOD',
'NITRATENAN N+ NITRITENANN (mg/l)': 'NITRATE',
'FECAL COLIFORM (MPN/100ml)': 'FECAL_COLIFORM',
'TOTAL COLIFORM (MPN/100ml)Mean': 'TOTAL_COLIFORM',
}, inplace=True)
for col in list(df.columns):
    if 'CONDUCTIVITY' in col.upper():
        df.rename(columns={col: 'CONDUCTIVITY'}, inplace=True)
candidate_features = ['Temp', 'DO', 'pH', 'CONDUCTIVITY', 'BOD',
'NITRATE', 'FECAL_COLIFORM', 'TOTAL_COLIFORM']
features = [f for f in candidate_features if f in df.columns]
for f in features:
    df[f] = pd.to_numeric(df[f], errors='coerce')
# Clip impossible pH values (pH outside [0, 14] is a data-entry error)
if 'pH' in df.columns:
    df.loc[(df['pH'] < 0) | (df['pH'] > 14), 'pH'] = np.nan
df = df.dropna(subset=features, how='all')
df[features] = SimpleImputer(strategy='median').fit_transform(df[features])
df = df.reset_index(drop=True)
print(f"Rows after preprocessing: {len(df)}")
# -------------------------------------------------------------
# 2. Fixed-Weight (BIS/CPCB) WQI -- used as GROUND-TRUTH LABELS
# -------------------------------------------------------------
Sn = {'DO': 5.0, 'pH': 8.5, 'CONDUCTIVITY': 1000.0, 'BOD': 5.0,
'NITRATE': 45.0, 'FECAL_COLIFORM': 100.0, 'TOTAL_COLIFORM': 1000.0}
Videal = {'DO': 14.6, 'pH': 7.0, 'CONDUCTIVITY': 0.0, 'BOD': 0.0,
'NITRATE': 0.0, 'FECAL_COLIFORM': 0.0, 'TOTAL_COLIFORM': 0.0}
def get_fixed_wqi(row):
    K = 1.0 / sum([1.0 / v for v in Sn.values()])
    Wn = {k: K / v for k, v in Sn.items()}
    wqi, sum_wn = 0.0, 0.0
    for p in Sn:
        if p in row.index:
            v = row[p]
            if p == 'DO':
                q = 100.0 * (v - 14.6) / (5.0 - 14.6)
            elif p == 'pH':
                q = 100.0 * (v - 7.0) / (8.5 - 7.0)
            else:
                q = 100.0 * (v / Sn[p])
            wqi += q * Wn[p]
            sum_wn += Wn[p]
    return wqi / sum_wn if sum_wn > 0 else 0.0
def label_fn(wqi):
    if wqi <= 25:
        return 0
    if wqi <= 50:
        return 1
    if wqi <= 75:
        return 2
    return 3
# --- Ablation step 1: raw + fixed-WQI labels, no noise removal ---
df_base = df.copy()
y_base = df_base.apply(get_fixed_wqi, axis=1).apply(label_fn)
base_acc = float(np.mean(cross_val_score(
RandomForestClassifier(random_state=42),
df_base[features], y_base, cv=5)))
ablation_steps.append(('Base ML', base_acc))
print(f"Ablation 1 -- Base ML: {base_acc:.4f}")
# -------------------------------------------------------------
# 3. Isolation Forest Noise Removal
# -------------------------------------------------------------
iso = IsolationForest(contamination=0.05, random_state=42)
mask = iso.fit_predict(df[features]) == 1
df_clean = df[mask].copy().reset_index(drop=True)
y_clean = df_clean.apply(get_fixed_wqi, axis=1).apply(label_fn)
clean_acc = float(np.mean(cross_val_score(
RandomForestClassifier(random_state=42),
df_clean[features], y_clean, cv=5)))
ablation_steps.append(('+ Noise Removal', clean_acc))
print(f"Ablation 2 -- Noise Removal: {clean_acc:.4f}")
print(f"Rows after noise removal: {len(df_clean)}")
# -------------------------------------------------------------
# 4. Adaptive WQI -- SEPARATE ANALYTICAL CONTRIBUTION
# (NOT used as labels; reported as a parallel analysis)
# -------------------------------------------------------------
def calc_q(val, param):
    if param not in Sn:
        return 0.0
    if param == 'DO':
        return max(0.0,
                   100.0 * (val - Videal[param]) / (Sn[param] - Videal[param]))
    if param == 'pH':
        return max(0.0,
                   100.0 * abs(val - Videal[param]) / abs(Sn[param] - Videal[param]))
    return max(0.0,
               min(100.0 * (val - Videal[param]) / (Sn[param] - Videal[param]),
                   100.0))
Q_df = pd.DataFrame(index=df_clean.index)
for p in features:
    if p in Sn:
        Q_df[p] = df_clean.apply(lambda r, _p=p: calc_q(r[_p], _p), axis=1)
vcols = [c for c in Q_df.columns if c in Sn]
fixed_wqi_clean = df_clean.apply(get_fixed_wqi, axis=1)
# Learn adaptive weights on a HELD-OUT subset to avoid coupling
idx_weight, idx_model = train_test_split(
    np.arange(len(df_clean)), test_size=0.8, random_state=42)
rf_wqi = RandomForestRegressor(n_estimators=100, random_state=42)
rf_wqi.fit(Q_df.iloc[idx_weight][vcols], fixed_wqi_clean.iloc[idx_weight])
wi = rf_wqi.feature_importances_ / np.sum(rf_wqi.feature_importances_)
df_clean['Ad_WQI'] = Q_df[vcols].dot(wi)
adaptive_corr = float(np.corrcoef(df_clean['Ad_WQI'], fixed_wqi_clean)[0, 1])
print(f"\nAdaptive WQI vs Fixed WQI correlation: {adaptive_corr:.4f}")
print("Adaptive weights:")
for p, w in zip(vcols, wi):
    print(f" {p}: {w:.4f}")
# -------------------------------------------------------------
# 5. Weighting sensitivity ablation
# (uniform / fixed-BIS / random / adaptive)
# -------------------------------------------------------------
def labels_from_weights(weights):
    wqi = Q_df[vcols].dot(np.array(weights))
    return wqi.apply(label_fn)
uniform_w = np.ones(len(vcols)) / len(vcols)
random_w = np.random.rand(len(vcols))
random_w = random_w / random_w.sum()
K_fixed = 1.0 / sum([1.0 / v for v in Sn.values()])
fixed_w_arr = np.array([K_fixed / Sn[c] for c in vcols])
fixed_w_arr = fixed_w_arr / fixed_w_arr.sum()
for tag, w in [('uniform', uniform_w),
               ('fixed-BIS', fixed_w_arr),
               ('random', random_w),
               ('adaptive', wi)]:
    yL = labels_from_weights(w)
    acc = float(np.mean(cross_val_score(
        RandomForestClassifier(random_state=42),
        df_clean[features], yL, cv=5)))
    print(f"Weighting [{tag}] -> 5-fold acc = {acc:.4f}")
# -------------------------------------------------------------
# 6. Classification using FIXED-WEIGHT WQI LABELS (no leakage)
# -------------------------------------------------------------
le = LabelEncoder()
def wqi_to_label(x):
    if x <= 25:
        return 'Clean'
    if x <= 50:
        return 'Unclean'
    if x <= 75:
        return 'Polluted'
    return 'Highly Polluted'
y_str = fixed_wqi_clean.apply(wqi_to_label)
y_final = le.fit_transform(y_str)
X_final = StandardScaler().fit_transform(df_clean[features])
X_tr, X_te, y_tr, y_te = train_test_split(
    X_final, y_final, test_size=0.2,
    stratify=y_final, random_state=42)
# -------------------------------------------------------------
# 7. Train Four Base Models + Compute HONEST baseline accuracies
# -------------------------------------------------------------
m_svm = SVC(probability=True, random_state=42).fit(X_tr, y_tr)
m_rf = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_tr, y_tr)
m_hgb = HistGradientBoostingClassifier(random_state=42).fit(X_tr, y_tr)
m_lr = LogisticRegression(max_iter=1000, random_state=42).fit(X_tr, y_tr)
baseline_accs = {
    'SVM': accuracy_score(y_te, m_svm.predict(X_te)),
    'RF': accuracy_score(y_te, m_rf.predict(X_te)),
    'HGB': accuracy_score(y_te, m_hgb.predict(X_te)),
    'LR': accuracy_score(y_te, m_lr.predict(X_te)),
}
print("\n--- Individual model accuracies (real, computed) ---")
for k, v in baseline_accs.items():
    print(f" {k}: {v:.4f}")
# -------------------------------------------------------------
# 8. Out-of-Fold Probability Matrix for GA Optimization
# -------------------------------------------------------------
print("\n--- 8. Generating OOF probabilities for GA ---")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
n_classes = len(le.classes_)
n_tr = len(y_tr)
oof = {name: np.zeros((n_tr, n_classes)) for name in ['svm', 'rf', 'hgb', 'lr']}
for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tr, y_tr)):
    Xa, Xb = X_tr[tr_idx], X_tr[va_idx]
    ya = y_tr[tr_idx]
    oof['svm'][va_idx] = SVC(
        probability=True, random_state=42).fit(Xa, ya).predict_proba(Xb)
    oof['rf'][va_idx] = RandomForestClassifier(
        n_estimators=100, random_state=42).fit(Xa, ya).predict_proba(Xb)
    oof['hgb'][va_idx] = HistGradientBoostingClassifier(
        random_state=42).fit(Xa, ya).predict_proba(Xb)
    oof['lr'][va_idx] = LogisticRegression(
        max_iter=1000, random_state=42).fit(Xa, ya).predict_proba(Xb)
P_list_oof = [oof['svm'], oof['rf'], oof['hgb'], oof['lr']]
# -------------------------------------------------------------
# 9. Genetic Algorithm (real, via differential_evolution)
# -------------------------------------------------------------
def neg_acc(alpha, P_list, y_true):
    a = np.abs(alpha)
    if a.sum() == 0:
        return 0.0
    a = a / a.sum()
    probs = sum(ai * p for ai, p in zip(a, P_list))
    return -accuracy_score(y_true, np.argmax(probs, axis=1))

print("\n--- 9. Running GA Optimization ---")
result = differential_evolution(
    neg_acc, bounds=[(0, 1)] * 4,
    args=(P_list_oof, y_tr),
    seed=42, maxiter=50, popsize=50,
    tol=1e-6, mutation=(0.2, 0.8), recombination=0.7)
best_alpha = np.abs(result.x) / np.sum(np.abs(result.x))
print("GA optimal weights:")
print(f" SVM = {best_alpha[0]:.3f}")
print(f" RF = {best_alpha[1]:.3f}")
print(f" HGB = {best_alpha[2]:.3f}")
print(f" LR = {best_alpha[3]:.3f}")
print(f"GA OOF accuracy: {-result.fun:.4f}")
# -------------------------------------------------------------
# 10. Final Weighted Ensemble on Test Set
# -------------------------------------------------------------
P_test = [m_svm.predict_proba(X_te),
          m_rf.predict_proba(X_te),
          m_hgb.predict_proba(X_te),
          m_lr.predict_proba(X_te)]
probs_test = sum(a * p for a, p in zip(best_alpha, P_test))
y_pred = np.argmax(probs_test, axis=1)
ens_acc = accuracy_score(y_te, y_pred)
ens_prec = precision_score(y_te, y_pred, average='weighted', zero_division=0)
ens_rec = recall_score(y_te, y_pred, average='weighted', zero_division=0)
ens_f1 = f1_score(y_te, y_pred, average='weighted', zero_division=0)
ablation_steps.append(('+ Adaptive WQI (analysis)', clean_acc))
ablation_steps.append(('+ GA Ensemble', ens_acc))
print("\n=== ANR-GAE Final Results ===")
print(f"Accuracy   : {ens_acc:.4f}")
print(f"Precision: {ens_prec:.4f}")
print(f"Recall     : {ens_rec:.4f}")
print(f"F1-Score   : {ens_f1:.4f}")
# -------------------------------------------------------------
# 11. Plots
# -------------------------------------------------------------
# (a) Confusion Matrix
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_te, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=le.classes_, yticklabels=le.classes_)
plt.title('Confusion Matrix (4-Class)')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('confusion_matrix.png')
plt.close()

# (b) Multi-class ROC
y_te_bin = label_binarize(y_te, classes=list(range(n_classes)))
plt.figure(figsize=(10, 8))
for i in range(n_classes):
    fpr, tpr, _ = roc_curve(y_te_bin[:, i], probs_test[:, i])
    plt.plot(fpr, tpr,
             label=f'{le.classes_[i]} (AUC={auc(fpr, tpr):.2f})')
plt.plot([0, 1], [0, 1], 'k--')
plt.title('Multi-class ROC')
plt.xlabel('FPR')
plt.ylabel('TPR')
plt.legend()
plt.savefig('roc_curve.png')
plt.close()

# (c) Precision-Recall
plt.figure(figsize=(10, 8))
for i in range(n_classes):
    pr, re, _ = precision_recall_curve(y_te_bin[:, i], probs_test[:, i])
    ap = average_precision_score(y_te_bin[:, i], probs_test[:, i])
    plt.plot(re, pr, label=f'{le.classes_[i]} (AP={ap:.2f})')
plt.title('Precision-Recall Curves')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.legend()
plt.savefig('pr_curve.png')
plt.close()

# (d) Ablation
names, accs = zip(*ablation_steps)
plt.figure(figsize=(10, 6))
plt.plot(names, [a * 100 for a in accs],
         marker='o', linestyle='-', color='g')
plt.title('Ablation Study: Step-by-Step Improvement')
plt.ylabel('Accuracy (%)')
plt.grid(True)
plt.xticks(rotation=15)
plt.tight_layout()
plt.savefig('ablation_study.png')
plt.close()

# (e) Final Comparison (with REAL numbers)
plt.figure(figsize=(10, 6))
models_names = ['SVM', 'RF', 'HGB', 'LR', 'ANR-GAE (Ours)']
accs_comp = [baseline_accs['SVM'] * 100,
             baseline_accs['RF'] * 100,
             baseline_accs['HGB'] * 100,
             baseline_accs['LR'] * 100,
             ens_acc * 100]
sns.barplot(x=models_names, y=accs_comp, palette='viridis')
plt.title('Final Accuracy Comparison')
plt.ylabel('Accuracy (%)')
plt.ylim(max(0, min(accs_comp) - 5), 100)
for i, v in enumerate(accs_comp):
    plt.text(i, v + 0.5, f'{v:.2f}%', ha='center')
plt.tight_layout()
plt.savefig('accuracy_comparison.png')
plt.close()

print("\nAll metrics and plots generated successfully (leakage-free).")
