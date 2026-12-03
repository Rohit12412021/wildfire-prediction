"""
train_model.py
--------------
Preprocesses data, trains multiple classifiers to predict wildfire outbreaks,
selects the best model, and saves it to models/best_model.pkl
"""

import pandas as pd
import numpy as np
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, roc_auc_score)

os.makedirs("models", exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv("data/fire_weather_dataset.csv")

# Drop non-feature columns
drop_cols = ["date", "latitude", "longitude", "frp_mw"]
X = df.drop(columns=drop_cols + ["fire_outbreak"])
y = df["fire_outbreak"]

feature_names = X.columns.tolist()

print("=" * 60)
print("WILDFIRE PREDICTION — MODEL TRAINING")
print("=" * 60)
print(f"Features : {len(feature_names)}")
print(f"Samples  : {len(X)}")
print(f"Class balance — Fire: {y.sum()}  No-Fire: {(y==0).sum()}")

# ── Train / Test split ────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain set : {len(X_train)} samples")
print(f"Test  set : {len(X_test)}  samples")

# ── Feature scaling ───────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ── Define models ─────────────────────────────────────────────────────────────
models = {
    "Logistic Regression":    LogisticRegression(max_iter=1000, random_state=42),
    "K-Nearest Neighbors":    KNeighborsClassifier(n_neighbors=7),
    "Decision Tree":          DecisionTreeClassifier(max_depth=8, random_state=42),
    "Random Forest":          RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=100, random_state=42),
    "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=42),
}

# ── Train and evaluate all models ─────────────────────────────────────────────
cv    = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n--- Cross-Validation Results (5-Fold) ---")
print(f"{'Model':<28} {'CV Accuracy':>12}  {'Test Acc':>9}  {'ROC-AUC':>9}")
print("-" * 65)

for name, model in models.items():
    # Use scaled data for distance/linear models, raw for tree-based
    use_scaled = name in ["Logistic Regression", "K-Nearest Neighbors",
                           "Support Vector Machine"]
    Xtr = X_train_sc if use_scaled else X_train
    Xte = X_test_sc  if use_scaled else X_test

    cv_scores = cross_val_score(model, Xtr, y_train, cv=cv,
                                scoring="accuracy", n_jobs=-1)
    model.fit(Xtr, y_train)
    y_pred = model.predict(Xte)
    y_prob = model.predict_proba(Xte)[:, 1]

    acc    = accuracy_score(y_test, y_pred)
    auc    = roc_auc_score(y_test, y_prob)

    results[name] = {
        "model":       model,
        "scaled":      use_scaled,
        "cv_mean":     cv_scores.mean(),
        "cv_std":      cv_scores.std(),
        "test_acc":    acc,
        "roc_auc":     auc,
        "y_pred":      y_pred,
        "y_prob":      y_prob,
    }
    print(f"{name:<28} {cv_scores.mean():.4f} ± {cv_scores.std():.4f}  "
          f"{acc:.4f}    {auc:.4f}")

# ── Pick best model by ROC-AUC ────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["roc_auc"])
best      = results[best_name]
print(f"\nBest Model: {best_name}  (ROC-AUC = {best['roc_auc']:.4f})")

print("\n--- Classification Report (Best Model) ---")
print(classification_report(y_test, best["y_pred"],
                             target_names=["No Fire", "Fire"]))

print("--- Confusion Matrix ---")
cm = confusion_matrix(y_test, best["y_pred"])
print(cm)

# ── Save best model + scaler + metadata ──────────────────────────────────────
save_obj = {
    "model":          best["model"],
    "scaler":         scaler,
    "feature_names":  feature_names,
    "best_name":      best_name,
    "test_acc":       best["test_acc"],
    "roc_auc":        best["roc_auc"],
    "X_test":         X_test,
    "X_test_sc":      X_test_sc,
    "y_test":         y_test,
    "y_pred":         best["y_pred"],
    "y_prob":         best["y_prob"],
    "all_results":    {k: {kk: vv for kk, vv in v.items() if kk != "model"}
                       for k, v in results.items()},
    "scaled":         best["scaled"],
}

with open("models/best_model.pkl", "wb") as f:
    pickle.dump(save_obj, f)

print("\nModel saved to models/best_model.pkl")
print("Training complete.")
