"""
evaluate_model.py
-----------------
Loads the saved best model and generates all evaluation plots:
  - Confusion matrix
  - ROC curve
  - Precision-Recall curve
  - Feature importances
  - Model comparison bar chart
"""

import pickle
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.metrics import (
    confusion_matrix, roc_curve, auc,
    precision_recall_curve, average_precision_score
)

os.makedirs("plots", exist_ok=True)

# ── Load saved model data ─────────────────────────────────────────────────────
with open("models/best_model.pkl", "rb") as f:
    data = pickle.load(f)

model         = data["model"]
scaler        = data["scaler"]
feature_names = data["feature_names"]
best_name     = data["best_name"]
X_test        = data["X_test"]
X_test_sc     = data["X_test_sc"]
y_test        = data["y_test"]
y_pred        = data["y_pred"]
y_prob        = data["y_prob"]
all_results   = data["all_results"]

print("=" * 60)
print("WILDFIRE PREDICTION — MODEL EVALUATION")
print("=" * 60)
print(f"Best Model : {best_name}")
print(f"Test Acc   : {data['test_acc']:.4f}")
print(f"ROC-AUC    : {data['roc_auc']:.4f}")

# ── Plot 1: Confusion Matrix ──────────────────────────────────────────────────
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["No Fire", "Fire"],
            yticklabels=["No Fire", "Fire"], ax=ax,
            linewidths=1, cbar=False)
ax.set_xlabel("Predicted", fontsize=11)
ax.set_ylabel("Actual", fontsize=11)
ax.set_title(f"Confusion Matrix\n{best_name}", fontsize=12, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/05_confusion_matrix.png", dpi=120)
plt.close()
print("[Saved] plots/05_confusion_matrix.png")

# ── Plot 2: ROC Curve ─────────────────────────────────────────────────────────
fpr, tpr, _ = roc_curve(y_test, y_prob)
roc_auc      = auc(fpr, tpr)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(fpr, tpr, color="tomato", lw=2,
        label=f"ROC curve (AUC = {roc_auc:.4f})")
ax.plot([0, 1], [0, 1], "k--", lw=1.2, label="Random Classifier")
ax.fill_between(fpr, tpr, alpha=0.1, color="tomato")
ax.set_xlabel("False Positive Rate", fontsize=11)
ax.set_ylabel("True Positive Rate", fontsize=11)
ax.set_title(f"ROC Curve — {best_name}", fontsize=12, fontweight="bold")
ax.legend(loc="lower right")
ax.set_xlim([0, 1]); ax.set_ylim([0, 1.02])
plt.tight_layout()
plt.savefig("plots/06_roc_curve.png", dpi=120)
plt.close()
print("[Saved] plots/06_roc_curve.png")

# ── Plot 3: Precision-Recall Curve ───────────────────────────────────────────
precision, recall, _ = precision_recall_curve(y_test, y_prob)
ap = average_precision_score(y_test, y_prob)
fig, ax = plt.subplots(figsize=(6, 5))
ax.plot(recall, precision, color="steelblue", lw=2,
        label=f"AP = {ap:.4f}")
ax.fill_between(recall, precision, alpha=0.1, color="steelblue")
ax.set_xlabel("Recall", fontsize=11)
ax.set_ylabel("Precision", fontsize=11)
ax.set_title(f"Precision-Recall Curve — {best_name}", fontsize=12, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.savefig("plots/07_precision_recall_curve.png", dpi=120)
plt.close()
print("[Saved] plots/07_precision_recall_curve.png")

# ── Plot 4: Feature Importances (tree-based models) ──────────────────────────
if hasattr(model, "feature_importances_"):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:15]   # top 15
    fig, ax = plt.subplots(figsize=(9, 6))
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, 15))
    ax.barh([feature_names[i] for i in idx[::-1]],
             importances[idx[::-1]], color=colors[::-1], edgecolor="black")
    ax.set_xlabel("Importance Score", fontsize=11)
    ax.set_title(f"Top 15 Feature Importances — {best_name}",
                 fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("plots/08_feature_importances.png", dpi=120)
    plt.close()
    print("[Saved] plots/08_feature_importances.png")

    # Print top 10
    print("\n--- Top 10 Important Features ---")
    for rank, i in enumerate(idx[:10], 1):
        print(f"  {rank:>2}. {feature_names[i]:<35} {importances[i]:.4f}")
else:
    print(f"\n[Note] {best_name} does not expose feature importances.")

# ── Plot 5: Model Comparison ──────────────────────────────────────────────────
model_names = list(all_results.keys())
test_accs   = [all_results[m]["test_acc"] for m in model_names]
roc_aucs    = [all_results[m]["roc_auc"]  for m in model_names]

x = np.arange(len(model_names))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 5))
bars1 = ax.bar(x - width/2, test_accs, width, label="Test Accuracy",
               color="steelblue", edgecolor="black")
bars2 = ax.bar(x + width/2, roc_aucs,  width, label="ROC-AUC",
               color="tomato",    edgecolor="black")

ax.set_xticks(x)
ax.set_xticklabels(model_names, rotation=20, ha="right", fontsize=9)
ax.set_ylim(0.5, 1.05)
ax.set_ylabel("Score", fontsize=11)
ax.set_title("Model Comparison — Accuracy & ROC-AUC",
             fontsize=13, fontweight="bold")
ax.legend()
ax.axhline(1.0, color="gray", lw=0.8, linestyle="--")

for bar in bars1:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)
for bar in bars2:
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
            f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

plt.tight_layout()
plt.savefig("plots/09_model_comparison.png", dpi=120)
plt.close()
print("[Saved] plots/09_model_comparison.png")

print("\nAll evaluation plots saved to plots/")
print("Evaluation complete.")
