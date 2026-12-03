"""
explore_data.py
---------------
Loads the Fire Weather Dataset, prints statistics, checks for missing values,
and saves exploratory plots to plots/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("plots", exist_ok=True)

# ── Load data ─────────────────────────────────────────────────────────────────
df = pd.read_csv("data/fire_weather_dataset.csv")

print("=" * 60)
print("WILDFIRE PREDICTION — DATA EXPLORATION")
print("=" * 60)
print(f"\nDataset shape : {df.shape}")
print(f"Columns       : {list(df.columns)}")
print("\n--- Class Distribution ---")
counts = df["fire_outbreak"].value_counts()
print(f"  No Fire  (0): {counts[0]}  ({counts[0]/len(df)*100:.1f}%)")
print(f"  Fire     (1): {counts[1]}  ({counts[1]/len(df)*100:.1f}%)")

print("\n--- Missing Values ---")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "  No missing values found.")

print("\n--- Basic Statistics (numeric columns) ---")
print(df.describe().T.to_string())

# ── Plot 1: Class distribution bar chart ─────────────────────────────────────
fig, ax = plt.subplots(figsize=(5, 4))
ax.bar(["No Fire", "Fire"], [counts[0], counts[1]],
       color=["steelblue", "tomato"], edgecolor="black")
ax.set_title("Class Distribution", fontsize=14, fontweight="bold")
ax.set_ylabel("Count")
for i, v in enumerate([counts[0], counts[1]]):
    ax.text(i, v + 10, str(v), ha="center", fontweight="bold")
plt.tight_layout()
plt.savefig("plots/01_class_distribution.png", dpi=120)
plt.close()
print("\n[Saved] plots/01_class_distribution.png")

# ── Plot 2: Correlation heatmap ───────────────────────────────────────────────
numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
corr = df[numeric_cols].corr()

fig, ax = plt.subplots(figsize=(16, 14))
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=False, cmap="RdYlGn_r",
            linewidths=0.3, ax=ax, cbar_kws={"shrink": 0.7})
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/02_correlation_heatmap.png", dpi=120)
plt.close()
print("[Saved] plots/02_correlation_heatmap.png")

# ── Plot 3: Key feature distributions by class ────────────────────────────────
key_features = [
    "temperature_c", "relative_humidity", "wind_speed_kmh",
    "drought_index_kbdi", "fwi", "fuel_moisture_pct",
    "soil_moisture", "ndvi"
]
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
for i, feat in enumerate(key_features):
    fire = df[df["fire_outbreak"] == 1][feat]
    nofire = df[df["fire_outbreak"] == 0][feat]
    axes[i].hist(nofire, bins=30, alpha=0.6, color="steelblue", label="No Fire", density=True)
    axes[i].hist(fire,   bins=30, alpha=0.6, color="tomato",    label="Fire",    density=True)
    axes[i].set_title(feat.replace("_", " ").title(), fontsize=10)
    axes[i].set_ylabel("Density")
    axes[i].legend(fontsize=8)
fig.suptitle("Feature Distributions: Fire vs No-Fire", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("plots/03_feature_distributions.png", dpi=120)
plt.close()
print("[Saved] plots/03_feature_distributions.png")

# ── Plot 4: Correlation with target ───────────────────────────────────────────
target_corr = corr["fire_outbreak"].drop("fire_outbreak").sort_values()
colors = ["tomato" if v > 0 else "steelblue" for v in target_corr]
fig, ax = plt.subplots(figsize=(8, 10))
ax.barh(target_corr.index, target_corr.values, color=colors, edgecolor="black")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Feature Correlation with Fire Outbreak", fontsize=13, fontweight="bold")
ax.set_xlabel("Pearson Correlation")
plt.tight_layout()
plt.savefig("plots/04_target_correlation.png", dpi=120)
plt.close()
print("[Saved] plots/04_target_correlation.png")

print("\nData exploration complete.")
