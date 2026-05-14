"""Step 4: Head-to-head comparison — SHAP vs GAM vs TabPFN on FlixFlow.

This script produces the comparison charts and metrics for the blog post.

pip install pygam tabpfn shap scikit-learn matplotlib seaborn
"""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from pygam import LogisticGAM, s, f
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNClassifier

Path("output").mkdir(exist_ok=True)

# Load data
df = pd.read_csv("data/flixflow_customers.csv")

feature_cols = [
    "daily_watch_minutes_avg", "daily_watch_minutes_week1",
    "daily_watch_minutes_week3", "watch_trend_slope",
    "genre_diversity_early", "genre_diversity_late",
    "genre_diversity_change", "completion_rate",
    "search_queries_daily", "support_tickets",
    "device_count", "account_age_days",
]

X = df[feature_cols].values
y = df["churned"].values

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
X_train_small = X_train[:1000]  # TabPFN-friendly size
y_train_small = y_train[:1000]

results = {}

# --- Random Forest + SHAP ---
print("Training RandomForest...")
t0 = time.time()
rf = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
rf.fit(X_train, y_train)
results["RF + SHAP"] = {
    "train_time": time.time() - t0,
    "accuracy": accuracy_score(y_test, rf.predict(X_test)),
    "auc": roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]),
    "interpretability": "Post-hoc (approximate)",
    "data_needed": len(X_train),
}

# --- GAM (GAMformer philosophy) ---
print("Training GAM...")
t0 = time.time()
gam = LogisticGAM(
    s(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + s(7) + s(8) + s(9) + f(10) + s(11)
)
gam.fit(X_train, y_train)
results["GAM (GAMformer)"] = {
    "train_time": time.time() - t0,
    "accuracy": accuracy_score(y_test, gam.predict(X_test)),
    "auc": roc_auc_score(y_test, gam.predict_proba(X_test)),
    "interpretability": "Inherent (exact curves)",
    "data_needed": len(X_train),
}

# --- TabPFN ---
print("Running TabPFN...")
t0 = time.time()
tabpfn = TabPFNClassifier(device="cpu", N_ensemble_configurations=16)
tabpfn.fit(X_train_small, y_train_small)
results["TabPFN"] = {
    "train_time": time.time() - t0,
    "accuracy": accuracy_score(y_test, tabpfn.predict(X_test)),
    "auc": roc_auc_score(y_test, tabpfn.predict_proba(X_test)[:, 1]),
    "interpretability": "In-context (emergent)",
    "data_needed": 1000,
}

# --- Results Table ---
print("\n" + "=" * 70)
print(f"{'Method':<18} {'Accuracy':<10} {'AUC':<8} {'Train':<10} {'Data':<8} {'Interpretability'}")
print("-" * 70)
for method, r in results.items():
    print(
        f"{method:<18} {r['accuracy']:<10.3f} {r['auc']:<8.3f} "
        f"{r['train_time']:<10.2f}s {r['data_needed']:<8} {r['interpretability']}"
    )
print("=" * 70)

# --- Visualization: The Honeymoon Cliff ---
print("\nGenerating comparison plots...")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Plot 1: SHAP feature importance (bars — no curves)
import shap
explainer = shap.TreeExplainer(rf)
shap_values = explainer.shap_values(X_test[:100])
mean_shap = np.abs(shap_values[1]).mean(axis=0)
top_idx = np.argsort(mean_shap)[-6:]

axes[0].barh([feature_cols[i] for i in top_idx], mean_shap[top_idx], color="coral")
axes[0].set_title("SHAP: Linear Importance\n(No curves, no thresholds)", fontweight="bold")
axes[0].set_xlabel("Mean |SHAP value|")

# Plot 2: GAM shape function for week3 watch minutes
XX = gam.generate_X_grid(term=2, n=100)
pdep, confi = gam.partial_dependence(term=2, X=XX, width=0.95)
axes[1].plot(XX[:, 2], pdep, "b-", linewidth=2.5)
axes[1].fill_between(XX[:, 2], confi[:, 0], confi[:, 1], alpha=0.2, color="blue")
axes[1].axhline(0, color="gray", linestyle="--", alpha=0.5)
axes[1].axvline(47, color="red", linestyle="--", alpha=0.7, label="Cliff @ 47 min")
axes[1].set_title("GAM: Smooth Curve\n(Reveals the 47-minute cliff!)", fontweight="bold")
axes[1].set_xlabel("Week 3 avg watch minutes")
axes[1].set_ylabel("Effect on churn probability")
axes[1].legend()

# Plot 3: TabPFN confidence distribution
tabpfn_proba = tabpfn.predict_proba(X_test)[:, 1]
axes[2].hist(tabpfn_proba[y_test == 0], bins=30, alpha=0.6, label="Retained", color="green")
axes[2].hist(tabpfn_proba[y_test == 1], bins=30, alpha=0.6, label="Churned", color="red")
axes[2].set_title("TabPFN: Prediction Confidence\n(Clean separation, zero training)", fontweight="bold")
axes[2].set_xlabel("Predicted churn probability")
axes[2].legend()

plt.suptitle("The Three Detectives: Same Data, Different Stories", fontsize=14, y=1.02)
plt.tight_layout()
plt.savefig("output/three_detectives_comparison.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: output/three_detectives_comparison.png")
