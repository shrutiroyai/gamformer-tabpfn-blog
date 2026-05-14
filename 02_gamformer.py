"""Step 2: GAMformer-style interpretable model on FlixFlow data.

Shows how GAM-based approaches reveal smooth non-linear curves that SHAP misses.
Uses pygam (pip install pygam) as a practical GAM implementation that mirrors
GAMformer's philosophy of inherent interpretability.

pip install pygam matplotlib
"""

import matplotlib
matplotlib.use("Agg")

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
from pygam import LogisticGAM, s, f
import matplotlib.pyplot as plt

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

# Detective GAM: sees curves, not just linear contributions
# s() = smooth spline term, f() = factor term
gam = LogisticGAM(
    s(0) + s(1) + s(2) + s(3) + s(4) + s(5) + s(6) + s(7) + s(8) + s(9) + f(10) + s(11)
)
gam.fit(X_train, y_train)

# Evaluate
y_pred = gam.predict(X_test)
y_proba = gam.predict_proba(X_test)
print(f"GAM Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"GAM AUC: {roc_auc_score(y_test, y_proba):.3f}")

# THE KEY ADVANTAGE: Inherent interpretability via shape functions
print("\n--- Detective GAM's Crystal Clear Vision ---")
print("Unlike SHAP, these curves ARE the model. No post-hoc approximation.\n")

fig, axes = plt.subplots(3, 4, figsize=(16, 12))
axes = axes.flatten()

for i, (ax, feature_name) in enumerate(zip(axes, feature_cols)):
    if i == 10:  # device_count is a factor term, skip plotting
        ax.set_title(f"{feature_name}\n(categorical)", fontsize=9)
        ax.text(0.5, 0.5, "Factor term", ha="center", va="center", transform=ax.transAxes)
        continue

    try:
        XX = gam.generate_X_grid(term=i, n=100)
        pdep, confi = gam.partial_dependence(term=i, X=XX, width=0.95)

        ax.plot(XX[:, i], pdep, "b-", linewidth=2)
        ax.fill_between(XX[:, i], confi[:, 0], confi[:, 1], alpha=0.2, color="blue")
        ax.set_title(feature_name, fontsize=9)
        ax.set_ylabel("Effect on churn")
        ax.axhline(0, color="gray", linestyle="--", alpha=0.5)
    except Exception:
        ax.set_title(f"{feature_name}\n(error)", fontsize=9)

plt.suptitle(
    "Detective GAM: Shape Functions (The Curves SHAP Never Showed You)",
    fontsize=14, fontweight="bold"
)
plt.tight_layout()
plt.savefig("output/gam_shape_functions.png", dpi=150, bbox_inches="tight")
plt.close()
print("\nSaved: output/gam_shape_functions.png")
print("Open with: open output/gam_shape_functions.png")

# Highlight the key discovery: the 47-minute cliff
print("\n--- The Honeymoon Cliff (Week 3 Watch Minutes) ---")
try:
    XX = gam.generate_X_grid(term=2, n=200)
    # Fix categorical column to valid value
    XX[:, 10] = 1.0
    pdep, _ = gam.partial_dependence(term=2, X=XX, width=0.95)

    cliff_idx = np.argmax(np.abs(np.gradient(pdep)))
    cliff_value = XX[cliff_idx, 2]
    print(f"Maximum slope change at: {cliff_value:.1f} minutes/day")
    print(f"Below this threshold, churn probability spikes dramatically.")
    print(f"SHAP would show this as a linear 'less watching = more churn' — missing the cliff.")
except Exception as e:
    print(f"Could not compute cliff analysis: {e}")
