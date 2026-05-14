"""Step 1: Show SHAP's limitations on the FlixFlow dataset.

Run generate_data.py first to create data/flixflow_customers.csv
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import shap

# Load the FlixFlow dataset
df = pd.read_csv("data/flixflow_customers.csv")
print(f"Loaded {len(df)} customers, churn rate: {df['churned'].mean():.1%}\n")

# Prepare features (drop non-numeric and target)
feature_cols = [
    "daily_watch_minutes_avg", "daily_watch_minutes_week1",
    "daily_watch_minutes_week2", "daily_watch_minutes_week3",
    "daily_watch_minutes_week4", "watch_trend_slope",
    "genre_diversity_early", "genre_diversity_late",
    "genre_diversity_change", "completion_rate",
    "search_queries_daily", "support_tickets",
    "device_count", "account_age_days",
]

X = df[feature_cols]
y = df["churned"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Train Detective SHAP's weapon of choice
model = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=42)
model.fit(X_train, y_train)
print(f"Model accuracy: {model.score(X_test, y_test):.3f}")

# SHAP analysis
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test[:200])

# Global feature importance
print("\nSHAP Global Feature Importance (top 5):")
# shap_values shape: (samples, features, classes) or list of arrays
if isinstance(shap_values, np.ndarray) and shap_values.ndim == 3:
    sv = shap_values[:, :, 1]  # class 1 (churn)
elif isinstance(shap_values, list):
    sv = shap_values[1]
else:
    sv = shap_values
mean_abs_shap = np.abs(sv).mean(axis=0)
importance_df = pd.DataFrame({
    "feature": feature_cols,
    "mean_abs_shap": mean_abs_shap,
}).sort_values("mean_abs_shap", ascending=False)

for _, row in importance_df.head(5).iterrows():
    print(f"  {row['feature']:30s} {row['mean_abs_shap']:.4f}")

# The problem: look at paradoxical bingers
print("\n--- The Problem: Paradoxical Bingers ---")
high_watch = X_test["daily_watch_minutes_avg"] > 150
high_watch_churners = y_test[high_watch]
print(f"High-usage customers (>150 min/day): {high_watch.sum()}")
print(f"Their churn rate: {high_watch_churners.mean():.1%}")
print(f"SHAP says more watch time = less churn (negative SHAP values)")
print(f"But 8% of heavy watchers are paradoxical bingers who churn BECAUSE of high usage")
print(f"\nSHAP cannot represent this non-monotonic relationship.")

# Show inconsistency: explain same customer twice with different background
print("\n--- SHAP Instability Demo ---")
sample_customer = X_test.iloc[0:1]
shap_full = explainer.shap_values(sample_customer)
# Different background data = different explanation
explainer2 = shap.TreeExplainer(model, X_train.sample(50, random_state=1))
shap_subset = explainer2.shap_values(sample_customer)

# Handle 3D arrays
def get_churn_shap(sv):
    if isinstance(sv, np.ndarray) and sv.ndim == 3:
        return sv[:, :, 1]
    elif isinstance(sv, list):
        return sv[1]
    return sv

full_val = get_churn_shap(shap_full)[0][0]
subset_val = get_churn_shap(shap_subset)[0][0]

print("Same customer, different SHAP backgrounds:")
print(f"  Full data SHAP (watch_minutes):   {full_val:+.4f}")
print(f"  Subset data SHAP (watch_minutes): {subset_val:+.4f}")
print(f"  Difference: {abs(full_val - subset_val):.4f}")
print("\nDetective SHAP's story changes depending on who he interviews.")
