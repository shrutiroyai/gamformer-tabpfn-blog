"""Step 3: TabPFN on FlixFlow data — instant predictions without training.

TabPFN is a foundation model for tabular data. It performs in-context learning:
feed it training examples and a test point, and it predicts immediately.

pip install tabpfn
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from tabpfn import TabPFNClassifier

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

# TabPFN works best with smaller training sets (its superpower for low-data regimes)
# Use 1000 training examples to show its efficiency
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.7, random_state=42)
X_train_small = X_train[:1000]
y_train_small = y_train[:1000]

print(f"Training examples: {len(X_train_small)} (TabPFN doesn't need more)")
print(f"Test examples: {len(X_test)}")
print()

# Oracle TabPFN: No training ritual needed
print("--- Oracle TabPFN: Instant Divination ---")
tabpfn = TabPFNClassifier(device="cpu", N_ensemble_configurations=16)

start_time = time.time()
tabpfn.fit(X_train_small, y_train_small)
fit_time = time.time() - start_time

start_time = time.time()
y_pred = tabpfn.predict(X_test)
y_proba = tabpfn.predict_proba(X_test)[:, 1]
predict_time = time.time() - start_time

print(f"Fit time: {fit_time:.2f}s (just stores data — no gradient descent)")
print(f"Predict time: {predict_time:.2f}s for {len(X_test)} customers")
print(f"\nAccuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"AUC: {roc_auc_score(y_test, y_proba):.3f}")

# Compare: RandomForest with SAME small training set
from sklearn.ensemble import RandomForestClassifier

print("\n--- Comparison: Same Data, Different Detectives ---")
rf = RandomForestClassifier(n_estimators=100, random_state=42)

start_time = time.time()
rf.fit(X_train_small, y_train_small)
rf_fit_time = time.time() - start_time

rf_pred = rf.predict(X_test)
rf_proba = rf.predict_proba(X_test)[:, 1]

print(f"\n{'Method':<20} {'Accuracy':<12} {'AUC':<10} {'Train Time':<12}")
print("-" * 55)
print(f"{'TabPFN':<20} {accuracy_score(y_test, y_pred):<12.3f} {roc_auc_score(y_test, y_proba):<10.3f} {fit_time:<12.2f}s")
print(f"{'RandomForest':<20} {accuracy_score(y_test, rf_pred):<12.3f} {roc_auc_score(y_test, rf_proba):<10.3f} {rf_fit_time:<12.2f}s")

# Show where TabPFN finds patterns RF misses
print("\n--- Where TabPFN Outperforms: The Edge Cases ---")

# Find customers where TabPFN and RF disagree
disagreements = y_pred != rf_pred
disagree_idx = np.where(disagreements)[0]
print(f"TabPFN and RandomForest disagree on {disagreements.sum()} customers ({disagreements.mean():.1%})")

if len(disagree_idx) > 0:
    # Check who's right
    tabpfn_right = (y_pred[disagreements] == y_test[disagreements]).mean()
    rf_right = (rf_pred[disagreements] == y_test[disagreements]).mean()
    print(f"On disagreements — TabPFN correct: {tabpfn_right:.1%}, RF correct: {rf_right:.1%}")

    # What do these customers look like?
    disagree_df = pd.DataFrame(X_test[disagreements], columns=feature_cols)
    normal_df = pd.DataFrame(X_test[~disagreements], columns=feature_cols)

    print(f"\nCustomers where they disagree tend to have:")
    for col in ["daily_watch_minutes_avg", "genre_diversity_change", "watch_trend_slope"]:
        idx = feature_cols.index(col)
        disagree_mean = X_test[disagreements, idx].mean()
        normal_mean = X_test[~disagreements, idx].mean()
        if abs(disagree_mean - normal_mean) > 0.1 * abs(normal_mean):
            direction = "higher" if disagree_mean > normal_mean else "lower"
            print(f"  - {direction} {col}: {disagree_mean:.1f} vs {normal_mean:.1f}")

print("\nTabPFN catches non-linear interactions that tree-based models approximate crudely.")
