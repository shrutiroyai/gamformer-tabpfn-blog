"""FlixFlow Dataset Generator — companion code for the GAMformer/TabPFN blog post.

Generates a synthetic streaming platform churn dataset with four hidden non-linear
patterns that SHAP struggles to explain but GAMformer/TabPFN handle naturally.

Usage:
    python generate_data.py              # Creates data/flixflow_customers.csv
    python generate_data.py --n 5000     # Smaller dataset for quick experiments
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_watch_pattern(honeymoon_intensity: float, is_paradoxical: bool, n_days: int = 30) -> np.ndarray:
    """Generate daily watch minutes over first 30 days.

    Honeymoon effect: high initial viewing that decays.
    Paradoxical bingers: maintain or increase viewing before churning.
    """
    base_minutes = 40 + np.random.exponential(20)

    if is_paradoxical:
        # These customers actually watch MORE over time — confuses linear models
        trend = np.linspace(base_minutes, base_minutes * 2.5, n_days)
    else:
        # Normal honeymoon decay: high start, drops off
        peak = base_minutes * (1 + honeymoon_intensity * 8)
        decay_rate = 0.05 + honeymoon_intensity * 0.15
        trend = peak * np.exp(-decay_rate * np.arange(n_days)) + base_minutes * 0.3

    noise = np.random.normal(0, 10, n_days)
    return np.clip(trend + noise, 0, 500)


def generate_genre_pattern(genre_wandering: float, n_days: int = 30) -> np.ndarray:
    """Generate daily genre diversity score (number of distinct genres watched).

    Genre wanderers try many genres early, then narrow down (or give up).
    """
    if genre_wandering > 1.5:
        # High wandering: starts diverse, crashes to 0-1
        early = np.random.poisson(genre_wandering * 3, n_days // 2)
        late = np.random.poisson(0.5, n_days - n_days // 2)
        return np.concatenate([early, late]).astype(float)
    else:
        # Stable viewer: consistent genre preference
        return np.random.poisson(1 + genre_wandering, n_days).astype(float)


def calculate_churn_probability(
    watch_minutes: np.ndarray,
    genre_diversity: np.ndarray,
    sunday_dropout: bool,
    is_paradoxical: bool,
) -> float:
    """The hidden churn function with four non-linear patterns.

    These patterns are what makes SHAP unreliable:
    1. Honeymoon cliff — threshold effect, not linear
    2. Genre wandering death spiral — interaction between early and late diversity
    3. Sunday night dropout — binary hidden variable
    4. Paradoxical bingers — high usage INCREASES churn (breaks SHAP's assumptions)
    """
    churn_prob = 0.08  # Base churn rate

    week1_avg = np.mean(watch_minutes[:7])
    week3_avg = np.mean(watch_minutes[14:21])

    # Pattern 1: Honeymoon cliff (non-linear threshold at 47 min drop)
    if week1_avg > 180 and week3_avg < 47:
        churn_prob += 0.55

    # Pattern 2: Genre wandering death spiral
    early_diversity = np.mean(genre_diversity[:10])
    late_diversity = np.mean(genre_diversity[20:30])
    if early_diversity > 3.0 and late_diversity < 1.0:
        churn_prob += 0.40

    # Pattern 3: Sunday night dropout (hidden binary effect)
    if sunday_dropout:
        churn_prob += 0.25

    # Pattern 4: Paradoxical bingers (high usage = churn signal)
    if is_paradoxical and np.mean(watch_minutes) > 150:
        churn_prob += 0.50

    return min(churn_prob, 0.95)


def generate_flixflow_dataset(n_customers: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate the full FlixFlow customer churn dataset."""
    np.random.seed(seed)

    customers = []

    for i in range(n_customers):
        # Customer behavioral profile
        honeymoon_intensity = np.random.beta(2, 5)
        genre_wandering = np.random.gamma(2, 0.3)
        sunday_dropout = np.random.random() < 0.15
        is_paradoxical = np.random.random() < 0.08

        # Generate time-series patterns
        watch_minutes = generate_watch_pattern(honeymoon_intensity, is_paradoxical)
        genre_diversity = generate_genre_pattern(genre_wandering)

        # Calculate true churn probability
        churn_prob = calculate_churn_probability(
            watch_minutes, genre_diversity, sunday_dropout, is_paradoxical
        )
        churned = int(np.random.random() < churn_prob)

        # Build feature row (what a model would see)
        customers.append({
            "customer_id": f"FLIX_{i:05d}",
            "daily_watch_minutes_avg": round(np.mean(watch_minutes), 1),
            "daily_watch_minutes_week1": round(np.mean(watch_minutes[:7]), 1),
            "daily_watch_minutes_week2": round(np.mean(watch_minutes[7:14]), 1),
            "daily_watch_minutes_week3": round(np.mean(watch_minutes[14:21]), 1),
            "daily_watch_minutes_week4": round(np.mean(watch_minutes[21:]), 1),
            "watch_trend_slope": round(np.polyfit(range(30), watch_minutes, 1)[0], 3),
            "genre_diversity_early": round(np.mean(genre_diversity[:10]), 2),
            "genre_diversity_late": round(np.mean(genre_diversity[20:]), 2),
            "genre_diversity_change": round(
                np.mean(genre_diversity[20:]) - np.mean(genre_diversity[:10]), 2
            ),
            "completion_rate": round(np.random.beta(3, 2) * (0.5 if churned else 0.85), 3),
            "search_queries_daily": int(np.random.poisson(4 if not churned else 9)),
            "support_tickets": int(np.random.poisson(0.5 if not churned else 2.5)),
            "device_count": int(np.random.choice([1, 2, 3, 4], p=[0.3, 0.4, 0.2, 0.1])),
            "subscription_tier": np.random.choice(
                ["Basic", "Standard", "Premium"], p=[0.4, 0.4, 0.2]
            ),
            "account_age_days": int(np.random.exponential(180) + 30),
            "referral_source": np.random.choice(
                ["organic", "paid_ad", "referral", "app_store"], p=[0.3, 0.3, 0.2, 0.2]
            ),
            "churned": churned,
        })

    df = pd.DataFrame(customers)
    return df


def main():
    parser = argparse.ArgumentParser(description="Generate FlixFlow churn dataset")
    parser.add_argument("--n", type=int, default=10000, help="Number of customers")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output", default="data/flixflow_customers.csv", help="Output path")
    args = parser.parse_args()

    df = generate_flixflow_dataset(n_customers=args.n, seed=args.seed)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)

    print(f"Generated {len(df)} customers -> {output_path}")
    print(f"\nDataset summary:")
    print(f"  Churn rate: {df['churned'].mean():.1%}")
    print(f"  Features: {len(df.columns) - 2} (excluding customer_id and target)")
    print(f"\nHidden patterns baked in:")
    print(f"  - Honeymoon cliff: week1 > 180 min AND week3 < 47 min -> high churn")
    print(f"  - Genre death spiral: early diversity > 3 AND late < 1 -> churn")
    print(f"  - Sunday dropout: ~15% of customers have hidden binary trigger")
    print(f"  - Paradoxical bingers: ~8% churn BECAUSE of high usage")
    print(f"\nSample rows:")
    print(df.head(3).to_string(index=False))


if __name__ == "__main__":
    main()
