"""Deterministic synthetic generator for a multi-site impact evaluation
(4,000 households across 25 counties with intentionally imbalanced sample sizes)
to demonstrate partial pooling shrinkage vs. noisy unpooled OLS.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_multisite_impact_data(n_households_target: int = 4000, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate household resilience evaluation data with exact county ground truth."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    # 25 counties with wildly imbalanced sample sizes summing to exactly 4,000
    raw_sizes = np.array([
        420, 390, 360, 340, 310,
        290, 270, 250, 230, 210,
        180, 160, 130, 100, 80,
        60, 48, 40, 32, 26,
        22, 18, 16, 14, 12,
    ])
    # Adjust slightly to match 4,000 exactly
    diff = n_households_target - int(raw_sizes.sum())
    raw_sizes[0] += diff

    county_ids = [f"County_{i:02d}" for i in range(1, 26)]
    grand_mean_effect = 6.5  # True average intervention lift in resilience points
    tau_between = 2.4        # True between-county SD in treatment effect
    sigma_within = 11.5      # High household-level measurement noise

    true_intercepts = rng.normal(52.0, 4.5, size=25)
    true_effects = rng.normal(grand_mean_effect, tau_between, size=25)

    # Save ground-truth county metadata
    county_truth = pd.DataFrame({
        "county_id": county_ids,
        "sample_size": raw_sizes,
        "true_baseline_resilience": np.round(true_intercepts, 3),
        "true_treatment_effect": np.round(true_effects, 3),
    })

    rows: list[dict[str, object]] = []
    hh_counter = 1
    for c_idx, (c_id, n_c) in enumerate(zip(county_ids, raw_sizes)):
        # Balanced treatment assignment within county
        n_treat = n_c // 2
        treated = np.array([1] * n_treat + [0] * (n_c - n_treat), dtype=int)
        rng.shuffle(treated)

        baseline_wealth_z = rng.normal(0.0, 1.0, size=n_c)
        household_size = rng.integers(2, 9, size=n_c)

        resilience_score = (
            true_intercepts[c_idx]
            + true_effects[c_idx] * treated
            + 3.2 * baseline_wealth_z
            - 0.45 * household_size
            + rng.normal(0.0, sigma_within, size=n_c)
        )
        resilience_score = np.round(np.clip(resilience_score, 5.0, 100.0), 2)

        for j in range(n_c):
            rows.append({
                "household_id": f"HH_{hh_counter:05d}",
                "county_id": c_id,
                "treatment": int(treated[j]),
                "baseline_wealth_z": round(float(baseline_wealth_z[j]), 3),
                "household_size": int(household_size[j]),
                "resilience_score": float(resilience_score[j]),
            })
            hh_counter += 1

    hh_df = pd.DataFrame(rows)
    return hh_df, county_truth


def main() -> None:
    data_dir = Path(__file__).resolve().parent
    data_dir.mkdir(parents=True, exist_ok=True)

    hh_df, county_truth = generate_multisite_impact_data(n_households_target=4000, seed=42)
    hh_df.to_csv(data_dir / "multisite_households.csv", index=False)
    county_truth.to_csv(data_dir / "county_ground_truth.csv", index=False)

    print(f"Saved {len(hh_df):,} households across {len(county_truth)} counties.")
    print(f"Sample size range: min={county_truth['sample_size'].min()}, max={county_truth['sample_size'].max()}")
    print(f"True mean county effect: {county_truth['true_treatment_effect'].mean():.3f}")


if __name__ == "__main__":
    main()
