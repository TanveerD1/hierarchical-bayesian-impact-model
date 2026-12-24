# Hierarchical Bayesian Impact Model — Execution Summary

- **Scope:** 4,000 households across 25 counties (min N = 12, max N = 412)
- **Pooled Grand Mean Treatment Effect:** +7.01 pts (SE = 0.59)
- **Between-County Effect SD (τ):** 1.92 pts

## Accuracy vs. True County Effects

| Cohort | Unpooled OLS RMSE | Empirical Bayes RMSE | Error Reduction |
|---|---:|---:|---:|
| All 25 Counties | 4.73 | 1.12 | 76.2% |
| Small Counties (N ≤ 40, k=8) | 8.13 | 1.06 | 87.0% |

- **False Negative Sign Flips (Est ≤ 0):** OLS = 2 vs. Empirical Bayes = 0
- **Average Shrinkage in Small Counties:** 88.9%
