# Hierarchical Bayesian Impact Model

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/hierarchical-bayesian-impact-model/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/hierarchical-bayesian-impact-model](https://github.com/TanveerD1/hierarchical-bayesian-impact-model)

**Multi-Level Partial Pooling & Empirical Bayes Policy Evaluation for Public Health, Agriculture, and M&E Teams**

---

## Business Problem

In multi-site field evaluations, sample sizes are rarely balanced: urban flagship counties might survey **400+ households**, while remote rural districts yield only **12–25 observations**. Running naive, unpooled OLS regressions separately per county causes two severe decision errors:

- **Wildly exaggerated “winner” or “failure” sites** driven purely by small-sample noise.
- **Defunding effective programs** in remote regions where noisy confidence intervals cross zero or flip negative.

Leadership needs a principled multi-level estimator that shares statistical strength across sites without erasing real regional heterogeneity.

---

## Behavioral & Statistical Methodology

1. **Unpooled Baseline (`OLS` per County):** Estimates independent treatment effects with standard errors controlling for household wealth and size.
2. **Hierarchical Mixed-Effects / Empirical Bayes Model (`statsmodels.MixedLM`):**
   - Fits a random-intercept, random-slope multi-level model across all 25 counties simultaneously.
   - Computes Empirical Bayes posterior means and shrinkage weights dynamically determined by between-county variance ($\tau^2$) versus within-county sampling variance ($\text{SE}_j^2$).
   - Simulates **2,000 posterior draws per county** (`scipy`/`numpy`) to generate **95% Credible Intervals** and posterior probabilities of positive impact $P(\theta_j > 0)$.

---

## Simulated ROI Results

Evaluated on 4,000 households across 25 counties (sample sizes ranging from `N=12` to `N=420`):

- **Massive Error Reduction:** Partial pooling slashes overall county-level RMSE dramatically compared to unpooled OLS—with the largest gains occurring in **small counties (`N ≤ 40`)**.
- **Eliminates False Policy Conclusions:** Eliminates noisy sign-flip reversals caused by small-N variance while keeping large-county estimates anchored near their empirical data.
- **Transparent Shrinkage Audit:** Outputs exact shrinkage percentages and posterior probabilities per county (`outputs/county_impact_estimates.csv`).

*(Exact metrics are regenerated into `outputs/summary_metrics.json` and `outputs/summary_report.md`.)*

---

## Visual Results

*Static publication-grade previews (1200×700 px) rendered directly below. Interactive Plotly HTML counterparts are available in `outputs/`.*

### Multi-Site Impact Forest Plot (Partial Pooling vs. Unpooled OLS)
![Multi-Site Impact Forest Plot](outputs/county_forest_plot.png)

### Estimation Error vs. County Sample Size
![Estimation Error vs. County Sample Size](outputs/shrinkage_error_vs_n.png)

---

## Architecture Diagram

```mermaid
flowchart LR
    A["Multi-Site Household CSV\n(4,000 Households × 25 Counties)"] --> B["Naive Unpooled OLS\n(Per-County Estimates)"]
    A --> C["statsmodels MixedLM\n(Random Intercept & Slope)"]
    C --> D["Empirical Bayes Shrinkage &\n2,000 Posterior Draws"]
    B --> E["county_forest_plot.html\n(OLS vs. EB vs. Truth)"]
    D --> E
    D --> F["shrinkage_error_vs_n.html"]
    D --> G["county_impact_estimates.csv\n& summary_metrics.json"]
```

---

## Data Provenance, Assumptions & Limitations

- **Data Provenance:** All reported metrics, forest plots, and shrinkage tables are generated from a deterministic synthetic multi-site evaluation dataset (`data/generate_synthetic_data.py`, `seed=42`; 4,000 simulated households across 25 imbalanced counties, `N=12` to `N=420`) with known true county-level effects—**not** proprietary NGO, ministry, or household survey records.
- **Key Statistical Assumptions:**
  - **Exchangeability of County Effects:** Partial pooling assumes county random intercepts and treatment slopes are exchangeable draws from a shared population distribution prior to seeing outcomes. If structurally distinct regions (e.g., pastoralist arid counties vs. urban peri-metros) are pooled blindly without grouping covariates, shrinkage can pull true outliers toward the wrong grand mean.
  - **Empirical Bayes vs. Full MCMC:** Using `statsmodels.MixedLM` with Empirical Bayes point estimates of variance components ($\tau^2$) slightly understates hyperparameter uncertainty compared to a fully Bayesian MCMC sampler (e.g., PyMC/Stan), potentially yielding marginally narrower credible intervals in studies with very few clusters.
  - **Functional Form & Causal Identification:** Linear Gaussian residuals and covariate balance are assumed. Interpreting site-level slopes as *causal* impacts requires valid randomization—or, in observational rollouts, justified parallel-trends / conditional-independence assumptions with no unmeasured time-varying confounders.
- **Before Production Deployment:**
  - Audit county-level residual diagnostics, test sensitivity to alternative pooling structures (e.g., region-level covariates or heavy-tailed Student-*t* random effects), and cross-check narrow small-site intervals with a full MCMC run when the number of sites is small.
  - Obtain M&E lead and domain-specialist sign-off before using shrunk estimates for sub-national budget reallocation, pairing quantitative intervals with qualitative field verification in low-`N` regions.

---

## Quickstart Commands

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic imbalanced multi-site dataset (seed=42)
python data/generate_synthetic_data.py

# 3. Run hierarchical Empirical Bayes evaluation pipeline
python src/pipeline.py
```

**Generated Artifacts (`outputs/`):**
- `county_forest_plot.html` — Interactive forest plot comparing OLS, Empirical Bayes, and ground truth.
- `shrinkage_error_vs_n.html` — Error vs. sample-size visualization demonstrating variance collapse.
- `county_impact_estimates.csv` — County-level estimates, credible intervals, and shrinkage weights.
- `summary_metrics.json` & `summary_report.md` — Executive summary metrics.
