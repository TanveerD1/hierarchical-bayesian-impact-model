# Hierarchical Bayesian Impact Model

> **Live Interactive Dashboard:** [https://tanveerd1.github.io/hierarchical-bayesian-impact-model/](https://tanveerd1.github.io/hierarchical-bayesian-impact-model/) · **Repository:** [github.com/TanveerD1/hierarchical-bayesian-impact-model](https://github.com/TanveerD1/hierarchical-bayesian-impact-model)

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
