# Hierarchical Bayesian Impact Model

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/hierarchical-bayesian-impact-model/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/hierarchical-bayesian-impact-model](https://github.com/TanveerD1/hierarchical-bayesian-impact-model)

**Stop defunding effective rural programs because of tiny survey samples—partial pooling cuts county-level error by 76.23% overall and 87.03% in small districts.**

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** A multi-site evaluation engine that borrows statistical strength across all 25 counties at once so tiny rural samples (`n = 12` to `40`) do not produce wildly misleading program scores.
- **Who it is for:** NGO Directors, public-health ministers, agricultural program leads, philanthropy officers, and M&E directors allocating budgets across unequal regions.
- **What goes in:** Household survey data (`multisite_households.csv`, 4,000 households across 25 counties) with treatment status, baseline wealth, household size, and resilience score.
- **What comes out:** County-by-county impact estimates with honest 95% credible ranges and shrinkage audit percentages (`outputs/county_impact_estimates.csv`), two visual proof charts, and an executive summary.
- **Bottom-line business impact:** Slashes estimation error (RMSE) from **4.73 to 1.12 points (-76.23%)** across all counties—and from **8.13 to 1.06 points (-87.03%)** in small counties—completely eliminating **2 false negative sign flips** that would have falsely labeled working programs as failures.

---

## 3. The Real-World Business Problem (In Plain English)

When an NGO or government runs a program across 25 counties, survey sizes are never balanced. Big urban counties easily yield **350–412 households**, while remote rural districts might only return **12 to 25 completed surveys**.

If an analyst runs a separate scorecard for each county in isolation (naive unpooled regression):
- **A tiny unlucky district looks like a disaster** (for example, `County_25` with just 12 households reads **`-9.58` points**, making leadership think the program *hurt* families when the true effect was **`+6.66`**).
- **A tiny lucky district looks like a miracle** (`County_21` with 22 households spikes way above reality, tempting funders to over-invest in pure luck).

**This project solves the small-sample trap.** It uses *partial pooling* to blend each county's local data with the overall program average—trusting large counties' own numbers while gently steadying small, noisy counties.

---

## 4. The Psychology Behind Human Behavior Here

Why do smart leaders still fall for small-sample charts? Three classic decision biases cause misallocated budgets:

1. **Insensitivity to Sample Size (Law of Small Numbers):** Our brains intuitively treat an average from 12 households with almost the same confidence as an average from 412 households. Extreme numbers from tiny clinics, schools, or counties grab headlines even when they are mostly random luck.
2. **Negativity Bias & Loss Panic:** Seeing a red **`-9.58`** bar on a slide deck triggers instant fear of wasting donor funds—often leading executives to pull funding from remote regions that actually needed it most.
3. **False Precision & Overreaction:** Rewarding "top 3 winners" and punishing "bottom 3 losers" from noisy unpooled rankings wastes millions chasing random bounce instead of genuine regional performance differences.

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

> **Everyday Analogy:** Imagine judging a basketball player's true shooting skill after only 12 free throws versus 412 free throws. If someone makes 3 out of 12 (`25%`), you do not suddenly assume they are terrible—you blend their tiny streak with the league average. If someone has taken 412 shots, you trust their own percentage heavily. *Partial pooling* applies that exact common sense automatically using math.

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| :--- | :--- | :--- |
| **Unpooled OLS (Per-County)** | Scores every county completely alone, pretending the other 24 counties do not exist. | Produces wild error spikes in small regions, triggering knee-jerk defunding of working programs. |
| **Hierarchical Mixed-Effects (`MixedLM`)** | Reads all 4,000 households and 25 counties together in one connected model, separating real regional differences from random luck. | Prevents chasing noise while still letting genuinely stronger or weaker counties stand out. |
| **Random Intercept & Random Slope** | Allows each county to start at its own baseline resilience *and* experience a slightly different program boost. | Captures real local context (roads, markets, climate) instead of forcing one rigid number everywhere. |
| **Grand Mean Effect (`+7.01` pts, SE `0.59`)** | The overall average program lift across all 25 counties combined. | Serves as the steady anchor that tiny, noisy districts gently lean toward until they gather more data. |
| **Between-County SD (`τ = 1.92` pts)** | Measures how much true program impact actually varies from one county to the next. | Tells leadership whether local tailoring is worth the extra budget or if one core design works broadly. |
| **Within-County Noise (`11.74` pts)** | Typical household-to-household wobble inside the same county. | Explains why small surveys are so shaky—household variation dwarfs county differences (`ICC = 0.026`). |
| **Empirical Bayes Shrinkage (`88.9%` in small counties)** | The exact dial (0% to 100%) pulling a noisy local estimate toward the grand mean. Tiny counties lean heavily; huge counties barely move. | Eliminates guesswork with transparent, reproducible weights published for every single county. |
| **95% Credible Interval (2,000 Posterior Draws)** | Runs 2,000 simulated "what-if" outcomes to give an honest range where the county's true impact almost certainly lives. | Shows funders realistic best-case and worst-case outcomes instead of a misleading single dot. |
| **RMSE (Root Mean Squared Error)** | Typical size of the model's mistake compared against the known true county effect (lower is better). | Directly measures how much sharper your budget decisions get (`76.23%` less error overall; `87.03%` less in small counties). |
| **Negative Sign Flip (`Est ≤ 0`)** | Mistakenly labeling a *helpful* program as *zero or harmful* purely because of small-sample noise. | Drops from **2 false alarms** down to **0**, saving working remote programs from wrongful cancellation. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A["Input CSV<br/>multisite_households.csv<br/>(4,000 households × 25 counties)"] --> B["Naive Unpooled OLS<br/>25 separate county regressions"]
    A --> C["statsmodels MixedLM<br/>All 25 counties jointly<br/>(Random Intercept & Slope)"]
    C --> D["Empirical Bayes Shrinkage<br/>+ 2,000 Posterior Draws<br/>(95% Credible Intervals)"]
    B --> E["outputs/county_forest_plot.png<br/>& .html (OLS vs. EB vs. Truth)"]
    D --> E
    D --> F["outputs/shrinkage_error_vs_n.png<br/>& .html (Error collapse vs. N)"]
    D --> G["county_impact_estimates.csv<br/>summary_metrics.json & .md"]
```

1. **Load Household Evaluation Data (`data/multisite_households.csv`):** Reads 4,000 rows containing 6 exact columns: `household_id`, `county_id`, `treatment` (`0` = control, `1` = program), `baseline_wealth_z`, `household_size`, and outcome `resilience_score`. (Benchmark truth lives separately in `data/county_ground_truth.csv` strictly for scoring accuracy after modeling.)
2. **Run Naive Unpooled Baseline:** Estimates 25 independent per-county regressions controlling for wealth and household size, recording noisy estimates and wide confidence bars.
3. **Fit Hierarchical Model (`statsmodels.MixedLM`):** Analyzes all 25 counties together to learn the grand mean (`+7.01` pts), between-county variation (`1.92` pts), and household noise (`11.74` pts).
4. **Apply Empirical Bayes Shrinkage & Simulate Uncertainty:** Pulls each county estimate toward `+7.01` strictly in proportion to its sample wobble (`25.6%` shrinkage for large `County_01` with `n=412`; `96.0%` shrinkage for tiny `County_25` with `n=12`) and runs **2,000 posterior draws** per county to compute 95% credible intervals and `prob_positive`.
5. **Audit Against Ground Truth:** Calculates RMSE overall, RMSE in the **8 small counties (`n ≤ 40`)**, and counts false negative sign flips.
6. **Export Ready-to-Use Deliverables (`outputs/`):**
   - `county_impact_estimates.csv` — All 25 counties with OLS, EB, intervals, `prob_positive`, and `shrinkage_pct`.
   - `county_forest_plot.png` & `.html` — Side-by-side comparison of OLS vs. EB vs. true effects.
   - `shrinkage_error_vs_n.png` & `.html` — Visual proof that small-sample error collapses.
   - `summary_metrics.json` & `summary_report.md` — Exact audit summary.

---

## 7. Visual Results & "How to Read Every Chart" Guide

*(Interactive Plotly versions with hover tooltips are inside `outputs/` and live on the [Interactive Dashboard](https://tanveerd1.github.io/hierarchical-bayesian-impact-model/).)*

### Chart 1: Multi-Site Impact Forest Plot (Partial Pooling Across 25 Counties)

![Multi-Site Impact Forest Plot](outputs/county_forest_plot.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Horizontal (X-axis):** Estimated program impact on household resilience score (in points, from `-30` to `+30`). Values right of `0` mean the program helped.
  - **Vertical (Y-axis):** All 25 counties sorted by survey size—largest at the top (`County_01, n=412`), smallest at the bottom (`County_25, n=12`).
- **What to Look For:**
  - **Dotted gray vertical line (`0.0`):** The *"zero impact / break-even"* line.
  - **Dashed blue vertical line (`+7.01` pts):** The pooled grand-mean program boost across all counties.
  - **Black `×` marks:** The hidden true county effect (benchmark check).
  - **Red open circles with wide red bars:** Naive unpooled OLS estimates (`95% CI`). Look at the bottom two rows—`County_24` (`-2.03`) and `County_25` (`-9.58`) flip *left of zero*, and their red error bars stretch wildly from `-31` to `+12`!
  - **Teal diamonds with tight teal bars:** Empirical Bayes partial-pooling estimates (`95% CrI`). Every single teal diamond hugs its black `×` true effect closely—and stays cleanly *right of zero* (`P(effect > 0) ≥ 99.85%` in both `County_24` and `County_25`).
- **Business Decision Rule:**
  - **Never cancel or expand a county based on a red bar that crosses `0` when `n ≤ 40`.** Fund and evaluate using the **teal diamonds and intervals**. Only trigger local redesign audits when a county's *entire teal bar* shifts meaningfully below the blue grand-mean line with substantial local data.

### Chart 2: Estimation Error vs. County Sample Size

![Estimation Error vs. County Sample Size](outputs/shrinkage_error_vs_n.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - **Horizontal (X-axis):** Number of surveyed households in a county (`N`, from `12` on the left up to `412` on the right).
  - **Vertical (Y-axis):** Absolute estimation mistake compared to the true county effect (`|Error|`, in points). Closer to `0` is better.
- **What to Look For:**
  - **Red dotted line with square markers (`Unpooled OLS |Error|`):** Explodes inside the **light-pink shaded `Small Counties (N ≤ 40)` zone** on the left—shooting above **16 points of error**!
  - **Solid teal line with dot markers (`Empirical Bayes |Error|`):** Stays flat, calm, and hugging near **1 point of error** across *every* sample size—delivering an **87.0% RMSE cut** in small counties.
  - Beyond `n = 150` on the right, both lines converge naturally because large counties have enough data to stand on their own.
- **Business Decision Rule:**
  - Whenever an evaluation includes **any site below `N = 40` (left of the dashed vertical divider)**, mandate partial pooling as the default reporting method. This lets leadership save expensive extra rural surveying budgets while still getting trustworthy county numbers.

---

## 8. Benchmark Results & Concrete ROI Impact

All numbers below come directly from `outputs/summary_metrics.json` (4,000 households across 25 counties; `8` small counties with `N ≤ 40`):

| Verified Metric | Naive Unpooled OLS | Empirical Bayes (Partial Pooling) | Concrete Impact |
| :--- | :---: | :---: | :--- |
| **Overall RMSE (All 25 Counties)** | `4.7295` pts | **`1.1244` pts** | **`76.23%` lower error** across the entire portfolio |
| **Small-County RMSE (`N ≤ 40`, `k = 8`)** | `8.1338` pts | **`1.0551` pts** | **`87.03%` lower error** in hard-to-reach rural districts |
| **False Negative Sign Flips (`Est ≤ 0`)** | **`2`** (`County_24`, `County_25`) | **`0`** | **Eliminates 100% of wrongful "program failed" calls** |
| **Average Small-County Shrinkage** | `0%` (ignores other sites) | **`88.9%`** | Transparently borrows strength where data is scarce |
| **Large-County Check (`County_01`, `n=412`)** | `+3.35` pts | **`+4.35` pts** (true: `+5.66`) | Gentle `25.6%` shrinkage—anchors large sites near local data |
| **Pooled Grand Mean Effect** | — | **`+7.0122` pts** (SE `0.5935`) | Single reliable headline lift for donor reporting |
| **County Variance Diagnostics** | — | `τ = 1.9169` · Residual SD `11.7364` · `ICC ≈ 0.026` | Confirms household noise vastly outweighs true site differences |

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

- **Data Provenance:** All reported metrics, forest plots, and shrinkage curves come from a **deterministic synthetic benchmark dataset** (`data/generate_synthetic_data.py`, `seed=42`; 4,000 simulated households across 25 imbalanced counties, `N = 12` to `N = 412`) with known ground-truth county effects—**not** proprietary NGO, ministry, or beneficiary survey records.
- **Honest Statistical Assumptions & Limitations:**
  - **Exchangeability Assumption:** Partial pooling assumes all counties belong to one comparable family before looking at outcomes. If structurally unique regions (e.g., arid pastoral counties vs. dense urban metros) are pooled blindly without a region tag, genuine outliers can be pulled toward the wrong grand mean.
  - **Empirical Bayes vs. Full Bayesian MCMC:** Estimating variance (`τ²`) via `statsmodels.MixedLM` ignores a small sliver of uncertainty in `τ` itself, meaning credible intervals can run slightly tighter than a full MCMC sampler (e.g., PyMC/Stan) when you only have 5–10 sites total.
  - **Causality Needs Clean Study Design:** Partial pooling fixes *small-sample noise*, not *selection bias*. Treating county slopes as true causal impact still requires randomized rollouts or well-justified observational controls (e.g., parallel trends).
- **Before Production Deployment:**
  - Check county residual patterns, add regional covariates when sites differ sharply in climate/economy, and run a full MCMC cross-check if your study has very few sites.
  - Pair shrunk quantitative scores with qualitative field visits in tiny counties (`N ≤ 40`) before reallocating real sub-national funding.

### 3-Command Quickstart

```powershell
# 1. Install CPU-only dependencies
pip install -r requirements.txt

# 2. Generate deterministic imbalanced 25-county dataset (seed=42)
python data/generate_synthetic_data.py

# 3. Run hierarchical Empirical Bayes model and export charts & reports
python src/pipeline.py
```
