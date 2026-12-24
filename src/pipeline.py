"""Hierarchical Mixed-Effects / Empirical Bayes Multi-Level impact evaluation
pipeline comparing naive unpooled county OLS against partial pooling estimates.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats


def fit_unpooled_ols(df: pd.DataFrame) -> pd.DataFrame:
    """Fit independent OLS treatment effect within each county."""
    rows: list[dict[str, Any]] = []
    for county_id, sub in df.groupby("county_id"):
        y = sub["resilience_score"].to_numpy(dtype=float)
        t = sub["treatment"].to_numpy(dtype=float)
        w = sub["baseline_wealth_z"].to_numpy(dtype=float)
        h = sub["household_size"].to_numpy(dtype=float)
        x = np.column_stack([np.ones(len(sub)), t, w, h])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        resid = y - x @ beta
        dof = max(len(sub) - x.shape[1], 1)
        sigma2 = float(np.sum(resid ** 2) / dof)
        cov = sigma2 * np.linalg.pinv(x.T @ x)
        se_t = float(np.sqrt(max(cov[1, 1], 1e-8)))
        t_crit = float(stats.t.ppf(0.975, dof))
        est = float(beta[1])
        rows.append({
            "county_id": str(county_id),
            "n_households": int(len(sub)),
            "ols_estimate": est,
            "ols_se": se_t,
            "ols_ci_low": est - t_crit * se_t,
            "ols_ci_high": est + t_crit * se_t,
        })
    return pd.DataFrame(rows)


def fit_hierarchical_mixedlm(
    df: pd.DataFrame,
    ols_df: pd.DataFrame,
    n_posterior_draws: int = 2000,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Fit Hierarchical Mixed-Effects Model (random intercept + random treatment slope)
    using statsmodels.MixedLM and simulate Empirical Bayes posterior credible intervals.
    """
    import statsmodels.formula.api as smf  # type: ignore

    rng = np.random.default_rng(seed)
    model = smf.mixedlm(
        "resilience_score ~ treatment + baseline_wealth_z + household_size",
        data=df,
        groups=df["county_id"],
        re_formula="~treatment",
    )
    result = model.fit(reml=True, method=["lbfgs", "powell"])

    grand_effect = float(result.fe_params["treatment"])
    grand_se = float(result.bse_fe["treatment"])
    tau_sq_slope = float(max(result.cov_re.iloc[1, 1], 1e-4))
    sigma_sq_resid = float(result.scale)

    # Extract random-effect BLUPs per county
    re_dict = result.random_effects
    hier_rows: list[dict[str, Any]] = []
    for _, ols_row in ols_df.iterrows():
        c_id = ols_row["county_id"]
        n_c = float(ols_row["n_households"])
        blup_slope = float(re_dict[c_id].iloc[1])
        eb_mean = grand_effect + blup_slope

        # Empirical Bayes posterior variance combining between-county prior and within-county precision
        se_ols = float(ols_row["ols_se"])
        prior_prec = 1.0 / tau_sq_slope
        data_prec = 1.0 / max(se_ols ** 2, 1e-6)
        post_var = 1.0 / (prior_prec + data_prec)
        # Shrinkage weight (0 = complete pooling, 1 = no pooling)
        shrinkage_weight = prior_prec / (prior_prec + data_prec)
        post_sd = float(np.sqrt(post_var + (shrinkage_weight ** 2) * (grand_se ** 2)))

        # Monte Carlo posterior simulation for 95% credible intervals & P(effect > 0)
        draws = rng.normal(loc=eb_mean, scale=post_sd, size=n_posterior_draws)
        ci_lo, ci_hi = np.percentile(draws, [2.5, 97.5])
        prob_pos = float(np.mean(draws > 0.0))

        hier_rows.append({
            "county_id": c_id,
            "eb_estimate": eb_mean,
            "eb_sd": post_sd,
            "eb_ci_low": float(ci_lo),
            "eb_ci_high": float(ci_hi),
            "prob_positive": prob_pos,
            "shrinkage_pct": round(100.0 * shrinkage_weight, 1),
        })

    hier_df = pd.DataFrame(hier_rows)
    hp_stats = {
        "grand_mean_effect": round(grand_effect, 4),
        "grand_mean_se": round(grand_se, 4),
        "between_county_slope_sd": round(float(np.sqrt(tau_sq_slope)), 4),
        "within_county_resid_sd": round(float(np.sqrt(sigma_sq_resid)), 4),
        "icc_approx": round(tau_sq_slope / (tau_sq_slope + sigma_sq_resid), 4),
    }
    return hier_df, hp_stats


def build_forest_plot(merged: pd.DataFrame, grand_mean: float, out_path: Path) -> None:
    """Create interactive Plotly Forest Plot comparing Unpooled OLS vs. Empirical Bayes."""
    plot_df = merged.sort_values("n_households", ascending=True).reset_index(drop=True)
    y_labels = [f"{r['county_id']} (n={r['n_households']})" for _, r in plot_df.iterrows()]

    fig = go.Figure()

    # Unpooled OLS with 95% CI
    fig.add_trace(
        go.Scatter(
            x=plot_df["ols_estimate"],
            y=y_labels,
            mode="markers",
            name="Unpooled County OLS (95% CI)",
            marker=dict(color="#DC2626", size=8, symbol="circle-open", line=dict(width=2)),
            error_x=dict(
                type="data",
                symmetric=False,
                array=(plot_df["ols_ci_high"] - plot_df["ols_estimate"]).tolist(),
                arrayminus=(plot_df["ols_estimate"] - plot_df["ols_ci_low"]).tolist(),
                color="rgba(220, 38, 38, 0.45)",
                thickness=1.6,
            ),
            hovertemplate="%{y}<br>OLS Est: %{x:.2f} pts<extra></extra>",
        )
    )

    # Hierarchical Empirical Bayes with 95% Credible Interval
    fig.add_trace(
        go.Scatter(
            x=plot_df["eb_estimate"],
            y=y_labels,
            mode="markers",
            name="Hierarchical Empirical Bayes (95% CrI)",
            marker=dict(color="#0D9488", size=9, symbol="diamond"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=(plot_df["eb_ci_high"] - plot_df["eb_estimate"]).tolist(),
                arrayminus=(plot_df["eb_estimate"] - plot_df["eb_ci_low"]).tolist(),
                color="rgba(13, 148, 136, 0.72)",
                thickness=2.2,
            ),
            hovertemplate="%{y}<br>EB Est: %{x:.2f} pts<extra></extra>",
        )
    )

    # Ground-truth marker
    fig.add_trace(
        go.Scatter(
            x=plot_df["true_treatment_effect"],
            y=y_labels,
            mode="markers",
            name="Ground-Truth County Effect",
            marker=dict(color="#0F172A", size=6, symbol="x"),
            hovertemplate="%{y}<br>True Effect: %{x:.2f} pts<extra></extra>",
        )
    )

    fig.add_vline(
        x=grand_mean,
        line_dash="dash",
        line_color="#1E40AF",
        annotation_text=f"Pooled Grand Mean ({grand_mean:.2f})",
        annotation_position="top right",
    )
    fig.add_vline(x=0.0, line_dash="dot", line_color="#64748B")

    fig.update_layout(
        title="Multi-Site Impact Forest Plot: Partial Pooling Shrinkage Across 25 Counties (Sorted by Sample Size)",
        template="plotly_white",
        xaxis=dict(title="Estimated Resilience Treatment Effect (Points)"),
        yaxis=dict(title="County (Sample Size N)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=820,
        margin=dict(l=160, r=40, t=95, b=60),
    )
    fig.write_html(out_path, include_plotlyjs="cdn")


def build_forest_plot_png(
    merged: pd.DataFrame,
    grand_mean: float,
    small_rmse_reduction_pct: float,
    out_path: Path,
) -> None:
    """Save crisp 1200x700 static PNG Forest Plot comparing Unpooled OLS vs. Empirical Bayes."""
    plot_df = merged.sort_values("n_households", ascending=True).reset_index(drop=True)
    y_idx = np.arange(len(plot_df), dtype=float)
    y_labels = [f"{r['county_id']} (n={int(r['n_households'])})" for _, r in plot_df.iterrows()]

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Alternating subtle row bands for readability across 25 counties
    for i in range(len(plot_df)):
        if i % 2 == 0:
            ax.axhspan(i - 0.45, i + 0.45, color="#F8FAFC", zorder=0)

    ax.axvline(0.0, color="#64748B", linestyle=":", linewidth=1.3, zorder=1, label="Null Effect (0.0)")
    ax.axvline(
        grand_mean,
        color="#1E40AF",
        linestyle="--",
        linewidth=1.8,
        zorder=2,
        label=f"Pooled Grand Mean (+{grand_mean:.2f} pts)",
    )

    ols_err_low = (plot_df["ols_estimate"] - plot_df["ols_ci_low"]).to_numpy(dtype=float)
    ols_err_high = (plot_df["ols_ci_high"] - plot_df["ols_estimate"]).to_numpy(dtype=float)
    eb_err_low = (plot_df["eb_estimate"] - plot_df["eb_ci_low"]).to_numpy(dtype=float)
    eb_err_high = (plot_df["eb_ci_high"] - plot_df["eb_estimate"]).to_numpy(dtype=float)

    ax.errorbar(
        plot_df["ols_estimate"],
        y_idx - 0.17,
        xerr=[ols_err_low, ols_err_high],
        fmt="o",
        color="#DC2626",
        ecolor="#DC2626",
        elinewidth=1.3,
        capsize=2.0,
        markersize=4.8,
        markerfacecolor="#FFFFFF",
        markeredgewidth=1.4,
        alpha=0.78,
        label="Unpooled County OLS (95% CI)",
        zorder=3,
    )
    ax.errorbar(
        plot_df["eb_estimate"],
        y_idx + 0.17,
        xerr=[eb_err_low, eb_err_high],
        fmt="D",
        color="#0D9488",
        ecolor="#0D9488",
        elinewidth=1.9,
        capsize=2.0,
        markersize=4.8,
        alpha=0.95,
        label="Empirical Bayes (95% CrI)",
        zorder=4,
    )
    ax.scatter(
        plot_df["true_treatment_effect"],
        y_idx,
        marker="x",
        s=32,
        color="#0F172A",
        linewidths=1.3,
        label="Ground-Truth County Effect",
        zorder=5,
    )

    ax.set_yticks(y_idx)
    ax.set_yticklabels(y_labels, fontsize=8.0, color="#0F172A")
    ax.set_ylim(-0.7, len(plot_df) - 0.3)
    ax.set_xlabel("Estimated Resilience Treatment Effect (Points)", fontsize=10.8, fontweight="bold", color="#0F172A", labelpad=8)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.tick_params(axis="x", colors="#0F172A", labelsize=9.2)
    ax.tick_params(axis="y", length=0, pad=6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.49, 1.065),
        ncol=5,
        frameon=False,
        fontsize=8.6,
        columnspacing=1.1,
        handletextpad=0.45,
    )

    fig.text(
        0.055,
        0.94,
        "Multi-Site Impact Forest Plot: Partial Pooling Across 25 Counties",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.055,
        0.90,
        f"Sorted by Sample Size N (Smallest at Bottom)  |  Small-County (N ≤ 40) RMSE Reduction: {small_rmse_reduction_pct:.1f}%",
        fontsize=10.2,
        color="#475569",
    )

    fig.subplots_adjust(left=0.14, right=0.97, top=0.815, bottom=0.10)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


def build_shrinkage_error_plot(merged: pd.DataFrame, out_path: Path) -> None:
    """Visualize how partial pooling drastically cuts estimation error in small counties."""
    plot_df = merged.sort_values("n_households").copy()
    plot_df["ols_abs_err"] = (plot_df["ols_estimate"] - plot_df["true_treatment_effect"]).abs()
    plot_df["eb_abs_err"] = (plot_df["eb_estimate"] - plot_df["true_treatment_effect"]).abs()

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=plot_df["n_households"],
            y=plot_df["ols_abs_err"],
            mode="markers+lines",
            name="Unpooled OLS |Error|",
            line=dict(color="#DC2626", width=2, dash="dot"),
            marker=dict(size=8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=plot_df["n_households"],
            y=plot_df["eb_abs_err"],
            mode="markers+lines",
            name="Empirical Bayes |Error|",
            line=dict(color="#0D9488", width=2.5),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        title="Estimation Error vs. County Sample Size (Small-N Variance Collapse via Partial Pooling)",
        template="plotly_white",
        xaxis=dict(title="County Sample Size (Households)"),
        yaxis=dict(title="Absolute Error vs. True Treatment Effect (Points)"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        height=470,
    )
    fig.write_html(out_path, include_plotlyjs="cdn")


def build_shrinkage_error_plot_png(
    merged: pd.DataFrame,
    rmse_reduction_all_pct: float,
    small_rmse_reduction_pct: float,
    out_path: Path,
) -> None:
    """Save crisp 1200x700 static PNG Estimation Error vs. County Sample Size."""
    plot_df = merged.sort_values("n_households").copy()
    plot_df["ols_abs_err"] = (plot_df["ols_estimate"] - plot_df["true_treatment_effect"]).abs()
    plot_df["eb_abs_err"] = (plot_df["eb_estimate"] - plot_df["true_treatment_effect"]).abs()

    fig, ax = plt.subplots(figsize=(12, 7), dpi=100, facecolor="#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    # Highlight small-county variance-collapse region
    ax.axvspan(0, 40, color="#DC2626", alpha=0.055, zorder=1)
    ax.axvline(40, color="#94A3B8", linestyle="--", linewidth=1.2, zorder=2)

    ax.plot(
        plot_df["n_households"],
        plot_df["ols_abs_err"],
        color="#DC2626",
        linestyle=":",
        linewidth=2.0,
        marker="s",
        markersize=6.2,
        markerfacecolor="#FFFFFF",
        markeredgewidth=1.6,
        label="Unpooled OLS |Error|",
        zorder=3,
    )
    ax.plot(
        plot_df["n_households"],
        plot_df["eb_abs_err"],
        color="#0D9488",
        linestyle="-",
        linewidth=2.5,
        marker="o",
        markersize=6.5,
        markeredgecolor="#FFFFFF",
        markeredgewidth=0.9,
        label="Empirical Bayes |Error|",
        zorder=4,
    )

    y_top = max(float(plot_df["ols_abs_err"].max()), float(plot_df["eb_abs_err"].max())) * 1.18
    ax.set_ylim(0, y_top)
    ax.set_xlim(0, float(plot_df["n_households"].max()) * 1.05)

    ax.text(
        46,
        y_top * 0.94,
        f"Small Counties (N ≤ 40) Zone (left)\nRMSE Cut: {small_rmse_reduction_pct:.1f}%",
        va="top",
        ha="left",
        fontsize=9.2,
        fontweight="bold",
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FECACA", linewidth=0.9),
    )

    ax.set_xlabel("County Sample Size (Households, N)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.set_ylabel("Absolute Error vs. True Effect (Points)", fontsize=11, fontweight="bold", color="#0F172A", labelpad=8)
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8, zorder=0)
    ax.tick_params(colors="#0F172A", labelsize=9.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.legend(loc="upper right", frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=10)

    fig.text(
        0.075,
        0.935,
        "Estimation Error vs. County Sample Size",
        fontsize=15.5,
        fontweight="bold",
        color="#0F172A",
    )
    fig.text(
        0.075,
        0.892,
        f"Small-N Variance Collapse via Partial Pooling  |  Overall RMSE Reduction: {rmse_reduction_all_pct:.1f}%  |  Small-N Reduction: {small_rmse_reduction_pct:.1f}%",
        fontsize=10.3,
        color="#475569",
    )

    fig.subplots_adjust(left=0.075, right=0.96, top=0.825, bottom=0.115)
    fig.savefig(out_path, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)


class HierarchicalImpactPipeline:
    """Runs unpooled OLS vs. Empirical Bayes mixed-effects policy evaluation."""

    def run(self, data_dir: Path, outputs_dir: Path) -> dict[str, Any]:
        outputs_dir.mkdir(parents=True, exist_ok=True)
        hh_df = pd.read_csv(data_dir / "multisite_households.csv")
        truth_df = pd.read_csv(data_dir / "county_ground_truth.csv")

        ols_df = fit_unpooled_ols(hh_df)
        eb_df, hp_stats = fit_hierarchical_mixedlm(hh_df, ols_df, n_posterior_draws=2000, seed=42)

        merged = ols_df.merge(eb_df, on="county_id").merge(truth_df[["county_id", "true_treatment_effect"]], on="county_id")
        merged.to_csv(outputs_dir / "county_impact_estimates.csv", index=False)

        # Evaluate RMSE overall and specifically on small counties (N <= 40)
        ols_rmse = float(np.sqrt(np.mean((merged["ols_estimate"] - merged["true_treatment_effect"]) ** 2)))
        eb_rmse = float(np.sqrt(np.mean((merged["eb_estimate"] - merged["true_treatment_effect"]) ** 2)))
        rmse_reduction_pct = 100.0 * (1.0 - eb_rmse / max(ols_rmse, 1e-6))

        small = merged.loc[merged["n_households"] <= 40]
        ols_rmse_small = float(np.sqrt(np.mean((small["ols_estimate"] - small["true_treatment_effect"]) ** 2)))
        eb_rmse_small = float(np.sqrt(np.mean((small["eb_estimate"] - small["true_treatment_effect"]) ** 2)))
        small_rmse_reduction_pct = 100.0 * (1.0 - eb_rmse_small / max(ols_rmse_small, 1e-6))

        # False negative / negative sign flips prevented
        ols_wrong_sign = int((merged["ols_estimate"] <= 0).sum())
        eb_wrong_sign = int((merged["eb_estimate"] <= 0).sum())

        build_forest_plot(merged, hp_stats["grand_mean_effect"], outputs_dir / "county_forest_plot.html")
        build_forest_plot_png(
            merged,
            hp_stats["grand_mean_effect"],
            small_rmse_reduction_pct,
            outputs_dir / "county_forest_plot.png",
        )
        build_shrinkage_error_plot(merged, outputs_dir / "shrinkage_error_vs_n.html")
        build_shrinkage_error_plot_png(
            merged,
            rmse_reduction_pct,
            small_rmse_reduction_pct,
            outputs_dir / "shrinkage_error_vs_n.png",
        )

        summary: dict[str, Any] = {
            "total_households": int(len(hh_df)),
            "n_counties": int(len(merged)),
            "small_counties_n_le_40": int(len(small)),
            "hyperparameters": hp_stats,
            "accuracy_comparison": {
                "ols_rmse_all": round(ols_rmse, 4),
                "empirical_bayes_rmse_all": round(eb_rmse, 4),
                "rmse_reduction_all_pct": round(rmse_reduction_pct, 2),
                "ols_rmse_small_counties": round(ols_rmse_small, 4),
                "empirical_bayes_rmse_small_counties": round(eb_rmse_small, 4),
                "rmse_reduction_small_pct": round(small_rmse_reduction_pct, 2),
                "ols_negative_sign_flips": ols_wrong_sign,
                "eb_negative_sign_flips": eb_wrong_sign,
                "avg_shrinkage_small_counties_pct": round(float(small["shrinkage_pct"].mean()), 1),
            },
        }

        (outputs_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

        md_lines = [
            "# Hierarchical Bayesian Impact Model — Execution Summary",
            "",
            f"- **Scope:** {summary['total_households']:,} households across {summary['n_counties']} counties (min N = {int(merged['n_households'].min())}, max N = {int(merged['n_households'].max())})",
            f"- **Pooled Grand Mean Treatment Effect:** +{hp_stats['grand_mean_effect']:.2f} pts (SE = {hp_stats['grand_mean_se']:.2f})",
            f"- **Between-County Effect SD (τ):** {hp_stats['between_county_slope_sd']:.2f} pts",
            "",
            "## Accuracy vs. True County Effects",
            "",
            "| Cohort | Unpooled OLS RMSE | Empirical Bayes RMSE | Error Reduction |",
            "|---|---:|---:|---:|",
            f"| All 25 Counties | {ols_rmse:.2f} | {eb_rmse:.2f} | {rmse_reduction_pct:.1f}% |",
            f"| Small Counties (N ≤ 40, k={len(small)}) | {ols_rmse_small:.2f} | {eb_rmse_small:.2f} | {small_rmse_reduction_pct:.1f}% |",
            "",
            f"- **False Negative Sign Flips (Est ≤ 0):** OLS = {ols_wrong_sign} vs. Empirical Bayes = {eb_wrong_sign}",
            f"- **Average Shrinkage in Small Counties:** {summary['accuracy_comparison']['avg_shrinkage_small_counties_pct']:.1f}%",
        ]
        (outputs_dir / "summary_report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

        return summary


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pipeline = HierarchicalImpactPipeline()
    summary = pipeline.run(repo_root / "data", repo_root / "outputs")
    print(json.dumps(summary["accuracy_comparison"], indent=2))


if __name__ == "__main__":
    main()
