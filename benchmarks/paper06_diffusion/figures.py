"""
Publication-Grade 300-DPI Figures and SHA-256 Reproducibility Manifest.
"""

from __future__ import annotations

import hashlib
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
    }
)

MODEL_LABELS = {
    "Oracle_TrueProb": "Oracle (True Prob)",
    "Logistic_Hazard": "Logistic Hazard",
    "Spline_Logistic": "Spline Logistic",
    "Random_Forest": "Random Forest",
    "Gradient_Boosting": "Gradient Boosting",
    "Lookalike_MeanCos": "Lookalike (Mean Cos)",
    "Lookalike_ThreshCount": "Lookalike (Thresh Ct)",
}

MODEL_COLORS = {
    "Oracle_TrueProb": "#2C3E50",
    "Logistic_Hazard": "#1B4F72",
    "Spline_Logistic": "#5DADE2",
    "Random_Forest": "#1E8449",
    "Gradient_Boosting": "#D35400",
    "Lookalike_MeanCos": "#B7950B",
    "Lookalike_ThreshCount": "#7D3C98",
}


def make_fig1(results_dir: str, fig_dir: str) -> None:
    """Fig 1: Dual-DGP (Logistic vs. Nonlinear Cloglog) + Oracle PR-AUC across strata (20 seeds)."""
    df = pd.read_csv(os.path.join(results_dir, "exp1_dual_dgp_summary.csv"))
    strata = ["High", "Medium", "Low"]
    models = ["Oracle_TrueProb", "Logistic_Hazard", "Spline_Logistic", "Random_Forest", "Gradient_Boosting", "Lookalike_MeanCos"]
    x = np.arange(len(strata))
    width = 0.13

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    for ax, dgp, title in [
        (axes[0], "logistic", "A. Smooth Logistic Hazard DGP (20 Seeds)"),
        (axes[1], "nonlinear", "B. Nonlinear Threshold & 3-Way Interaction DGP (20 Seeds)"),
    ]:
        sub_d = df[df["dgp_mode"] == dgp]
        for idx, m in enumerate(models):
            s = sub_d[sub_d["model"] == m].set_index("stratum").reindex(strata)
            vals = s["pr_auc_mean"].to_numpy()
            errs = s["pr_auc_mcse"].to_numpy() * 1.96
            offset = (idx - 2.5) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.90,
                yerr=errs,
                capsize=2.0,
                label=MODEL_LABELS[m],
                color=MODEL_COLORS[m],
                alpha=0.92,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{s} Volume" for s in strata])
        ax.set_ylabel("PR-AUC (Fixed Temporal Holdout Q8-Q10, +/- 95% MC CI)")
        ax.set_title(title)
        ax.grid(axis="y", linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Figure 1. Dual-Mechanism Benchmark: Smooth Logistic vs. Nonlinear Interaction DGPs (20 Seeds)",
        fontsize=11.6,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(os.path.join(fig_dir, "fig1_dual_dgp_benchmark.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig2(results_dir: str, fig_dir: str) -> None:
    """Fig 2: Decomposing Apparent Validation Gap into Declining Drift, Rising-Prevalence Sign Flip, and Policy/Concept-Shift Leakage (30 seeds)."""
    df = pd.read_csv(os.path.join(results_dir, "exp2_prevalence_vs_leakage_summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0))

    regimes = [
        ("declining_no_shift", "Declining Prevalence\n(Stationary Coefficients)\nBase Rate Drops"),
        ("rising_no_shift", "Rising Prevalence\n(Sign Flip)\nBase Rate Rises"),
        ("temporal_regime_shift", "Post-Q7 Policy Shift\n(Look-Ahead Leakage)\nConcept Shift"),
    ]
    sub_a = df[(df["frailty_sd"] == 0.65) & (df["stratum"] == "High") & (df["model"] == "Gradient_Boosting")]
    x = np.arange(len(regimes))
    w = 0.25
    for idx, (proto, lbl, col) in enumerate([
        ("Random_5Fold_AllQ", "Pooled Random CV (All Q1-Q10) - Temporal", "#C0392B"),
        ("Random_5Fold_MatchedQ8_10", "Matched Q8-Q10 Random CV - Temporal", "#1B4F72"),
        ("Grouped_5Fold_MatchedQ8_10", "Matched Q8-Q10 Grouped CV - Temporal", "#1E8449"),
    ]):
        vals, lo_e, hi_e = [], [], []
        for sc, _ in regimes:
            r = sub_a[(sub_a["scenario"] == sc) & (sub_a["protocol"] == proto)].iloc[0]
            v = float(r["diff_vs_temporal_pr_auc"])
            vals.append(v)
            lo_e.append(max(0.0, v - float(r["diff_ci95_lo"])))
            hi_e.append(max(0.0, float(r["diff_ci95_hi"]) - v))
        axes[0].bar(x + (idx - 1) * w, vals, width=w * 0.90, yerr=[lo_e, hi_e], capsize=3.0, label=lbl, color=col, alpha=0.90)
    axes[0].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([r[1] for r in regimes], fontsize=8.3)
    axes[0].set_ylabel("Paired PR-AUC Diff vs. Fixed Temporal Holdout (95% CI)")
    axes[0].set_ylim(-0.115, 0.132)
    axes[0].set_title("A. Three Validation Regimes (High Stratum, Gradient Boosting)")
    axes[0].legend(frameon=False, fontsize=7.8, loc="upper left")
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    conds = [
        ("declining_no_shift", 0.0, "No Shift\nFrailty=0.0"),
        ("declining_no_shift", 0.65, "No Shift\nFrailty=0.65"),
        ("declining_no_shift", 1.50, "No Shift\nFrailty=1.50"),
        ("rising_no_shift", 0.65, "Rising Rate\n(No Shift)"),
        ("temporal_regime_shift", 0.65, "Post-Q7 Shift\n(Concept Shift)"),
    ]
    xb = np.arange(len(conds))
    sub_b = df[(df["stratum"] == "High") & (df["protocol"] == "Random_5Fold_MatchedQ8_10")]
    for idx, (m, col) in enumerate([("Logistic_Hazard", "#1B4F72"), ("Random_Forest", "#1E8449"), ("Gradient_Boosting", "#D35400")]):
        ys, los, his = [], [], []
        for sc, fsd, _ in conds:
            r = sub_b[(sub_b["scenario"] == sc) & (sub_b["frailty_sd"] == fsd) & (sub_b["model"] == m)].iloc[0]
            v = float(r["diff_vs_temporal_pr_auc"])
            ys.append(v)
            los.append(max(0.0, v - float(r["diff_ci95_lo"])))
            his.append(max(0.0, float(r["diff_ci95_hi"]) - v))
        axes[1].errorbar(xb + (idx - 1) * 0.12, ys, yerr=[los, his], marker="o", linewidth=1.8, capsize=3.2, label=MODEL_LABELS[m], color=col)
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels([c[2] for c in conds], fontsize=8.2)
    axes[1].set_ylabel("Matched Q8-Q10 PR-AUC Diff (Random CV - Temporal)")
    axes[1].set_title("B. Matched-Row Leakage Across Frailty & Policy/Concept Shift")
    axes[1].legend(frameon=False, fontsize=8.3, loc="upper left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Figure 2. Separating Prevalence Drift (Positive & Sign Flip) from Policy/Concept-Shift Leakage (30 Seeds)",
        fontsize=11.2,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig2_prevalence_vs_leakage.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig3(results_dir: str, fig_dir: str) -> None:
    """Fig 3: All 6 IQR Configs + Complete vs. Incomplete-Feed Reporting Lag (15 seeds)."""
    df_iqr = pd.read_csv(os.path.join(results_dir, "exp3a_zero_aware_iqr_summary.csv"), keep_default_na=False)
    df_lag = pd.read_csv(os.path.join(results_dir, "exp3b_reporting_lag_summary.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.7))

    order = ["None", "Standard_IQR_1.5", "Standard_IQR_5.0", "Positive_IQR_1.5", "Positive_IQR_3.0", "Positive_IQR_5.0"]
    labels = ["No Cap\n(0% clip)", "Std 1.5x\n(100% clip)", "Std 5.0x\n(100% clip)", "Pos 1.5x\n(~10% clip)", "Pos 3.0x\n(~10% clip)", "Pos 5.0x\n(~10% clip)"]
    x = np.arange(len(order))
    w = 0.35
    for idx, (m, col) in enumerate([("Logistic_Hazard", "#1B4F72"), ("Gradient_Boosting", "#D35400")]):
        s = df_iqr[df_iqr["model"] == m].set_index("config").reindex(order)
        axes[0].bar(x + (idx - 0.5) * w, s["pr_auc_mean"], width=w * 0.92, yerr=s["pr_auc_mcse"] * 1.96, capsize=2.5, label=MODEL_LABELS[m], color=col, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.0)
    axes[0].set_ylabel("PR-AUC (Low Stratum, ~85% Zero-Inflation)")
    axes[0].set_title("A. All 6 Outlier-Capping Configs (15 Seeds, +/- 95% MC CI)")
    axes[0].legend(frameon=False, fontsize=8.5)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    for ft, col, ls, lbl in [
        ("Complete_Feed", "#1B4F72", "--", "Complete Feed (Idealized)"),
        ("Incomplete_Recent_Feed", "#C0392B", "-", "Incomplete Recent Feed (40% @ Lag 0, 94% @ Lag 1)"),
    ]:
        s = df_lag[(df_lag["feed_type"] == ft) & (df_lag["model"] == "Logistic_Hazard")].sort_values("lag_months")
        axes[1].errorbar(s["lag_months"], s["pr_auc_mean"], yerr=s["pr_auc_mcse"] * 1.96, marker="o", linestyle=ls, linewidth=2.2, capsize=3.5, color=col, label=lbl)
    axes[1].set_xticks([0, 1, 2])
    axes[1].set_xticklabels(["0 Months\n(Unbuffered)", "1 Month\n(Standard Buffer)", "2 Months\n(Delayed Feed)"])
    axes[1].set_ylabel("PR-AUC (Medium Stratum, Logistic Hazard)")
    axes[1].set_title("B. Reporting-Lag Sensitivity Under Incomplete Recent Claims (15 Seeds)")
    axes[1].legend(frameon=False, fontsize=8.2, loc="lower left")
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle(
        "Figure 3. Operational Data-Engineering Audits: Zero-Aware Winsorization and Incomplete-Feed Reporting Lags",
        fontsize=11.3,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig3_iqr_and_incomplete_lag.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig4(results_dir: str, fig_dir: str) -> None:
    """Fig 4: 60-Seed Scarce Early-Adopter Study with Paired 95% CIs vs. Logistic Hazard."""
    df = pd.read_csv(os.path.join(results_dir, "exp4_scarce_adopter_summary.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8))

    models = ["Logistic_Hazard", "Random_Forest", "Gradient_Boosting", "Lookalike_MeanCos", "Lookalike_ThreshCount"]
    for m in models:
        s = df[df["model"] == m].sort_values("n_pos_train")
        ls = "--" if m.startswith("Lookalike") else "-"
        mk = "s" if m.startswith("Lookalike") else "o"
        axes[0].errorbar(
            s["n_pos_train"], s["pr_auc_mean"], yerr=s["pr_auc_mcse"] * 1.96,
            linestyle=ls, marker=mk, linewidth=2.0, capsize=3, color=MODEL_COLORS[m], label=MODEL_LABELS[m]
        )
    axes[0].set_xscale("log")
    axes[0].set_xticks([10, 20, 40, 80, 160, 320])
    axes[0].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[0].set_xlabel("Historical Seed Adopters in Training Set (n_pos; Fixed N_neg = 4,000)")
    axes[0].set_ylabel("PR-AUC (+/- 95% MC CI)")
    axes[0].set_title("A. PR-AUC Scaling Across Early-Adopter Scarcity (60 Seeds)")
    axes[0].grid(True, linestyle="--", alpha=0.35)

    for m in ["Lookalike_MeanCos", "Random_Forest", "Gradient_Boosting"]:
        s = df[df["model"] == m].sort_values("n_pos_train")
        y = s["diff_vs_logit_pr_auc"].to_numpy()
        yerr = np.vstack([y - s["diff_pr_ci95_lo"].to_numpy(), s["diff_pr_ci95_hi"].to_numpy() - y])
        axes[1].errorbar(
            s["n_pos_train"], y, yerr=yerr, marker="o", linewidth=2.0, capsize=3.5,
            color=MODEL_COLORS[m], label=f"{MODEL_LABELS[m]} - Logistic"
        )
    axes[1].axhline(0.0, color="black", linestyle="--", linewidth=1.0)
    axes[1].set_xscale("log")
    axes[1].set_xticks([10, 20, 40, 80, 160, 320])
    axes[1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    axes[1].set_xlabel("Historical Seed Adopters (n_pos)")
    axes[1].set_ylabel("Paired PR-AUC Difference vs. Logistic Hazard (95% CI)")
    axes[1].set_title("B. Paired 95% Confidence Intervals vs. Logistic Hazard (60 Seeds)")
    axes[1].legend(frameon=False, fontsize=8.5, loc="lower left")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(
        "Figure 4. Scarce Early-Adopter Study: Lookalike vs. Supervised ML (60 Seeds, Fixed Negative Pool)",
        fontsize=11.3,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(os.path.join(fig_dir, "fig4_scarce_adopter_60seeds.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def make_fig5(results_dir: str, fig_dir: str) -> None:
    """Fig 5: Binary & Lookback Attribution (PDP vs. ALE) + Decision Curve Sweep (20 seeds)."""
    df_int = pd.read_csv(os.path.join(results_dir, "exp5a_pdp_vs_ale_summary.csv"))
    df_dca = pd.read_csv(os.path.join(results_dir, "exp5b_decision_curve_summary.csv"))

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))

    sub = df_int[df_int["model"] == "Gradient_Boosting"].sort_values("ale_contrast_mean")
    y = np.arange(len(sub))
    h = 0.36
    axes[0].barh(y + h / 2, sub["pdp_contrast_mean"], height=h, color="#E67E22", alpha=0.88, label="Marginal PDP (Observed Levels)")
    axes[0].barh(y - h / 2, sub["ale_contrast_mean"], height=h, color="#1F618D", alpha=0.92, label="First-Order ALE (Local)")
    axes[0].axvline(0.0, color="black", linewidth=0.9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sub["feature"], fontsize=8.8)
    axes[0].set_xlabel("Associational Contrast on Predicted Adoption Probability (Not Causal)")
    axes[0].set_title("A. Binary & Lookback Attribution: PDP vs. ALE (20 Seeds)")
    axes[0].legend(frameon=False, fontsize=8.3, loc="lower right")
    axes[0].grid(axis="x", linestyle="--", alpha=0.35)

    med = df_dca[df_dca["stratum"] == "Medium"].sort_values("pt")
    axes[1].plot(med["pt"], med["nb_no_outreach"], linestyle=":", color="black", linewidth=1.6, label="No Outreach (Treat None)")
    axes[1].plot(med["pt"], med["nb_outreach_all"], linestyle="--", color="#7F8C8D", linewidth=1.6, label="Outreach All (Treat All)")
    axes[1].plot(med["pt"], med["nb_max_f1"], marker="s", color="#C0392B", linewidth=2.0, label="Max-F1 Cutoff Policy")
    axes[1].plot(med["pt"], med["nb_per_qtr_top20"], marker="o", color="#1E8449", linewidth=2.2, label="Per-Quarter Top-20% Capacity")
    axes[1].plot(med["pt"], med["nb_optimal_pt"], marker="^", color="#1B4F72", linewidth=2.0, label="Predicted Prob. Threshold (p_hat >= p_t)")
    axes[1].set_xlabel("Decision Threshold Probability (p_t)")
    axes[1].set_ylabel("Net Benefit (Medium Stratum, Logistic Hazard)")
    axes[1].set_ylim(-0.04, 0.06)
    axes[1].set_title("B. Decision Curve Sensitivity Across Thresholds (20 Seeds)")
    axes[1].legend(frameon=False, fontsize=8.0, loc="upper right")
    axes[1].grid(True, linestyle="--", alpha=0.35)

    fig.suptitle(
        "Figure 5. Associational Attribution (PDP vs. ALE) and Decision-Curve Policy Sensitivity (20 Seeds)",
        fontsize=11.3,
        fontweight="bold",
        y=1.01,
    )
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, "fig5_pdp_ale_and_decision_curve.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_checksum_manifest(results_dir: str, fig_dir: str) -> dict:
    manifest = {}
    for folder, prefix in [(results_dir, "results"), (fig_dir, "figures")]:
        for fn in sorted(os.listdir(folder)):
            if fn.endswith((".csv", ".json", ".png")) and fn != "experiment_manifest.json":
                full = os.path.join(folder, fn)
                manifest[f"{prefix}/{fn}"] = hashlib.sha256(open(full, "rb").read()).hexdigest()
    with open(os.path.join(results_dir, "experiment_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


def generate_all(base_dir: str) -> None:
    results_dir = os.path.join(base_dir, "results")
    fig_dir = os.path.join(base_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    for fn in os.listdir(fig_dir):
        if fn.endswith(".png"):
            os.remove(os.path.join(fig_dir, fn))
    make_fig1(results_dir, fig_dir)
    make_fig2(results_dir, fig_dir)
    make_fig3(results_dir, fig_dir)
    make_fig4(results_dir, fig_dir)
    make_fig5(results_dir, fig_dir)
    m = write_checksum_manifest(results_dir, fig_dir)
    print(f"Generated 5 figures and sealed {len(m)} SHA-256 checksums.")


if __name__ == "__main__":
    generate_all(os.path.join(os.path.dirname(__file__), ".."))
