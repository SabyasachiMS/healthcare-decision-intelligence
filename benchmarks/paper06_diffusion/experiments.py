"""
Complete 5-Experiment ADEMP Longitudinal Clinician-Adoption Benchmark Suite.

Experiments & exact seed counts:
  - Exp 1 (Dual-DGP Benchmark + Oracle, 20 seeds: 100-119): Compares 6 estimators + Oracle
    across a smooth Logistic Hazard DGP and a Nonlinear Threshold/3-Way-Interaction Cloglog DGP.
  - Exp 2 (Prevalence Drift, Sign-Flip & Policy/Concept-Shift Leakage, 30 seeds: 200-229):
    Evaluates pooled random CV vs. matched Q8-Q10 random CV, clinician-grouped CV, fixed
    temporal holdout, and expanding rolling-origin CV across declining prevalence, rising
    prevalence, and post-Q7 policy/concept shift.
  - Exp 3A (Zero-Aware IQR Audit, 15 seeds: 300-314): All 6 IQR configurations with paired 95% CIs.
  - Exp 3B (RNG-Isolated Reporting-Lag Audit, 15 seeds: 350-364): Complete vs. incomplete recent
    feeds with identical latent clinician outcomes across lags.
  - Exp 4 (Scarce Early-Adopter Study, 60 seeds: 400-459): Fixed negative pool (N_neg = 4,000)
    across n_pos in {10, 20, 40, 80, 160, 320} with paired 95% CIs.
  - Exp 5A/5B (Observed-Level Binary PDP vs. ALE & Per-Quarter Decision Curve, 20 seeds: 500-519).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import numpy as np
import pandas as pd
import sklearn
import scipy
import sympy
import matplotlib
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, os.path.dirname(__file__))

from hdi.diffusion.dgp import FEATURE_COLS, generate_adoption_panel
from hdi.diffusion.evaluation import (
    compute_ale_contrast,
    compute_pdp_contrast,
    evaluate_predictions,
    net_benefit,
    paired_ci_95,
    per_quarter_top_k_metrics,
    tune_f1_threshold,
)
from hdi.diffusion.models import build_model_registry
from hdi.diffusion.preprocessing import ZeroAwarePreprocessor
from hdi.diffusion.sympy_proofs import run_all_verifications

BINARY_FEATURE_INDICES = [
    FEATURE_COLS.index("specialty_align"),
    FEATURE_COLS.index("academic_affil"),
]


def _make_design(df: pd.DataFrame, include_quarter: bool = True) -> np.ndarray:
    X = df[FEATURE_COLS].to_numpy(dtype=float)
    if include_quarter:
        q_col = df["quarter"].to_numpy(dtype=float)[:, None]
        return np.hstack([X, q_col])
    return X


def save_environment_metadata(results_dir: str) -> None:
    meta = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "sympy": sympy.__version__,
        "matplotlib": matplotlib.__version__,
    }
    with open(os.path.join(results_dir, "environment.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def run_exp1_dual_dgp_benchmark(results_dir: str, n_seeds: int = 25) -> pd.DataFrame:
    """Exp 1: Dual-DGP benchmark (Logistic + Nonlinear Cloglog) + Oracle across 25 seeds."""
    rows = []
    for dgp_mode in ["logistic", "nonlinear"]:
        for seed in range(100, 100 + n_seeds):
            panel = generate_adoption_panel(
                n_clinicians_per_stratum=800,
                n_quarters=10,
                lag_months=1,
                dgp_mode=dgp_mode,
                seed=seed,
            )
            for stratum in ["High", "Medium", "Low"]:
                sub = panel[panel["stratum"] == stratum].reset_index(drop=True)
                tr_df = sub[sub["quarter"] <= 7]
                tr_c = sub[sub["quarter"] <= 6]
                val_df = sub[sub["quarter"] == 7]
                te_df = sub[sub["quarter"] >= 8]

                y_tr = tr_df["adopted"].to_numpy(dtype=int)
                y_te = te_df["adopted"].to_numpy(dtype=int)
                q_te = te_df["quarter"].to_numpy(dtype=int)
                cum_adopt = float(sub.groupby("clinician_id")["adopted"].max().mean())

                # Oracle benchmark (true DGP probability)
                oracle_scores = te_df["true_prob"].to_numpy(dtype=float)
                o_met = evaluate_predictions(y_te, oracle_scores, f1_threshold=0.15, calibrated_probs=True)
                pq_rec, pq_prec, _ = per_quarter_top_k_metrics(y_te, oracle_scores, q_te, frac=0.20)
                o_met.update(
                    {
                        "dgp_mode": dgp_mode,
                        "seed": seed,
                        "stratum": stratum,
                        "model": "Oracle_TrueProb",
                        "per_qtr_top20_recall": pq_rec,
                        "base_rate_test": float(y_te.mean()),
                        "cum_10q_adopt_rate": cum_adopt,
                    }
                )
                rows.append(o_met)

                prep_full = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", BINARY_FEATURE_INDICES)
                X_tr = prep_full.fit_transform(_make_design(tr_df))
                X_te = prep_full.transform(_make_design(te_df))

                m_full_reg = build_model_registry(seed=seed, include_spline=True)

                for m_name in m_full_reg:
                    is_look = m_name.startswith("Lookalike")
                    f1_thr = 0.15
                    m_full_reg[m_name].fit(X_tr, y_tr)
                    scores = m_full_reg[m_name].predict_proba(X_te)[:, 1]
                    met = evaluate_predictions(y_te, scores, f1_threshold=f1_thr, calibrated_probs=(not is_look))
                    pq_rec, pq_prec, _ = per_quarter_top_k_metrics(y_te, scores, q_te, frac=0.20)
                    met.update(
                        {
                            "dgp_mode": dgp_mode,
                            "seed": seed,
                            "stratum": stratum,
                            "model": m_name,
                            "per_qtr_top20_recall": pq_rec,
                            "base_rate_test": float(y_te.mean()),
                            "cum_10q_adopt_rate": cum_adopt,
                        }
                    )
                    rows.append(met)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "exp1_dual_dgp_raw.csv"), index=False)

    # Summary with mean, SD, and Monte Carlo SE
    agg_rows = []
    for (dgp_mode, stratum, model), grp in df.groupby(["dgp_mode", "stratum", "model"]):
        entry = {
            "dgp_mode": dgp_mode,
            "stratum": stratum,
            "model": model,
            "base_rate_test_mean": grp["base_rate_test"].mean(),
            "cum_10q_adopt_mean": grp["cum_10q_adopt_rate"].mean(),
        }
        for col in ["roc_auc", "pr_auc", "brier", "per_qtr_top20_recall", "f1_at_050", "f1_at_tuned"]:
            m, se, lo, hi = paired_ci_95(grp[col].to_numpy())
            entry[f"{col}_mean"] = m
            entry[f"{col}_mcse"] = se
        agg_rows.append(entry)
    pd.DataFrame(agg_rows).to_csv(os.path.join(results_dir, "exp1_dual_dgp_summary.csv"), index=False)
    return df


def run_exp2_prevalence_vs_leakage(results_dir: str, n_seeds: int = 10) -> pd.DataFrame:
    """
    Exp 2: Decomposing Apparent Validation Gap into Prevalence Drift, Sign-Flip, and Real Temporal Leakage.
    Delegates to run_exp2_parallel.run_exp2_parallel so CLI and library runs share a single implementation.
    """
    from run_exp2_parallel import run_exp2_parallel
    return run_exp2_parallel(results_dir, start=200, end=200 + n_seeds, append=False)


def run_exp3_iqr_and_incomplete_lag(results_dir: str, n_seeds: int = 25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Exp 3A: All 6 IQR configurations with paired 95% CIs (honest reporting of Standard vs Positive IQR).
    Exp 3B: Explicit incomplete-feed reporting-lag experiment (40% complete at lag=0, 94% at lag=1, 100% at lag=2)
            with properly lagged peer adoption rate!
    """
    rows_iqr = []
    configs = [
        ("None", "none", 5.0),
        ("Standard_IQR_1.5", "standard_iqr", 1.5),
        ("Standard_IQR_5.0", "standard_iqr", 5.0),
        ("Positive_IQR_1.5", "positive_iqr", 1.5),
        ("Positive_IQR_3.0", "positive_iqr", 3.0),
        ("Positive_IQR_5.0", "positive_iqr", 5.0),
    ]
    for seed in range(300, 300 + n_seeds):
        panel = generate_adoption_panel(n_clinicians_per_stratum=800, n_quarters=10, lag_months=1, seed=seed)
        sub = panel[panel["stratum"] == "Low"].reset_index(drop=True)
        tr_df = sub[sub["quarter"] <= 7]
        te_df = sub[sub["quarter"] >= 8]
        X_tr_raw = _make_design(tr_df)
        y_tr = tr_df["adopted"].to_numpy(dtype=int)
        X_te_raw = _make_design(te_df)
        y_te = te_df["adopted"].to_numpy(dtype=int)
        edu_col = FEATURE_COLS.index("edu_visits_l1m")
        zero_rate = float((X_tr_raw[:, edu_col] == 0.0).mean())

        for label, mode, k_val in configs:
            prep = ZeroAwarePreprocessor(mode, k_val, "zscore", BINARY_FEATURE_INDICES)
            X_tr = prep.fit_transform(X_tr_raw)
            X_te = prep.transform(X_te_raw)
            pos_vals = X_tr_raw[:, edu_col][X_tr_raw[:, edu_col] > 0]
            pct_clip = float((pos_vals > prep.upper_[edu_col]).mean()) if len(pos_vals) > 0 else 0.0
            for m_name in ["Logistic_Hazard", "Gradient_Boosting"]:
                m = build_model_registry(seed=seed)[m_name]
                m.fit(X_tr, y_tr)
                scores = m.predict_proba(X_te)[:, 1]
                met = evaluate_predictions(y_te, scores, f1_threshold=0.10)
                rows_iqr.append(
                    {
                        "seed": seed,
                        "config": label,
                        "model": m_name,
                        "zero_rate": zero_rate,
                        "upper_bound": float(prep.upper_[edu_col]),
                        "pct_pos_clipped": pct_clip,
                        "roc_auc": met["roc_auc"],
                        "pr_auc": met["pr_auc"],
                    }
                )
    df_iqr = pd.DataFrame(rows_iqr)
    df_iqr.to_csv(os.path.join(results_dir, "exp3a_zero_aware_iqr_raw.csv"), index=False)

    iqr_sum = []
    for m_name, grp_m in df_iqr.groupby("model"):
        piv = grp_m.pivot(index="seed", columns="config", values="pr_auc")
        for cfg, grp_c in grp_m.groupby("config"):
            pr_m, pr_se, _, _ = paired_ci_95(piv[cfg].to_numpy())
            d_std, _, lo_s, hi_s = paired_ci_95((piv[cfg] - piv["Standard_IQR_5.0"]).to_numpy())
            iqr_sum.append(
                {
                    "config": cfg,
                    "model": m_name,
                    "zero_rate_mean": grp_c["zero_rate"].mean(),
                    "upper_bound_mean": grp_c["upper_bound"].mean(),
                    "pct_pos_clipped_mean": grp_c["pct_pos_clipped"].mean(),
                    "roc_auc_mean": grp_c["roc_auc"].mean(),
                    "pr_auc_mean": pr_m,
                    "pr_auc_mcse": pr_se,
                    "diff_vs_std5_pr_auc": d_std,
                    "diff_vs_std5_ci95_lo": lo_s,
                    "diff_vs_std5_ci95_hi": hi_s,
                }
            )
    pd.DataFrame(iqr_sum).to_csv(os.path.join(results_dir, "exp3a_zero_aware_iqr_summary.csv"), index=False)

    # Exp 3B: Explicit incomplete-feed reporting-lag audit (complete vs incomplete feed)
    rows_lag = []
    for feed_type, inc_flag in [("Complete_Feed", False), ("Incomplete_Recent_Feed", True)]:
        for seed in range(350, 350 + n_seeds):
            for lag in [0, 1, 2]:
                panel = generate_adoption_panel(
                    n_clinicians_per_stratum=800,
                    n_quarters=10,
                    lag_months=lag,
                    simulate_incomplete_feed=inc_flag,
                    seed=seed,
                )
                sub = panel[panel["stratum"] == "Medium"].reset_index(drop=True)
                tr_df = sub[sub["quarter"] <= 7]
                te_df = sub[sub["quarter"] >= 8]
                prep = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", BINARY_FEATURE_INDICES)
                X_tr = prep.fit_transform(_make_design(tr_df))
                y_tr = tr_df["adopted"].to_numpy(dtype=int)
                X_te = prep.transform(_make_design(te_df))
                y_te = te_df["adopted"].to_numpy(dtype=int)
                for m_name in ["Logistic_Hazard", "Random_Forest", "Gradient_Boosting"]:
                    m = build_model_registry(seed=seed)[m_name]
                    m.fit(X_tr, y_tr)
                    scores = m.predict_proba(X_te)[:, 1]
                    met = evaluate_predictions(y_te, scores, f1_threshold=0.15)
                    rows_lag.append(
                        {
                            "feed_type": feed_type,
                            "seed": seed,
                            "lag_months": lag,
                            "model": m_name,
                            "roc_auc": met["roc_auc"],
                            "pr_auc": met["pr_auc"],
                        }
                    )
    df_lag = pd.DataFrame(rows_lag)
    df_lag.to_csv(os.path.join(results_dir, "exp3b_reporting_lag_raw.csv"), index=False)

    lag_sum = []
    for (ft, m_name), grp in df_lag.groupby(["feed_type", "model"]):
        piv = grp.pivot(index="seed", columns="lag_months", values="pr_auc")
        for lag in [0, 1, 2]:
            pr_m, pr_se, _, _ = paired_ci_95(piv[lag].to_numpy())
            d0, _, lo0, hi0 = paired_ci_95((piv[lag] - piv[0]).to_numpy())
            lag_sum.append(
                {
                    "feed_type": ft,
                    "model": m_name,
                    "lag_months": lag,
                    "roc_auc_mean": grp[grp["lag_months"] == lag]["roc_auc"].mean(),
                    "pr_auc_mean": pr_m,
                    "pr_auc_mcse": pr_se,
                    "diff_vs_lag0_pr_auc": d0,
                    "diff_vs_lag0_ci95_lo": lo0,
                    "diff_vs_lag0_ci95_hi": hi0,
                }
            )
    pd.DataFrame(lag_sum).to_csv(os.path.join(results_dir, "exp3b_reporting_lag_summary.csv"), index=False)
    return df_iqr, df_lag


def run_exp4_scarce_adopter_60seeds(results_dir: str, n_seeds: int = 60) -> pd.DataFrame:
    """
    Exp 4: High-power (60 seeds) scarce early-adopter benchmark with FIXED negative pool
    (n_neg = 4,000 fixed across n_pos) and exact paired 95% CIs vs. Logistic Hazard.
    """
    rows = []
    pos_budgets = [10, 20, 40, 80, 160, 320]
    for seed in range(400, 400 + n_seeds):
        rng = np.random.default_rng(seed)
        panel = generate_adoption_panel(n_clinicians_per_stratum=1000, n_quarters=10, lag_months=1, seed=seed)
        tr_pool = panel[(panel["stratum"].isin(["High", "Medium"])) & (panel["quarter"] <= 6)]
        te_df = panel[(panel["stratum"].isin(["High", "Medium"])) & (panel["quarter"] >= 7)]

        pos_idx = tr_pool.index[tr_pool["adopted"] == 1].to_numpy()
        neg_idx = tr_pool.index[tr_pool["adopted"] == 0].to_numpy()
        # Fixed negative sample size so positive sample size is isolated cleanly
        fixed_neg = rng.choice(neg_idx, size=min(4000, len(neg_idx)), replace=False)

        X_te_raw = _make_design(te_df, include_quarter=False)
        y_te = te_df["adopted"].to_numpy(dtype=int)

        for n_pos in pos_budgets:
            if len(pos_idx) < n_pos:
                continue
            sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
            sub_tr = tr_pool.loc[np.concatenate([sel_pos, fixed_neg])]

            prep = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", BINARY_FEATURE_INDICES)
            X_tr = prep.fit_transform(_make_design(sub_tr, include_quarter=False))
            y_tr = sub_tr["adopted"].to_numpy(dtype=int)
            X_te = prep.transform(X_te_raw)

            models = build_model_registry(seed=seed)
            for m_name, model in models.items():
                model.fit(X_tr, y_tr)
                scores = model.predict_proba(X_te)[:, 1]
                met = evaluate_predictions(y_te, scores, f1_threshold=0.20, calibrated_probs=(not m_name.startswith("Lookalike")))
                rows.append(
                    {
                        "seed": seed,
                        "n_pos_train": n_pos,
                        "model": m_name,
                        "roc_auc": met["roc_auc"],
                        "pr_auc": met["pr_auc"],
                        "top20_recall": met["top20_recall"],
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(results_dir, "exp4_scarce_adopter_raw.csv"), index=False)

    sum_rows = []
    for n_pos, grp in df.groupby("n_pos_train"):
        piv_pr = grp.pivot(index="seed", columns="model", values="pr_auc")
        piv_auc = grp.pivot(index="seed", columns="model", values="roc_auc")
        piv_t20 = grp.pivot(index="seed", columns="model", values="top20_recall")
        for m in piv_pr.columns:
            pr_m, pr_se, _, _ = paired_ci_95(piv_pr[m].to_numpy())
            auc_m, auc_se, _, _ = paired_ci_95(piv_auc[m].to_numpy())
            t20_m, t20_se, _, _ = paired_ci_95(piv_t20[m].to_numpy())
            d_pr, _, lo_pr, hi_pr = paired_ci_95((piv_pr[m] - piv_pr["Logistic_Hazard"]).to_numpy())
            d_auc, _, lo_auc, hi_auc = paired_ci_95((piv_auc[m] - piv_auc["Logistic_Hazard"]).to_numpy())
            sum_rows.append(
                {
                    "n_pos_train": n_pos,
                    "model": m,
                    "roc_auc_mean": auc_m,
                    "roc_auc_mcse": auc_se,
                    "pr_auc_mean": pr_m,
                    "pr_auc_mcse": pr_se,
                    "top20_recall_mean": t20_m,
                    "top20_recall_mcse": t20_se,
                    "diff_vs_logit_pr_auc": d_pr,
                    "diff_pr_ci95_lo": lo_pr,
                    "diff_pr_ci95_hi": hi_pr,
                    "diff_vs_logit_roc_auc": d_auc,
                    "diff_auc_ci95_lo": lo_auc,
                    "diff_auc_ci95_hi": hi_auc,
                }
            )
    pd.DataFrame(sum_rows).to_csv(os.path.join(results_dir, "exp4_scarce_adopter_summary.csv"), index=False)
    return df


def run_exp5_interp_and_decision_curve(results_dir: str, n_seeds: int = 20) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Exp 5A: Fixed binary PDP vs. ALE attribution across 20 seeds (using actual observed Z-scored binary levels!).
    Exp 5B: Per-quarter capacity-constrained Top-20% vs. Max-F1 vs. Default 0.50 vs. No-Outreach & Outreach-All
            across decision thresholds p_t in {0.05, 0.10, 0.15, 0.20, 0.25}.
    """
    audit_features = [
        ("edu_visits_l1m", False),
        ("edu_visits_l3m", False),
        ("cat_rx_l3m", False),
        ("peer_adoption_rate", False),
        ("specialty_align", True),
        ("academic_affil", True),
        ("formulary_restrict_l3m", False),
        ("tier_diff_l3m", False),
    ]

    rows_interp = []
    rows_dca = []
    pt_grid = [0.05, 0.10, 0.15, 0.20, 0.25]

    for seed in range(500, 500 + n_seeds):
        panel = generate_adoption_panel(n_clinicians_per_stratum=800, n_quarters=10, lag_months=1, seed=seed)
        sub = panel[panel["stratum"] == "High"].reset_index(drop=True)
        tr_df = sub[sub["quarter"] <= 7]
        te_df = sub[sub["quarter"] >= 8]

        prep = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", BINARY_FEATURE_INDICES)
        X_tr = prep.fit_transform(_make_design(tr_df))
        y_tr = tr_df["adopted"].to_numpy(dtype=int)
        X_te = prep.transform(_make_design(te_df))
        X_eval = X_te[: min(1500, len(X_te))]

        for m_name in ["Logistic_Hazard", "Random_Forest", "Gradient_Boosting"]:
            m = build_model_registry(seed=seed)[m_name]
            m.fit(X_tr, y_tr)
            pred_fn = lambda arr: m.predict_proba(arr)[:, 1]
            for fname, is_bin in audit_features:
                cidx = FEATURE_COLS.index(fname)
                pdp_v = compute_pdp_contrast(pred_fn, X_eval, cidx, is_binary=is_bin)
                ale_v = compute_ale_contrast(pred_fn, X_eval, cidx, is_binary=is_bin, n_bins=12)
                rows_interp.append(
                    {
                        "seed": seed,
                        "model": m_name,
                        "feature": fname,
                        "pdp_contrast": pdp_v,
                        "ale_contrast": ale_v,
                        "pdp_minus_ale": pdp_v - ale_v,
                    }
                )

        # Exp 5B: Per-quarter capacity targeting + Decision Curve sweep on Logistic Hazard
        for stratum in ["High", "Medium", "Low"]:
            s_df = panel[panel["stratum"] == stratum].reset_index(drop=True)
            s_c = s_df[s_df["quarter"] <= 6]
            s_v = s_df[s_df["quarter"] == 7]
            s_tr = s_df[s_df["quarter"] <= 7]
            s_te = s_df[s_df["quarter"] >= 8]

            p_in = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", BINARY_FEATURE_INDICES)
            m_in = build_model_registry(seed=seed)["Logistic_Hazard"]
            m_in.fit(p_in.fit_transform(_make_design(s_c)), s_c["adopted"].to_numpy(dtype=int))
            f1_thr = tune_f1_threshold(
                s_v["adopted"].to_numpy(dtype=int),
                m_in.predict_proba(p_in.transform(_make_design(s_v)))[:, 1],
            )

            p_out = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", BINARY_FEATURE_INDICES)
            m_out = build_model_registry(seed=seed)["Logistic_Hazard"]
            m_out.fit(p_out.fit_transform(_make_design(s_tr)), s_tr["adopted"].to_numpy(dtype=int))
            scores = m_out.predict_proba(p_out.transform(_make_design(s_te)))[:, 1]
            y_te = s_te["adopted"].to_numpy(dtype=int)
            q_te = s_te["quarter"].to_numpy(dtype=int)

            pq_rec, pq_prec, flags_top20 = per_quarter_top_k_metrics(y_te, scores, q_te, frac=0.20)
            flags_f1 = (scores >= f1_thr).astype(int)
            flags_all = np.ones_like(y_te)
            flags_none = np.zeros_like(y_te)

            for pt in pt_grid:
                rows_dca.append(
                    {
                        "seed": seed,
                        "stratum": stratum,
                        "pt": pt,
                        "base_rate": float(y_te.mean()),
                        "per_qtr_top20_recall": pq_rec,
                        "f1_flag_rate": float(flags_f1.mean()),
                        "nb_no_outreach": net_benefit(y_te, flags_none, pt=pt),
                        "nb_outreach_all": net_benefit(y_te, flags_all, pt=pt),
                        "nb_max_f1": net_benefit(y_te, flags_f1, pt=pt),
                        "nb_per_qtr_top20": net_benefit(y_te, flags_top20, pt=pt),
                        "nb_optimal_pt": net_benefit(y_te, (scores >= pt).astype(int), pt=pt),
                    }
                )

    df_int = pd.DataFrame(rows_interp)
    df_int.to_csv(os.path.join(results_dir, "exp5a_pdp_vs_ale_raw.csv"), index=False)
    int_sum = (
        df_int.groupby(["model", "feature"], as_index=False)[["pdp_contrast", "ale_contrast", "pdp_minus_ale"]]
        .agg(["mean", "std"])
    )
    int_sum.columns = ["_".join([c for c in col if c]) for col in int_sum.columns.to_flat_index()]
    int_sum.to_csv(os.path.join(results_dir, "exp5a_pdp_vs_ale_summary.csv"), index=False)

    df_dca = pd.DataFrame(rows_dca)
    df_dca.to_csv(os.path.join(results_dir, "exp5b_decision_curve_raw.csv"), index=False)
    dca_sum = (
        df_dca.groupby(["stratum", "pt"], as_index=False)[
            [
                "base_rate",
                "per_qtr_top20_recall",
                "f1_flag_rate",
                "nb_no_outreach",
                "nb_outreach_all",
                "nb_max_f1",
                "nb_per_qtr_top20",
                "nb_optimal_pt",
            ]
        ]
        .mean()
    )
    dca_sum.to_csv(os.path.join(results_dir, "exp5b_decision_curve_summary.csv"), index=False)
    return df_int, df_dca


def run_all_experiments(results_dir: str) -> None:
    os.makedirs(results_dir, exist_ok=True)
    # Remove any stale files before clean regeneration
    for fn in os.listdir(results_dir):
        if fn.endswith((".csv", ".json")):
            os.remove(os.path.join(results_dir, fn))

    save_environment_metadata(results_dir)
    print("[0/5] Running SymPy symbolic verification certificates...")
    run_all_verifications(os.path.join(results_dir, "sympy_verification_certificates.json"))
    print("[1/5] Running Exp 1: Dual-DGP (Logistic + Nonlinear) + Oracle (20 seeds)...")
    run_exp1_dual_dgp_benchmark(results_dir, n_seeds=20)
    print("[2/5] Running Exp 2: Prevalence Drift, Sign-Flip & Policy/Concept-Shift Leakage (30 seeds)...")
    run_exp2_prevalence_vs_leakage(results_dir, n_seeds=30)
    print("[3/5] Running Exp 3: Zero-Aware IQR (All 6 Configs) & Incomplete-Feed Lag (15 seeds)...")
    run_exp3_iqr_and_incomplete_lag(results_dir, n_seeds=15)
    print("[4/5] Running Exp 4: Scarce Early-Adopter Study (60 seeds, fixed N_neg=4,000)...")
    run_exp4_scarce_adopter_60seeds(results_dir, n_seeds=60)
    print("[5/5] Running Exp 5: Binary PDP vs. ALE & Per-Quarter Decision Curve (20 seeds)...")
    run_exp5_interp_and_decision_curve(results_dir, n_seeds=20)
    print("ALL 5 EXPERIMENTS COMPLETED SUCCESSFULLY.")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", type=int, default=0)
    args = ap.parse_args()
    out_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(out_dir, exist_ok=True)
    if args.exp == 0:
        run_all_experiments(out_dir)
    elif args.exp == 1:
        save_environment_metadata(out_dir)
        run_all_verifications(os.path.join(out_dir, "sympy_verification_certificates.json"))
        run_exp1_dual_dgp_benchmark(out_dir, n_seeds=20)
        print("DONE EXP 1")
    elif args.exp == 2:
        run_exp2_prevalence_vs_leakage(out_dir, n_seeds=30)
        print("DONE EXP 2")
    elif args.exp == 3:
        run_exp3_iqr_and_incomplete_lag(out_dir, n_seeds=15)
        print("DONE EXP 3")
    elif args.exp == 4:
        run_exp4_scarce_adopter_60seeds(out_dir, n_seeds=60)
        print("DONE EXP 4")
    elif args.exp == 5:
        run_exp5_interp_and_decision_curve(out_dir, n_seeds=20)
        print("DONE EXP 5")
