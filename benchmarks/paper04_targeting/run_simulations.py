"""Upgraded Master Experiment Suite for Paper 04 Modified (v2).

Runs all simulation & semi-synthetic benchmarks with deterministic seeding, zero OpenMP
oversubscription (OMP_NUM_THREADS=1), paired Wilcoxon + Holm-Bonferroni tests, and SHA-256 manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import wilcoxon

from hdi.targeting.dgp import ColdStartV2Config, generate_coldstart_ecosystem_v2
from hdi.targeting.models import run_all_methods_on_ecosystem_v2


def _holm_bonferroni(pvals: List[float]) -> List[float]:
    m = len(pvals)
    idx = np.argsort(pvals)
    adj = np.ones(m)
    running_max = 0.0
    for rank, i in enumerate(idx):
        val = min(1.0, pvals[i] * (m - rank))
        running_max = max(running_max, val)
        adj[i] = running_max
    return adj.tolist()


def _one_exp1(seed: int, c0: float) -> List[Dict]:
    cfg = ColdStartV2Config(
        name=f"Exp1_c0_{c0:.2f}",
        call_cost_rx_equiv=c0,
        covariate_shift_strength=0.65,
        analog_mismatch_level=1.0,
        seed=seed,
    )
    eco = generate_coldstart_ecosystem_v2(cfg)
    res = run_all_methods_on_ecosystem_v2(
        eco,
        q_fdr=0.15,
        include_extended_baselines=True,
        include_ablations=True,
        include_conformal_variants=False,
    )
    rows = []
    for m, d in res.items():
        r = {"seed": seed, "c0": c0, "method": m}
        r.update(d)
        rows.append(r)
    return rows


def run_exp1_v2(out_dir: Path, n_seeds: int = 20, n_jobs: int = 6):
    t0 = time.time()
    print(f"[Exp 1 v2] Running {n_seeds} seeds x 3 call-cost hurdles (c0=0.35, 1.05, 1.65)...", flush=True)
    jobs = [(100 + s, c0) for c0 in [0.35, 1.05, 1.65] for s in range(n_seeds)]
    chunks = Parallel(n_jobs=n_jobs)(delayed(_one_exp1)(s, c0) for s, c0 in jobs)
    raw = pd.DataFrame([r for ch in chunks for r in ch])
    raw.to_csv(out_dir / "exp1_main_v2_raw.csv", index=False)

    num_cols = [
        "n_selected", "realized_eiv_total", "realized_net_profit", "pct_oracle_eiv_at_k",
        "pct_oracle_net_profit", "mean_eiv_per_call", "mean_net_per_call", "roi_ratio",
        "empirical_fdr", "uncapped_fdr", "discovery_power", "sure_thing_waste",
        "loyalist_waste", "spearman_eiv", "tau_rmse", "comm_tau_bias", "amc_tau_bias",
        "blend_alpha_loao", "kappa_clip_frac", "ate_bound_covered", "abstained_calls",
    ]
    present = [c for c in num_cols if c in raw.columns]
    agg_dict = {}
    for c in present:
        agg_dict[f"{c}_mean"] = (c, "mean")
        agg_dict[f"{c}_sd"] = (c, "std")
    summ = raw.groupby(["c0", "method"], as_index=False).agg(**agg_dict)
    summ.to_csv(out_dir / "exp1_main_v2_summary.csv", index=False)

    # Paired Wilcoxon + Holm-Bonferroni tests across seeds
    stat_rows = []
    for c0 in [0.35, 1.05, 1.65]:
        sub = raw[raw["c0"] == c0]
        a2_df = sub[sub["method"] == "A2_MACT_MNAR_Uplift"].sort_values("seed")
        cs_df = sub[sub["method"] == "MACT_CS_WCS_Pruned"].sort_values("seed")
        comps = [m for m in sub["method"].unique() if m not in ("A2_MACT_MNAR_Uplift", "MACT_CS_WCS_Pruned")]
        p_eiv, p_net, p_fdr = [], [], []
        tmp = []
        for comp in comps:
            cdf = sub[sub["method"] == comp].sort_values("seed")
            d_eiv = a2_df["pct_oracle_eiv_at_k"].values - cdf["pct_oracle_eiv_at_k"].values
            d_net = cs_df["realized_net_profit"].values - cdf["realized_net_profit"].values
            d_fdr = cdf["empirical_fdr"].values - cs_df["empirical_fdr"].values
            try:
                pe = float(wilcoxon(d_eiv, alternative="greater").pvalue) if np.any(d_eiv != 0) else 1.0
            except Exception:
                pe = 1.0
            try:
                pn = float(wilcoxon(d_net, alternative="greater").pvalue) if np.any(d_net != 0) else 1.0
            except Exception:
                pn = 1.0
            try:
                pf = float(wilcoxon(d_fdr, alternative="greater").pvalue) if np.any(d_fdr != 0) else 1.0
            except Exception:
                pf = 1.0
            p_eiv.append(pe)
            p_net.append(pn)
            p_fdr.append(pf)
            tmp.append({
                "c0": c0,
                "comparator": comp,
                "delta_A2_oracle_eiv_pp": float(d_eiv.mean()),
                "delta_A2_ci_lo": float(np.quantile(d_eiv, 0.025)),
                "delta_A2_ci_hi": float(np.quantile(d_eiv, 0.975)),
                "p_A2_eiv_raw": pe,
                "delta_CS_net_profit": float(d_net.mean()),
                "p_CS_net_raw": pn,
                "delta_fdr_reduction": float(d_fdr.mean()),
                "p_CS_fdr_raw": pf,
            })
        for r, ha, hn, hf in zip(tmp, _holm_bonferroni(p_eiv), _holm_bonferroni(p_net), _holm_bonferroni(p_fdr)):
            r["p_A2_eiv_holm"] = ha
            r["p_CS_net_holm"] = hn
            r["p_CS_fdr_holm"] = hf
            stat_rows.append(r)

    pd.DataFrame(stat_rows).to_csv(out_dir / "exp1_paired_stats_v2.csv", index=False)
    print(f"[Exp 1 v2] Done in {time.time() - t0:.1f}s", flush=True)


def _one_exp2(seed: int, reg_name: str, s_val: float, geom: str) -> List[Dict]:
    cfg = ColdStartV2Config(
        name=reg_name,
        analog_mismatch_level=s_val,
        uplift_geometry=geom,
        call_cost_rx_equiv=0.35,
        seed=seed,
    )
    eco = generate_coldstart_ecosystem_v2(cfg)
    res = run_all_methods_on_ecosystem_v2(
        eco, q_fdr=0.15, include_extended_baselines=False, include_ablations=True, include_conformal_variants=False
    )
    keep = ["B1_Equal_RF_Composite", "B3_Pooled_HGBT", "B4_Equal_MultiAnalog", "B6_Outcome_Only_Target",
            "Abl_No_Sim_Weight", "A2_MACT_MNAR_Uplift", "MACT_CS_WCS_Pruned"]
    return [{"seed": seed, "regime": reg_name, "s_level": s_val, "method": m, **res[m]} for m in keep if m in res]


def run_exp2_v2(out_dir: Path, n_seeds: int = 15, n_jobs: int = 6):
    t0 = time.time()
    print(f"[Exp 2 v2] Running {n_seeds} seeds x 4 analog-mismatch & negative-transfer regimes...", flush=True)
    regimes = [
        ("Homogeneous_s0.0", 0.0, "non_monotonic"),
        ("Realistic_s1.0", 1.0, "non_monotonic"),
        ("Severe_NegTransfer_s2.0", 2.0, "non_monotonic"),
        ("Monotonic_Control", 1.0, "monotonic_control"),
    ]
    jobs = [(200 + s, rn, sv, gm) for rn, sv, gm in regimes for s in range(n_seeds)]
    chunks = Parallel(n_jobs=n_jobs)(delayed(_one_exp2)(s, rn, sv, gm) for s, rn, sv, gm in jobs)
    raw = pd.DataFrame([r for ch in chunks for r in ch])
    raw.to_csv(out_dir / "exp2_analog_mismatch_v2_raw.csv", index=False)
    summ = raw.groupby(["regime", "method"], as_index=False).agg(
        pct_oracle_eiv_mean=("pct_oracle_eiv_at_k", "mean"),
        pct_oracle_eiv_sd=("pct_oracle_eiv_at_k", "std"),
        realized_net_profit_mean=("realized_net_profit", "mean"),
        tau_rmse_mean=("tau_rmse", "mean"),
        empirical_fdr_mean=("empirical_fdr", "mean"),
        w_analog_1_mean=("w_analog_1", "mean"),
        w_analog_4_mean=("w_analog_4_distractor", "mean"),
        theta_hat_mean=("theta_hat", "mean"),
    )
    summ.to_csv(out_dir / "exp2_analog_mismatch_v2.csv", index=False)
    print(f"[Exp 2 v2] Done in {time.time() - t0:.1f}s", flush=True)


def _one_exp3(seed: int, spec: Dict) -> List[Dict]:
    cfg = ColdStartV2Config(
        name=spec["name"],
        amc_reporting_rho=spec["amc_rho"],
        comm_reporting_rho=spec["comm_rho"],
        rho_audit_bias=spec.get("audit_bias", 0.0),
        false_positive_eps=spec.get("fp_eps", 0.0),
        unobserved_confound_gamma=spec.get("gamma", 1.0),
        intensive_depth_lift=spec.get("depth_lift", 0.0),
        call_cost_rx_equiv=0.35,
        seed=seed,
    )
    eco = generate_coldstart_ecosystem_v2(cfg)
    res = run_all_methods_on_ecosystem_v2(
        eco,
        q_fdr=0.15,
        include_extended_baselines=True,
        include_ablations=False,
        include_conformal_variants=False,
        estimate_intensive_depth=(spec.get("depth_lift", 0.0) > 0.0),
        include_stage3=False,
    )
    keep = ["B3_Pooled_HGBT", "B5_Naive_Proxy_Uplift", "B7_Orthog_RF_Approx", "B8_DR_Learner", "B10_PU_IPW_Misclass", "A2_MACT_MNAR_Uplift"]
    return [{"seed": seed, "stress_regime": spec["name"], "method": m, **res[m]} for m in keep if m in res]


def run_exp3_v2(out_dir: Path, n_seeds: int = 15, n_jobs: int = 4):
    t0 = time.time()
    print(f"[Exp 3] Running {n_seeds} seeds x 10 MNAR / False-Positive / Confounding / Depth-Lift stress regimes...", flush=True)
    specs = [
        {"name": "Extreme_Sparse_9pct", "amc_rho": 0.04, "comm_rho": 0.15},
        {"name": "Realistic_26pct", "amc_rho": 0.08, "comm_rho": 0.32},
        {"name": "Audit_Under_-25pct", "amc_rho": 0.08, "comm_rho": 0.32, "audit_bias": -0.25},
        {"name": "Audit_Over_+25pct", "amc_rho": 0.08, "comm_rho": 0.32, "audit_bias": 0.25},
        {"name": "FalsePos_eps2pct", "amc_rho": 0.08, "comm_rho": 0.32, "fp_eps": 0.02},
        {"name": "FalsePos_eps5pct", "amc_rho": 0.08, "comm_rho": 0.32, "fp_eps": 0.05},
        {"name": "Confound_Gamma1.25", "amc_rho": 0.08, "comm_rho": 0.32, "gamma": 1.25},
        {"name": "Confound_Gamma1.50", "amc_rho": 0.08, "comm_rho": 0.32, "gamma": 1.50},
        {"name": "Confound_Gamma2.00", "amc_rho": 0.08, "comm_rho": 0.32, "gamma": 2.00},
        {"name": "Intensive_Depth_Lift", "amc_rho": 0.08, "comm_rho": 0.32, "depth_lift": 0.35},
    ]
    jobs = [(300 + s, sp) for sp in specs for s in range(n_seeds)]
    chunks = Parallel(n_jobs=n_jobs)(delayed(_one_exp3)(s, sp) for s, sp in jobs)
    raw = pd.DataFrame([r for ch in chunks for r in ch])
    raw.to_csv(out_dir / "exp3_mnar_stress_v2_raw.csv", index=False)
    summ = raw.groupby(["stress_regime", "method"], as_index=False).agg(
        tau_rmse_mean=("tau_rmse", "mean"),
        tau_rmse_sd=("tau_rmse", "std"),
        comm_tau_bias_mean=("comm_tau_bias", "mean"),
        amc_tau_bias_mean=("amc_tau_bias", "mean"),
        pct_oracle_eiv_mean=("pct_oracle_eiv_at_k", "mean"),
        spearman_eiv_mean=("spearman_eiv", "mean"),
        ate_bound_covered_mean=("ate_bound_covered", "mean"),
        ate_bound_covered_relaxed_mean=("ate_bound_covered_relaxed", "mean"),
        prior_inconsistent_frac_mean=("prior_inconsistent_frac", "mean"),
        mean_bound_width_mean=("mean_bound_width", "mean"),
        kappa_clip_frac_mean=("kappa_clip_frac", "mean"),
    )
    summ.to_csv(out_dir / "exp3_mnar_stress_v2.csv", index=False)
    print(f"[Exp 3] Done in {time.time() - t0:.1f}s", flush=True)


def _one_exp4(seed: int, q_val: float) -> List[Dict]:
    cfg = ColdStartV2Config(
        name=f"Exp4_q_{q_val:.2f}",
        covariate_shift_strength=1.15,
        call_cost_rx_equiv=1.05,
        seed=seed,
    )
    eco = generate_coldstart_ecosystem_v2(cfg)
    res = run_all_methods_on_ecosystem_v2(
        eco,
        q_fdr=q_val,
        include_extended_baselines=False,
        include_ablations=False,
        include_conformal_variants=True,
    )
    keep = ["A2_MACT_MNAR_Uplift", "Unweighted_Conformal", "Naive_Weighted_BH", "MACT_CS_WCS_Pruned"]
    return [{"seed": seed, "q_target": q_val, "method": m, **res[m]} for m in keep if m in res]


def run_exp4_v2(out_dir: Path, n_seeds: int = 20, n_jobs: int = 4):
    t0 = time.time()
    print(f"[Exp 4] Running {n_seeds} seeds x 5 q-levels comparing exact Eq. 6 WCS-Pruned vs Naive Weighted BH...", flush=True)
    jobs = [(400 + s, q) for q in [0.05, 0.10, 0.15, 0.20, 0.25] for s in range(n_seeds)]
    chunks = Parallel(n_jobs=n_jobs)(delayed(_one_exp4)(s, q) for s, q in jobs)
    raw = pd.DataFrame([r for ch in chunks for r in ch])
    raw.to_csv(out_dir / "exp4_conformal_wcs_v2_raw.csv", index=False)
    summ = raw.groupby(["q_target", "method"], as_index=False).agg(
        n_seeds=("seed", "count"),
        empirical_fdr_mean=("empirical_fdr", "mean"),
        empirical_fdr_sd=("empirical_fdr", "std"),
        uncapped_fdr_mean=("uncapped_fdr", "mean"),
        uncapped_fdr_sd=("uncapped_fdr", "std"),
        discovery_power_mean=("discovery_power", "mean"),
        n_selected_mean=("n_selected", "mean"),
        realized_net_profit_mean=("realized_net_profit", "mean"),
        mean_eiv_per_call_mean=("mean_eiv_per_call", "mean"),
        ess_cal_frac_mean=("ess_cal_frac", "mean"),
    )
    summ["fdr_se"] = summ["empirical_fdr_sd"] / np.sqrt(summ["n_seeds"])
    summ["uncapped_fdr_se"] = summ["uncapped_fdr_sd"] / np.sqrt(summ["n_seeds"])
    summ.to_csv(out_dir / "exp4_conformal_wcs_v2.csv", index=False)
    print(f"[Exp 4] Done in {time.time() - t0:.1f}s", flush=True)


def _one_exp5c(seed: int, cms_log_vol: np.ndarray) -> List[Dict]:
    cfg = ColdStartV2Config(
        name="Exp5C_SemiSynth_CMS",
        call_cost_rx_equiv=0.35,
        covariate_shift_strength=0.65,
        analog_mismatch_level=1.0,
        seed=seed,
    )
    eco = generate_coldstart_ecosystem_v2(cfg, cms_empirical_log_vol=cms_log_vol)
    res = run_all_methods_on_ecosystem_v2(
        eco, q_fdr=0.15, include_extended_baselines=True, include_ablations=False, include_conformal_variants=False
    )
    return [{"seed": seed, "method": m, **d} for m, d in res.items()]


def run_exp5c_v2(root: Path, out_dir: Path, n_seeds: int = 15, n_jobs: int = 4):
    t0 = time.time()
    print(f"[Exp 5C] Running {n_seeds} seeds anchored on real 2022 CMS oncology log-volume (N=12,434)...", flush=True)
    csv_v3 = root / "data" / "cms_2022_2024_oncology_v3_anonymized.csv"
    assert csv_v3.exists(), f"Missing CMS dataset: {csv_v3}"
    df_cms = pd.read_csv(csv_v3)
    cms_log_vol = df_cms["log_tot_clms_2022"].dropna().values.astype(float)

    chunks = Parallel(n_jobs=n_jobs)(delayed(_one_exp5c)(500 + s, cms_log_vol) for s in range(n_seeds))
    raw = pd.DataFrame([r for ch in chunks for r in ch])
    raw.to_csv(out_dir / "exp5c_semisynth_cms_v2_raw.csv", index=False)
    summ = raw.groupby("method", as_index=False).agg(
        pct_oracle_eiv_mean=("pct_oracle_eiv_at_k", "mean"),
        pct_oracle_eiv_sd=("pct_oracle_eiv_at_k", "std"),
        realized_net_profit_mean=("realized_net_profit", "mean"),
        tau_rmse_mean=("tau_rmse", "mean"),
        empirical_fdr_mean=("empirical_fdr", "mean"),
        sure_thing_waste_mean=("sure_thing_waste", "mean"),
        spearman_eiv_mean=("spearman_eiv", "mean"),
    ).sort_values("pct_oracle_eiv_mean", ascending=False)
    summ.to_csv(out_dir / "exp5c_semisynth_cms_v2.csv", index=False)
    print(f"[Exp 5C] Done in {time.time() - t0:.1f}s", flush=True)


def run_clipping_sensitivity_v2(out_dir: Path, n_seeds: int = 10, n_jobs: int = 4):
    """Audit pseudo-outcome clipping sensitivity across B10 PU-IPW, B8 DR-Learner, B7 Orthog-RF, and A2 kappa_min."""
    from hdi.targeting.models import (
        ExactMNARHybridUpliftV2,
        _fit_dr_learner_baseline,
        _fit_orthog_rf_approx_baseline,
        _fit_pu_ipw_misclass_baseline,
        _fit_weighted_hurdle_depth,
        _predict_weighted_depth,
        compute_analog_transfer_weights,
        evaluate_targeting_policy,
    )

    def _one_clip(seed: int) -> List[Dict]:
        cfg = ColdStartV2Config(name="ClipSens", call_cost_rx_equiv=0.35, covariate_shift_strength=0.65, analog_mismatch_level=1.0, seed=seed)
        eco = generate_coldstart_ecosystem_v2(cfg)
        analogs, target = eco["analogs"], eco["target"]
        X_t = target["X"]
        k_cap = max(10, int(round(cfg.budget_frac * len(X_t))))
        w_star, _, _ = compute_analog_transfer_weights(analogs, X_t, target["market_attrs"])
        w_eq = np.full(len(analogs), 1.0 / len(analogs))
        X_pool = np.vstack([a["X"] for a in analogs])
        Z_pool = np.concatenate([a["Z_obs"] for a in analogs])
        Y_pool = np.concatenate([a["Y_obs"] for a in analogs])
        d_sim, _ = _predict_weighted_depth(_fit_weighted_hurdle_depth(analogs, w_star, seed=seed), X_t)
        d_eq, _ = _predict_weighted_depth(_fit_weighted_hurdle_depth(analogs, w_eq, seed=seed), X_t)
        out_rows = []
        for lbl, cl in [("B10_PU_IPW_Unclipped", None), ("B10_PU_IPW_Clip6", 6.0)]:
            m = _fit_pu_ipw_misclass_baseline(analogs, w_star, cfg.amc_reporting_rho, cfg.comm_reporting_rho, 0.0, clip_limit=cl, seed=seed)
            th = np.clip(m.predict(X_t), -0.05, 0.70)
            ev = evaluate_targeting_policy(np.argsort(-(th * d_sim))[:k_cap], th * d_sim, target, k_cap, 0.35)
            out_rows.append({"seed": seed, "variant": lbl, "pct_oracle_eiv": ev["pct_oracle_eiv_at_k"], "tau_rmse": float(np.sqrt(np.mean((th - target["tau_true"]) ** 2)))})
        for lbl, cl in [("B8_DR_Unclipped", None), ("B8_DR_Clip2.5", 2.5)]:
            m = _fit_dr_learner_baseline(X_pool, Z_pool, Y_pool, clip_limit=cl, seed=seed)
            th = np.clip(m.predict(X_t), -0.05, 0.70)
            ev = evaluate_targeting_policy(np.argsort(-(th * d_eq))[:k_cap], th * d_eq, target, k_cap, 0.35)
            out_rows.append({"seed": seed, "variant": lbl, "pct_oracle_eiv": ev["pct_oracle_eiv_at_k"], "tau_rmse": float(np.sqrt(np.mean((th - target["tau_true"]) ** 2)))})
        for lbl, cl in [("B7_OrthogRF_Clip2.5", 2.5), ("B7_OrthogRF_Clip6.0", 6.0)]:
            m = _fit_orthog_rf_approx_baseline(X_pool, Z_pool, Y_pool, clip_limit=cl, seed=seed)
            th = np.clip(m.predict(X_t), -0.05, 0.70)
            ev = evaluate_targeting_policy(np.argsort(-(th * d_eq))[:k_cap], th * d_eq, target, k_cap, 0.35)
            out_rows.append({"seed": seed, "variant": lbl, "pct_oracle_eiv": ev["pct_oracle_eiv_at_k"], "tau_rmse": float(np.sqrt(np.mean((th - target["tau_true"]) ** 2)))})
        for km in [0.10, 0.22, 0.35]:
            m = ExactMNARHybridUpliftV2(use_mnar_correction=True, kappa_min=km, seed=seed).fit(analogs, w_star, cfg.amc_reporting_rho, cfg.comm_reporting_rho)
            th = m.predict(X_t)
            ev = evaluate_targeting_policy(np.argsort(-(th * d_sim))[:k_cap], th * d_sim, target, k_cap, 0.35)
            out_rows.append({"seed": seed, "variant": f"A2_MACT_kmin_{km:.2f}", "pct_oracle_eiv": ev["pct_oracle_eiv_at_k"], "tau_rmse": float(np.sqrt(np.mean((th - target["tau_true"]) ** 2)))})
        return out_rows

    t0 = time.time()
    print(f"[ClipSens] Running {n_seeds}-seed clipping & kappa_min sensitivity audit...", flush=True)
    chunks = Parallel(n_jobs=n_jobs)(delayed(_one_clip)(100 + s) for s in range(n_seeds))
    df_c = pd.DataFrame([r for ch in chunks for r in ch])
    summ = df_c.groupby("variant", as_index=False).agg(
        pct_oracle_eiv_mean=("pct_oracle_eiv", "mean"),
        pct_oracle_eiv_sd=("pct_oracle_eiv", "std"),
        tau_rmse_mean=("tau_rmse", "mean"),
        tau_rmse_sd=("tau_rmse", "std"),
    )
    summ.to_csv(out_dir / "exp1_clipping_sensitivity_v2.csv", index=False)
    print(f"[ClipSens] Done in {time.time() - t0:.1f}s", flush=True)


def write_manifest(out_dir: Path):
    files = {}
    for p in sorted(out_dir.glob("*.csv")):
        files[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    (out_dir / "experiment_manifest_v2.json").write_text(json.dumps({"sha256": files}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", type=str, default="all", choices=["1", "2", "3", "4", "5c", "clip", "all"])
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    out_dir = root / "results_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.exp in ("1", "all"):
        run_exp1_v2(out_dir, n_seeds=20, n_jobs=args.jobs)
    if args.exp in ("2", "all"):
        run_exp2_v2(out_dir, n_seeds=15, n_jobs=args.jobs)
    if args.exp in ("3", "all"):
        run_exp3_v2(out_dir, n_seeds=15, n_jobs=args.jobs)
    if args.exp in ("4", "all"):
        run_exp4_v2(out_dir, n_seeds=20, n_jobs=args.jobs)
    if args.exp in ("5c", "all"):
        run_exp5c_v2(root, out_dir, n_seeds=15, n_jobs=args.jobs)
    if args.exp in ("clip", "all"):
        run_clipping_sensitivity_v2(out_dir, n_seeds=10, n_jobs=args.jobs)
    write_manifest(out_dir)
