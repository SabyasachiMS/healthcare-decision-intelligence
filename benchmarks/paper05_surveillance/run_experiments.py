"""
Complete Upgraded 4-Experiment Empirical & Monte Carlo Validation Suite for Paper 05 v2:
  - 4-core ProcessPoolExecutor parallelism + modular --exp {all,1,2,3,4} CLI
  - Strict CMS-aligned primary + complementary disclosure suppression on ALL released state CSVs
  - Exp 1: Real 2022-2024 CMS Reconciliation Ledger, Sharp Bounds (Frame C lead, Frame A,
           Frame B +25%/+50%/+100% sensitivity, unknown-RUCA propagation), Exact 2D-DP vs
           Capped Raking vs LC-ZINB, and 20-rep Stage-1+2 Bootstrap Unconditional 95% CIs
  - Exp 2: Held-Out Aggregate Validation (LC-NB vs LC-ZINB vs ZI-NB vs CC-NB) PLUS
           5-Fold Unseen-State Geographic CV AND Temporal (2023 -> 2024) Out-of-Sample Validation
  - Exp 3: Multi-Cutoff Artificial Masking (c' in {20, 25, 30}) with LC-ZINB, Paired Bootstrap
           95% CIs for (2D-DP - Capped Raking), and Runtime/Peak-Memory Benchmarks
  - Exp 4: 6-Regime Monte Carlo Stress-Test Suite (50 seeds x 30 states = 1,500 state-years/regime):
           including Empirical CMS Ratio (1.23x), Dual Conditional/Marginal R5 Truth, LC-ZINB
           under R4/R5, Fair 2x4 Factorial Decision-Rule Comparison (Raw <0.80 vs Bayesian lFDR
           on Complete / Published-Only / Raking / 2D-DP), ROC-AUC, Matched-FPR Power, and
           Sharp-Bound Calibrated Abstention
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import f as f_dist
from scipy.stats import pearsonr

import sys
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from models_lc_hde import (
    LeftCensoredNBGLM,
    LeftCensoredZINBGLM,
    apply_disclosure_suppression,
    bayesian_local_fdr_select,
    capped_raking_baseline,
    compute_censored_pmf_matrix,
    compute_sharp_disclosure_bounds,
    exact_2d_dp_constrained_posterior,
)

DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
N_WORKERS = min(4, os.cpu_count() or 2)


def winkler_score(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    width = hi - lo
    pen_lo = (2.0 / alpha) * np.maximum(lo - y_true, 0.0)
    pen_hi = (2.0 / alpha) * np.maximum(y_true - hi, 0.0)
    return width + pen_lo + pen_hi


def roc_auc_binary(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    n_pos, n_neg = int(np.sum(y)), int(np.sum(~y))
    if n_pos == 0 or n_neg == 0:
        return np.nan
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=float)
    s_sorted = s[order]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return (float(np.sum(ranks[y])) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def matched_fpr_power(y_true: np.ndarray, scores: np.ndarray, target_fpr: float = 0.10) -> float:
    y = np.asarray(y_true, dtype=bool)
    s = np.asarray(scores, dtype=float)
    if not np.any(y) or not np.any(~y):
        return np.nan
    thresh = float(np.quantile(s[~y], 1.0 - target_fpr))
    return 100.0 * float(np.mean(s[y] > thresh))


def build_feature_matrix(df_prov: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    n = len(df_prov)
    is_nm = df_prov["is_nonmetro"].to_numpy(dtype=float)
    is_md = df_prov["is_onc_md"].to_numpy(dtype=float)
    log_clms = np.log1p(np.maximum(df_prov["tot_clms"].to_numpy(dtype=float), 0.0))
    log_clms_z = (log_clms - np.mean(log_clms)) / max(float(np.std(log_clms)), 1e-6)
    brnd_sh = np.clip(df_prov["brnd_share"].to_numpy(dtype=float), 0.0, 1.0)
    lis_sh = np.clip(df_prov["lis_share"].to_numpy(dtype=float), 0.0, 1.0)
    risk = df_prov["avg_risk_imp"].to_numpy(dtype=float)
    risk_z = (risk - np.mean(risk)) / max(float(np.std(risk)), 1e-6)

    X = np.column_stack([np.ones(n), is_nm, is_md, log_clms_z, brnd_sh, lis_sh, risk_z])
    benes = np.maximum(df_prov["tot_benes_imp"].to_numpy(dtype=float), 1.0)
    offset = np.log(benes)
    return X, offset


def apply_master_cross_file_disclosure_mask(
    df_state: pd.DataFrame,
    df_dp_state_raw: Optional[pd.DataFrame] = None,
) -> Dict[str, Dict[str, int]]:
    """
    Build ONE unified master disclosure mask across ALL released state-level CSVs:
      - ledger_state_2022_2024.csv
      - exp1_dp_state_2024.csv
      - exp2_heldout_state_detail.csv
    Primary suppression triggers:
      (0 < S_s < 11) OR (0 < M_s < 3) OR (eligible_min11_guard == 0 in 2024 state inference).
    Complementary (secondary) suppression:
      Within every (year, brand, gnrc) group, if exactly 1 row is primary-suppressed,
      also suppress the next-smallest non-zero row so NO masked cell can be recovered by
      subtracting released rows from national totals or by cross-joining released CSVs.
    """
    if df_dp_state_raw is None:
        raw_p = DATA_DIR / "internal_exp1_dp_state_2024_raw.parquet"
        if raw_p.exists():
            df_dp_state_raw = pd.read_parquet(raw_p)

    st_work = df_state.reset_index(drop=True).copy()
    st_work["eligible_min11_guard_master"] = 1
    if df_dp_state_raw is not None and len(df_dp_state_raw) > 0:
        elig_map = {
            (2024, str(r["brand"]), str(r["state"])): int(r["eligible_min11_guard"])
            for _, r in df_dp_state_raw.iterrows()
        }
        st_work["eligible_min11_guard_master"] = [
            elig_map.get((int(r["year"]), str(r["brand"]), str(r["state"])), 1)
            if bool(r["is_primary"]) else 1
            for _, r in st_work.iterrows()
        ]

    led_mask_cols = [
        "geo_clms", "geo_hcps", "geo_benes", "geo_cost",
        "S_s_hid_clms", "M_s_hid_hcps", "pct_clms_hid", "pct_hcps_hid",
        "avg_hid_clms_per_hcp",
    ]
    pub_ledger = apply_disclosure_suppression(
        st_work,
        group_cols=["year", "brand", "gnrc"],
        s_col="S_s_hid_clms",
        m_col="M_s_hid_hcps",
        mask_cols=led_mask_cols,
        elig_col="eligible_min11_guard_master",
        min_s=11,
        min_m=3,
    ).drop(columns=["eligible_min11_guard_master"])
    pub_ledger.to_csv(RESULTS_DIR / "ledger_state_2022_2024.csv", index=False)

    # Master status lookup for 2024 primary rows (keyed by (brand, state))
    l24_prim = pub_ledger[(pub_ledger["year"] == 2024) & (pub_ledger["is_primary"])]
    master_24_status = {
        (str(r["brand"]), str(r["state"])): str(r["disclosure_status"])
        for _, r in l24_prim.iterrows()
    }
    summary = {"ledger_state_2022_2024.csv": {str(k): int(v) for k, v in pub_ledger["disclosure_status"].value_counts().items()}}

    # Apply IDENTICAL master mask to exp1_dp_state_2024.csv
    if df_dp_state_raw is not None and len(df_dp_state_raw) > 0:
        dp_pub = df_dp_state_raw.reset_index(drop=True).copy()
        dp_status = [master_24_status[(str(r["brand"]), str(r["state"]))] for _, r in dp_pub.iterrows()]
        dp_pub["disclosure_status"] = dp_status
        dp_sup = dp_pub["disclosure_status"].isin(["PRIMARY_SUPPRESSED", "COMPLEMENTARY_SUPPRESSED"])
        dp_mask_cols = [
            "geo_clms", "S_s", "M_s", "sharp_lo_pct", "sharp_hi_pct",
            "dp_nonmetro_pct", "dp_ci_lo_pct", "dp_ci_hi_pct", "rk_nonmetro_pct", "dp_vs_rk_diff_clms",
        ]
        for col in dp_mask_cols:
            if col in dp_pub.columns:
                dp_pub[col] = dp_pub[col].astype(float)
                dp_pub.loc[dp_sup, col] = np.nan
        dp_pub.to_csv(RESULTS_DIR / "exp1_dp_state_2024.csv", index=False)
        summary["exp1_dp_state_2024.csv"] = {str(k): int(v) for k, v in dp_pub["disclosure_status"].value_counts().items()}

    # Apply IDENTICAL master mask to exp2_heldout_state_detail.csv (restoring raw S_true/M_true from working ledger first)
    e2_path = RESULTS_DIR / "exp2_heldout_state_detail.csv"
    if e2_path.exists():
        e2_df = pd.read_csv(e2_path)
        raw24_sm = {
            (str(r["brand"]), str(r["state"])): (float(r["S_s_hid_clms"]), float(r["M_s_hid_hcps"]))
            for _, r in st_work[(st_work["year"] == 2024) & (st_work["is_primary"])].iterrows()
        }
        e2_status = [master_24_status.get((str(r["brand"]), str(r["state"])), str(r["disclosure_status"])) for _, r in e2_df.iterrows()]
        e2_df["disclosure_status"] = e2_status
        e2_df["S_true"] = [raw24_sm.get((str(r["brand"]), str(r["state"])), (np.nan, np.nan))[0] for _, r in e2_df.iterrows()]
        e2_df["M_true"] = [raw24_sm.get((str(r["brand"]), str(r["state"])), (np.nan, np.nan))[1] for _, r in e2_df.iterrows()]
        e2_sup = e2_df["disclosure_status"].isin(["PRIMARY_SUPPRESSED", "COMPLEMENTARY_SUPPRESSED"])
        for col in ["S_true", "M_true"]:
            if col in e2_df.columns:
                e2_df[col] = e2_df[col].astype(float)
                e2_df.loc[e2_sup, col] = np.nan
        e2_df.to_csv(e2_path, index=False)
        summary["exp2_heldout_state_detail.csv"] = {str(k): int(v) for k, v in e2_df["disclosure_status"].value_counts().items()}

    print("Unified Master Cross-File Disclosure Mask Applied:", summary, flush=True)
    return summary


def export_suppressed_public_ledger(df_state: pd.DataFrame) -> Dict[str, int]:
    res = apply_master_cross_file_disclosure_mask(df_state)
    return res["ledger_state_2022_2024.csv"]


# ---------------------------------------------------------------------------
# EXPERIMENT 1 WORKER (per brand, parallelized across 4 CPU cores)
# ---------------------------------------------------------------------------
def _exp1_brand_worker(args):
    brand, brand_idx, b_sub_records, y, X24, off24, st24_arr, nm24_arr, state_indices_24, n_boot_s1 = args
    t_b = time.time()
    cens = y < 11.0
    ks = np.arange(11, dtype=float)

    lc_mod = LeftCensoredNBGLM(U=10, mode="left_censored", ridge=1e-4).fit(X24, y, cens, off24)
    w_all = compute_censored_pmf_matrix(lc_mod.predict_mu(X24, off24), lc_mod.r_, U=10)

    zinb_mod = LeftCensoredZINBGLM(U=10, ridge_beta=1e-3, ridge_gamma=1e-1).fit(X24, y, cens, off24, nb_warm=lc_mod)
    w_zinb_all = zinb_mod.predict_censored_pmf(X24, off24, U=10)

    zi_mod = LeftCensoredNBGLM(U=10, mode="zero_imputed", ridge=1e-4).fit(X24, y, cens, off24)

    tot_geo = tot_obs = tot_obs_R = tot_obs_unk = 0
    tot_dp_mean = tot_dp_var = tot_rk_mean = tot_zinb_rk_mean = tot_uncon_mean = 0.0
    tot_lo_A = tot_hi_A = tot_lo_C = tot_hi_C = 0
    n_dp_states = 0
    feasible_states_meta = []
    dp_state_rows = []

    for srow in b_sub_records:
        st = srow["state"]
        S_s, M_s = int(srow["S_s"]), int(srow["M_s"])
        obs_R, obs_unk = int(srow["obs_R_clms"]), int(srow["obs_unk_clms"])
        geo_c, obs_c = int(srow["geo_clms"]), int(srow["obs_clms"])

        mask_st_cens = (st24_arr == st) & cens
        is_r = nm24_arr[mask_st_cens]
        w_st = w_all[mask_st_cens]
        w_st_zinb = w_zinb_all[mask_st_cens]

        n_R_st, n_U_st = int(np.sum(is_r)), int(np.sum(~is_r))
        b_st = compute_sharp_disclosure_bounds(S_s, M_s, n_R_st, n_U_st, U=10)
        b_st_C = compute_sharp_disclosure_bounds(S_s, M_s, max(M_s, 10000), max(M_s, 10000), U=10)
        if not b_st["feasible"]:
            continue

        uncon_R = float(np.sum((w_st[is_r] @ ks))) if n_R_st > 0 else 0.0
        dp_res = exact_2d_dp_constrained_posterior(w_st, is_r, S_s=S_s, M_s=M_s, U=10)
        rk_res = capped_raking_baseline(w_st, is_r, S_s=S_s, M_s=M_s, U=10)
        zinb_rk_res = capped_raking_baseline(w_st_zinb, is_r, S_s=S_s, M_s=M_s, U=10)

        tot_geo += geo_c; tot_obs += obs_c; tot_obs_R += obs_R; tot_obs_unk += obs_unk
        tot_dp_mean += dp_res["S_R_mean"]; tot_dp_var += dp_res["S_R_sd"] ** 2
        tot_rk_mean += rk_res["S_R_mean"]; tot_zinb_rk_mean += zinb_rk_res["S_R_mean"]
        tot_uncon_mean += uncon_R
        tot_lo_A += b_st["S_R_min"]; tot_hi_A += b_st["S_R_max"]
        tot_lo_C += b_st_C["S_R_min"]; tot_hi_C += b_st_C["S_R_max"]
        n_dp_states += 1
        feasible_states_meta.append((S_s, M_s, mask_st_cens, is_r))

        st_eligible = int((n_R_st >= 11) and (n_U_st >= 11) and ((S_s == 0) or (S_s >= 11 and M_s >= 3)))
        dp_state_rows.append({
            "year": 2024, "brand": brand, "tier": srow["tier"], "state": st,
            "geo_clms": geo_c, "obs_clms": obs_c, "obs_R_clms": obs_R, "obs_unk_clms": obs_unk,
            "S_s": S_s, "M_s": M_s, "n_R_cens": n_R_st, "n_U_cens": n_U_st,
            "eligible_min11_guard": st_eligible,
            "pub_only_nonmetro_pct": round(100.0 * obs_R / max(obs_c, 1), 2) if obs_c > 0 else np.nan,
            "sharp_lo_pct": round(100.0 * (obs_R + b_st["S_R_min"]) / max(geo_c, 1), 2),
            "sharp_hi_pct": round(100.0 * (obs_R + obs_unk + b_st["S_R_max"]) / max(geo_c, 1), 2),
            "dp_nonmetro_pct": round(100.0 * (obs_R + dp_res["S_R_mean"]) / max(geo_c, 1), 2),
            "dp_ci_lo_pct": round(100.0 * (obs_R + dp_res["S_R_ci_lo"]) / max(geo_c, 1), 2),
            "dp_ci_hi_pct": round(100.0 * (obs_R + dp_res["S_R_ci_hi"]) / max(geo_c, 1), 2),
            "rk_nonmetro_pct": round(100.0 * (obs_R + rk_res["S_R_mean"]) / max(geo_c, 1), 2),
            "dp_vs_rk_diff_clms": round(dp_res["S_R_mean"] - rk_res["S_R_mean"], 4),
        })

    # B=200 state-stratified provider bootstrap (deterministic per brand) + convergence tracking at B=20,50,100,200
    # Precondition BFGS by inverse square-root of full-sample Hessian H^{-1/2} for exact MLE in ~4 iterations
    from scipy.optimize import minimize as _sp_minimize
    rng_boot = np.random.default_rng(202605 + brand_idx * 97)
    init_full = np.append(lc_mod.beta_, math.log(lc_mod.r_))
    d_p = len(init_full)
    H_full = np.zeros((d_p, d_p))
    eps_h = 1e-4
    for j_h in range(d_p):
        eh = np.zeros(d_p); eh[j_h] = eps_h
        _, gp = lc_mod._neg_loglik_and_grad(init_full + eh, X24, y, cens, off24)
        _, gm = lc_mod._neg_loglik_and_grad(init_full - eh, X24, y, cens, off24)
        H_full[:, j_h] = (gp - gm) / (2.0 * eps_h)
    H_full = 0.5 * (H_full + H_full.T)
    ev, evec = np.linalg.eigh(H_full)
    P_prec = evec @ np.diag(1.0 / np.sqrt(np.maximum(ev, 1e-3))) @ evec.T

    boot_nat_sr = []
    for _ in range(n_boot_s1):
        b_idx = np.concatenate([rng_boot.choice(idx_s, size=len(idx_s), replace=True) for idx_s in state_indices_24.values()])
        Xb, yb, cb, ob = X24[b_idx], y[b_idx], cens[b_idx], off24[b_idx]
        def _f_u(u_vec):
            val, g_v = lc_mod._neg_loglik_and_grad(init_full + P_prec @ u_vec, Xb, yb, cb, ob)
            return val, P_prec.T @ g_v
        res_b = _sp_minimize(_f_u, np.zeros(d_p), method="BFGS", jac=True, options={"gtol": 1e-4, "maxiter": 15})
        th_b = init_full + P_prec @ res_b.x
        beta_b, r_b = th_b[:X24.shape[1]], math.exp(float(np.clip(th_b[X24.shape[1]], -6.0, 6.0)))
        mu_b = np.exp(np.clip(off24 + X24 @ beta_b, -18.0, 14.0))
        w_b = compute_censored_pmf_matrix(mu_b, r_b, U=10)
        sr_b_tot = 0.0
        for S_s_i, M_s_i, mask_i, is_r_i in feasible_states_meta:
            rk_b = capped_raking_baseline(w_b[mask_i], is_r_i, S_s=S_s_i, M_s=M_s_i, U=10)
            sr_b_tot += rk_b["S_R_mean"]
        boot_nat_sr.append(sr_b_tot)

    boot_arr = np.asarray(boot_nat_sr, dtype=float)
    var_stage1 = float(np.var(boot_arr, ddof=1))
    sd_stage2 = math.sqrt(tot_dp_var)
    sd_total = math.sqrt(tot_dp_var + var_stage1)

    conv_rows = []
    for b_cut in [20, 50, 100, n_boot_s1]:
        if b_cut <= len(boot_arr):
            v_b = float(np.var(boot_arr[:b_cut], ddof=1))
            sd_tot_b = math.sqrt(tot_dp_var + v_b)
            lo_b = 100.0 * (tot_obs_R + max(tot_lo_A, tot_dp_mean - 1.96 * sd_tot_b)) / max(tot_geo, 1)
            hi_b = 100.0 * (tot_obs_R + min(tot_hi_A, tot_dp_mean + 1.96 * sd_tot_b)) / max(tot_geo, 1)
            conv_rows.append({
                "brand": brand, "tier": b_sub_records[0]["tier"], "B": b_cut,
                "stage1_sd_clms": round(math.sqrt(v_b), 2),
                "total_sd_clms": round(sd_tot_b, 2),
                "uncond_ci95_lo_pct": round(lo_b, 2),
                "uncond_ci95_hi_pct": round(hi_b, 2),
            })

    dp_pct = 100.0 * (tot_obs_R + tot_dp_mean) / max(tot_geo, 1)
    cond_lo = 100.0 * (tot_obs_R + max(tot_lo_A, tot_dp_mean - 1.96 * sd_stage2)) / max(tot_geo, 1)
    cond_hi = 100.0 * (tot_obs_R + min(tot_hi_A, tot_dp_mean + 1.96 * sd_stage2)) / max(tot_geo, 1)
    uncond_lo = 100.0 * (tot_obs_R + max(tot_lo_A, tot_dp_mean - 1.96 * sd_total)) / max(tot_geo, 1)
    uncond_hi = 100.0 * (tot_obs_R + min(tot_hi_A, tot_dp_mean + 1.96 * sd_total)) / max(tot_geo, 1)

    rk_pct = 100.0 * (tot_obs_R + tot_rk_mean) / max(tot_geo, 1)
    zinb_rk_pct = 100.0 * (tot_obs_R + tot_zinb_rk_mean) / max(tot_geo, 1)

    drug_row = {
        "year": 2024, "brand": brand, "tier": b_sub_records[0]["tier"], "n_states_dp": n_dp_states,
        "n_boot_s1": n_boot_s1,
        "lc_nb_beta_nonmetro": round(float(lc_mod.beta_[1]), 4),
        "zi_nb_beta_nonmetro": round(float(zi_mod.beta_[1]), 4),
        "lc_nb_dispersion_r": round(float(lc_mod.r_), 4),
        "lc_zinb_dispersion_r": round(float(zinb_mod.r_), 4),
        "pub_only_nonmetro_pct": round(100.0 * tot_obs_R / max(tot_obs, 1), 2),
        "sharp_lo_C_pct": round(100.0 * (tot_obs_R + tot_lo_C) / max(tot_geo, 1), 2),
        "sharp_hi_C_unk_pct": round(100.0 * (tot_obs_R + tot_obs_unk + tot_hi_C) / max(tot_geo, 1), 2),
        "sharp_lo_A_pct": round(100.0 * (tot_obs_R + tot_lo_A) / max(tot_geo, 1), 2),
        "sharp_hi_A_unk_pct": round(100.0 * (tot_obs_R + tot_obs_unk + tot_hi_A) / max(tot_geo, 1), 2),
        "dp_nonmetro_pct": round(dp_pct, 2),
        "cond_ci95_lo_pct": round(cond_lo, 2), "cond_ci95_hi_pct": round(cond_hi, 2),
        "uncond_ci95_lo_pct": round(uncond_lo, 2), "uncond_ci95_hi_pct": round(uncond_hi, 2),
        "stage1_sd_clms": round(math.sqrt(var_stage1), 2), "stage2_sd_clms": round(sd_stage2, 2),
        "rk_nonmetro_pct": round(rk_pct, 2), "zinb_rk_nonmetro_pct": round(zinb_rk_pct, 2),
        "uncon_nonmetro_pct": round(100.0 * (tot_obs_R + tot_uncon_mean) / max(tot_geo, 1), 2),
    }
    print(f"  {brand:10s}: pub={drug_row['pub_only_nonmetro_pct']:.2f}%, DP={dp_pct:.2f}% "
          f"cond=[{cond_lo:.2f},{cond_hi:.2f}] uncond(B={n_boot_s1})=[{uncond_lo:.2f},{uncond_hi:.2f}] "
          f"RK={rk_pct:.2f}% ZINB-RK={zinb_rk_pct:.2f}% ({time.time()-t_b:.1f}s)", flush=True)
    return brand_idx, drug_row, dp_state_rows, conv_rows


def run_experiment_1(df_state: pd.DataFrame, df_prov: pd.DataFrame, df_clms: pd.DataFrame, n_boot_s1: int = 200) -> None:
    print(f"\n=== Running Experiment 1 ({N_WORKERS} cores, B={n_boot_s1}): Sharp Bounds & 2024 Constrained Inference ===", flush=True)
    prim_st = df_state[df_state["is_primary"]].copy()

    bound_rows = []
    for _, row in prim_st.iterrows():
        if row["valid_1_10"] != 1:
            continue
        S_s, M_s = int(row["S_s_hid_clms"]), int(row["M_s_hid_hcps"])
        n_R, n_U = int(row["frame_n_R_cens"]), int(row["frame_n_U_cens"])
        obs_c, obs_R, obs_U = int(row["obs_clms"]), int(row["obs_R_clms"]), int(row["obs_U_clms"])
        obs_unk_clms = max(0, obs_c - obs_R - obs_U)
        obs_unk_hcps = int(row["obs_unk_ruca_hcps"])

        b_C = compute_sharp_disclosure_bounds(S_s, M_s, max(M_s, 10000), max(M_s, 10000), U=10)
        b_A = compute_sharp_disclosure_bounds(S_s, M_s, n_R, n_U, U=10)
        b_B25 = compute_sharp_disclosure_bounds(S_s, M_s, int(math.ceil(1.25 * n_R)), max(n_U, M_s), U=10)
        b_B50 = compute_sharp_disclosure_bounds(S_s, M_s, int(math.ceil(1.50 * n_R)), max(n_U, M_s), U=10)
        b_B100 = compute_sharp_disclosure_bounds(S_s, M_s, int(math.ceil(2.00 * n_R)), max(n_U, M_s), U=10)
        # Symmetric sensitivity: expand BOTH rural AND metropolitan candidate pools by +50%
        b_Bsym50 = compute_sharp_disclosure_bounds(S_s, M_s, int(math.ceil(1.50 * n_R)), int(math.ceil(1.50 * n_U)), U=10)

        bound_rows.append({
            "year": int(row["year"]), "brand": row["brand"], "gnrc": row["gnrc"], "tier": row["tier"], "state": row["state"],
            "geo_clms": int(row["geo_clms"]), "obs_clms": obs_c, "obs_R_clms": obs_R, "obs_U_clms": obs_U,
            "obs_unk_clms": obs_unk_clms, "obs_unk_hcps": obs_unk_hcps, "S_s": S_s, "M_s": M_s,
            "n_R_cens": n_R, "n_U_cens": n_U, "frame_A_feasible": int(b_A["feasible"]),
            "S_R_min_C": b_C["S_R_min"], "S_R_max_C": b_C["S_R_max"],
            "S_R_min_A": b_A["S_R_min"] if b_A["feasible"] else b_C["S_R_min"],
            "S_R_max_A": b_A["S_R_max"] if b_A["feasible"] else b_C["S_R_max"],
            "S_R_min_B25": b_B25["S_R_min"] if b_B25["feasible"] else b_C["S_R_min"],
            "S_R_max_B25": b_B25["S_R_max"] if b_B25["feasible"] else b_C["S_R_max"],
            "S_R_min_B50": b_B50["S_R_min"] if b_B50["feasible"] else b_C["S_R_min"],
            "S_R_max_B50": b_B50["S_R_max"] if b_B50["feasible"] else b_C["S_R_max"],
            "S_R_min_B100": b_B100["S_R_min"] if b_B100["feasible"] else b_C["S_R_min"],
            "S_R_max_B100": b_B100["S_R_max"] if b_B100["feasible"] else b_C["S_R_max"],
            "S_R_min_Bsym50": b_Bsym50["S_R_min"] if b_Bsym50["feasible"] else b_C["S_R_min"],
            "S_R_max_Bsym50": b_Bsym50["S_R_max"] if b_Bsym50["feasible"] else b_C["S_R_max"],
            "erased_to_zero": int(row["state_erased_to_zero"]),
        })

    df_b = pd.DataFrame(bound_rows)
    nat_bounds = []
    for (yr, brand, gnrc, tier), g in df_b.groupby(["year", "brand", "gnrc", "tier"], sort=False):
        geo_tot, obs_tot, obs_R = int(g["geo_clms"].sum()), int(g["obs_clms"].sum()), int(g["obs_R_clms"].sum())
        obs_unk, obs_unk_h, S_tot = int(g["obs_unk_clms"].sum()), int(g["obs_unk_hcps"].sum()), int(g["S_s"].sum())

        lo_C = 100.0 * (obs_R + g["S_R_min_C"].sum()) / max(geo_tot, 1)
        hi_C = 100.0 * (obs_R + g["S_R_max_C"].sum()) / max(geo_tot, 1)
        hi_C_unk = 100.0 * (obs_R + obs_unk + g["S_R_max_C"].sum()) / max(geo_tot, 1)
        lo_A = 100.0 * (obs_R + g["S_R_min_A"].sum()) / max(geo_tot, 1)
        hi_A = 100.0 * (obs_R + g["S_R_max_A"].sum()) / max(geo_tot, 1)
        hi_A_unk = 100.0 * (obs_R + obs_unk + g["S_R_max_A"].sum()) / max(geo_tot, 1)
        lo_B25 = 100.0 * (obs_R + g["S_R_min_B25"].sum()) / max(geo_tot, 1)
        hi_B25 = 100.0 * (obs_R + obs_unk + g["S_R_max_B25"].sum()) / max(geo_tot, 1)
        lo_B50 = 100.0 * (obs_R + g["S_R_min_B50"].sum()) / max(geo_tot, 1)
        hi_B50 = 100.0 * (obs_R + obs_unk + g["S_R_max_B50"].sum()) / max(geo_tot, 1)
        lo_B100 = 100.0 * (obs_R + g["S_R_min_B100"].sum()) / max(geo_tot, 1)
        hi_B100 = 100.0 * (obs_R + obs_unk + g["S_R_max_B100"].sum()) / max(geo_tot, 1)
        lo_Bsym50 = 100.0 * (obs_R + g["S_R_min_Bsym50"].sum()) / max(geo_tot, 1)
        hi_Bsym50 = 100.0 * (obs_R + obs_unk + g["S_R_max_Bsym50"].sum()) / max(geo_tot, 1)

        nat_bounds.append({
            "year": yr, "brand": brand, "gnrc": gnrc, "tier": tier,
            "n_states_audited": len(g), "n_states_frame_A_feasible": int(g["frame_A_feasible"].sum()),
            "n_states_erased": int(g["erased_to_zero"].sum()),
            "geo_clms_51": geo_tot, "obs_clms_51": obs_tot,
            "obs_unk_ruca_hcps": obs_unk_h, "obs_unk_ruca_clms": obs_unk,
            "pct_clms_hid_51": round(100.0 * S_tot / max(geo_tot, 1), 2),
            "pub_only_nonmetro_pct": round(100.0 * obs_R / max(obs_tot, 1), 2),
            "sharp_lo_C_pct": round(lo_C, 2), "sharp_hi_C_pct": round(hi_C, 2),
            "sharp_hi_C_unk_pct": round(hi_C_unk, 2), "width_C_unk_pp": round(hi_C_unk - lo_C, 2),
            "sharp_lo_A_pct": round(lo_A, 2), "sharp_hi_A_pct": round(hi_A, 2),
            "sharp_hi_A_unk_pct": round(hi_A_unk, 2), "width_A_unk_pp": round(hi_A_unk - lo_A, 2),
            "sharp_lo_B25_pct": round(lo_B25, 2), "sharp_hi_B25_unk_pct": round(hi_B25, 2),
            "sharp_lo_B50_pct": round(lo_B50, 2), "sharp_hi_B50_unk_pct": round(hi_B50, 2),
            "width_B50_unk_pp": round(hi_B50 - lo_B50, 2),
            "sharp_lo_B100_pct": round(lo_B100, 2), "sharp_hi_B100_unk_pct": round(hi_B100, 2),
            "sharp_lo_Bsym50_pct": round(lo_Bsym50, 2), "sharp_hi_Bsym50_unk_pct": round(hi_Bsym50, 2),
            "frame_tightening_pp": round((hi_C_unk - lo_C) - (hi_A_unk - lo_A), 2),
        })

    df_nat_b = pd.DataFrame(nat_bounds)
    df_nat_b.to_csv(RESULTS_DIR / "exp1_sharp_bounds_2022_2024.csv", index=False)

    prov24 = df_prov[df_prov["year"] == 2024].copy().reset_index(drop=True)
    clms24 = df_clms[df_clms["year"] == 2024].copy()
    X24, off24 = build_feature_matrix(prov24)
    st24_arr = prov24["state"].to_numpy()
    nm24_arr = prov24["is_nonmetro"].to_numpy() == 1
    state_indices_24 = {st: np.where(st24_arr == st)[0] for st in sorted(np.unique(st24_arr))}

    brands_24 = df_nat_b[df_nat_b["year"] == 2024]["brand"].tolist()
    tasks = []
    for idx, brand in enumerate(brands_24):
        c_sub = clms24[clms24["brand"] == brand].set_index("pseudo_id")["tot_clms"]
        y = prov24["pseudo_id"].map(c_sub).fillna(0.0).to_numpy(dtype=float)
        b_sub_recs = df_b[(df_b["year"] == 2024) & (df_b["brand"] == brand)].to_dict("records")
        tasks.append((brand, idx, b_sub_recs, y, X24, off24, st24_arr, nm24_arr, state_indices_24, n_boot_s1))

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        results = list(ex.map(_exp1_brand_worker, tasks))
    results.sort(key=lambda t: t[0])

    dp_drug_rows = [r[1] for r in results]
    dp_state_rows = [s for r in results for s in r[2]]
    conv_all_rows = [c for r in results for c in r[3]]

    df_dp_drug = pd.DataFrame(dp_drug_rows)
    df_dp_state_raw = pd.DataFrame(dp_state_rows)
    # Save internal unmasked working copy locally in data/ (never exported in public ZIPs!)
    df_dp_state_raw.to_parquet(DATA_DIR / "internal_exp1_dp_state_2024_raw.parquet", index=False)

    df_dp_drug.to_csv(RESULTS_DIR / "exp1_dp_national_2024.csv", index=False)
    pd.DataFrame(conv_all_rows).to_csv(RESULTS_DIR / "exp1_bootstrap_convergence.csv", index=False)
    apply_master_cross_file_disclosure_mask(df_state, df_dp_state_raw)


# ---------------------------------------------------------------------------
# EXPERIMENT 2 WORKER (per brand, parallelized across 4 CPU cores)
# ---------------------------------------------------------------------------
def _exp2_brand_worker(args):
    brand_idx, brand, g_records, y, y23, X24, off24, X23, off23, st_arr_24, fold_arr_24 = args
    ks = np.arange(11, dtype=float)
    cens = y < 11.0
    cens23 = y23 < 11.0

    m_lc = LeftCensoredNBGLM(U=10, mode="left_censored", ridge=1e-4).fit(X24, y, cens, off24)
    m_zinb = LeftCensoredZINBGLM(U=10, ridge_beta=1e-3, ridge_gamma=1e-1).fit(X24, y, cens, off24, nb_warm=m_lc)
    m_zi = LeftCensoredNBGLM(U=10, mode="zero_imputed", ridge=1e-4).fit(X24, y, cens, off24)
    m_cc = LeftCensoredNBGLM(U=10, mode="complete_case", ridge=1e-4).fit(X24, y, cens, off24)

    w_lc = compute_censored_pmf_matrix(m_lc.predict_mu(X24, off24), m_lc.r_, U=10)
    w_zinb = m_zinb.predict_censored_pmf(X24, off24, U=10)
    w_zi = compute_censored_pmf_matrix(m_zi.predict_mu(X24, off24), m_zi.r_, U=10)
    w_cc = compute_censored_pmf_matrix(m_cc.predict_mu(X24, off24), m_cc.r_, U=10)

    eS_lc, eM_lc = w_lc @ ks, 1.0 - w_lc[:, 0]
    eS_zinb, eM_zinb = w_zinb @ ks, 1.0 - w_zinb[:, 0]
    eS_zi, eM_zi = w_zi @ ks, 1.0 - w_zi[:, 0]
    eS_cc, eM_cc = w_cc @ ks, 1.0 - w_cc[:, 0]

    init_lc = np.append(m_lc.beta_, math.log(m_lc.r_))
    init_zb = np.concatenate([m_zinb.beta_, m_zinb.gamma_, [math.log(m_zinb.r_)]])
    eS_lc_cv = np.zeros(len(y))
    eS_zinb_cv = np.zeros(len(y))
    for f_id in range(5):
        tr = fold_arr_24 != f_id
        te = fold_arr_24 == f_id
        if np.sum(~cens[tr]) < 5:
            eS_lc_cv[te], eS_zinb_cv[te] = eS_lc[te], eS_zinb[te]
            continue
        mf_lc = LeftCensoredNBGLM(U=10, mode="left_censored", ridge=1e-4).fit(X24[tr], y[tr], cens[tr], off24[tr], init_params=init_lc)
        eS_lc_cv[te] = compute_censored_pmf_matrix(mf_lc.predict_mu(X24[te], off24[te]), mf_lc.r_, U=10) @ ks
        mf_zb = LeftCensoredZINBGLM(U=10, ridge_beta=1e-3, ridge_gamma=1e-1).fit(X24[tr], y[tr], cens[tr], off24[tr], init_params=init_zb, maxiter=35)
        eS_zinb_cv[te] = mf_zb.predict_censored_pmf(X24[te], off24[te], U=10) @ ks

    has_temp = int(np.sum(~cens23)) >= 10
    if has_temp:
        mt_lc = LeftCensoredNBGLM(U=10, mode="left_censored", ridge=1e-4).fit(X23, y23, cens23, off23, init_params=init_lc)
        eS_lc_temp = compute_censored_pmf_matrix(mt_lc.predict_mu(X24, off24), mt_lc.r_, U=10) @ ks
        mt_zb = LeftCensoredZINBGLM(U=10, ridge_beta=1e-3, ridge_gamma=1e-1).fit(X23, y23, cens23, off23, init_params=init_zb, maxiter=35)
        eS_zinb_temp = mt_zb.predict_censored_pmf(X24, off24, U=10) @ ks
    else:
        eS_lc_temp = eS_zinb_temp = np.full(len(y), np.nan)

    S_t_l, M_t_l, S_lc_l, S_zb_l, S_zi_l, S_cc_l = [], [], [], [], [], []
    M_lc_l, M_zb_l, M_zi_l, M_cc_l = [], [], [], []
    S_lc_cv_l, S_zb_cv_l, S_lc_tmp_l, S_zb_tmp_l = [], [], [], []
    detail_rows = []

    for srow in g_records:
        st = srow["state"]
        mask = (st_arr_24 == st) & cens
        S_t, M_t = float(srow["S_s_hid_clms"]), float(srow["M_s_hid_hcps"])
        S_t_l.append(S_t); M_t_l.append(M_t)
        S_lc_l.append(float(np.sum(eS_lc[mask]))); M_lc_l.append(float(np.sum(eM_lc[mask])))
        S_zb_l.append(float(np.sum(eS_zinb[mask]))); M_zb_l.append(float(np.sum(eM_zinb[mask])))
        S_zi_l.append(float(np.sum(eS_zi[mask]))); M_zi_l.append(float(np.sum(eM_zi[mask])))
        S_cc_l.append(float(np.sum(eS_cc[mask]))); M_cc_l.append(float(np.sum(eM_cc[mask])))
        S_lc_cv_l.append(float(np.sum(eS_lc_cv[mask])))
        S_zb_cv_l.append(float(np.sum(eS_zinb_cv[mask])))
        S_lc_tmp_l.append(float(np.sum(eS_lc_temp[mask])) if has_temp else np.nan)
        S_zb_tmp_l.append(float(np.sum(eS_zinb_temp[mask])) if has_temp else np.nan)
        detail_rows.append({
            "brand": brand, "tier": srow["tier"], "state": st,
            "S_true": S_t, "S_lc": S_lc_l[-1], "S_zinb": S_zb_l[-1], "S_zi": S_zi_l[-1], "S_cc": S_cc_l[-1],
            "M_true": M_t, "M_lc": M_lc_l[-1], "M_zinb": M_zb_l[-1], "M_zi": M_zi_l[-1], "M_cc": M_cc_l[-1],
        })

    St, Mt = np.array(S_t_l), np.array(M_t_l)
    Slc, Szb, Szi, Scc = np.array(S_lc_l), np.array(S_zb_l), np.array(S_zi_l), np.array(S_cc_l)
    Mlc, Mzb, Mzi, Mcc = np.array(M_lc_l), np.array(M_zb_l), np.array(M_zi_l), np.array(M_cc_l)
    Slc_cv, Szb_cv = np.array(S_lc_cv_l), np.array(S_zb_cv_l)
    Slc_tm, Szb_tm = np.array(S_lc_tmp_l), np.array(S_zb_tmp_l)

    rng = np.random.default_rng(2026)
    n_s = len(St)
    diffs_S = [np.mean(np.abs(Szi[idx] - St[idx])) - np.mean(np.abs(Slc[idx] - St[idx]))
               for idx in (rng.integers(0, n_s, size=n_s) for _ in range(500))]
    ci_lo, ci_hi = float(np.percentile(diffs_S, 2.5)), float(np.percentile(diffs_S, 97.5))

    row_main = {
        "brand": brand, "tier": g_records[0]["tier"], "n_states": n_s,
        "true_S_nat": int(np.sum(St)), "lc_S_nat": round(float(np.sum(Slc)), 1),
        "zinb_S_nat": round(float(np.sum(Szb)), 1), "zi_S_nat": round(float(np.sum(Szi)), 1),
        "cc_S_nat": round(float(np.sum(Scc)), 1),
        "lc_S_mae": round(float(np.mean(np.abs(Slc - St))), 1),
        "zinb_S_mae": round(float(np.mean(np.abs(Szb - St))), 1),
        "zi_S_mae": round(float(np.mean(np.abs(Szi - St))), 1),
        "cc_S_mae": round(float(np.mean(np.abs(Scc - St))), 1),
        "lc_S_rmse": round(float(np.sqrt(np.mean((Slc - St) ** 2))), 1),
        "zinb_S_rmse": round(float(np.sqrt(np.mean((Szb - St) ** 2))), 1),
        "zi_S_rmse": round(float(np.sqrt(np.mean((Szi - St) ** 2))), 1),
        "lc_S_r": round(float(pearsonr(St, Slc)[0]), 4),
        "zinb_S_r": round(float(pearsonr(St, Szb)[0]), 4),
        "lc_M_mae": round(float(np.mean(np.abs(Mlc - Mt))), 1),
        "zinb_M_mae": round(float(np.mean(np.abs(Mzb - Mt))), 1),
        "zi_M_mae": round(float(np.mean(np.abs(Mzi - Mt))), 1),
        "cc_M_mae": round(float(np.mean(np.abs(Mcc - Mt))), 1),
        "lc_M_r": round(float(pearsonr(Mt, Mlc)[0]), 4),
        "mae_gain_vs_zi": round(float(np.mean(np.abs(Szi - St)) - np.mean(np.abs(Slc - St))), 1),
        "mae_gain_ci95_lo": round(ci_lo, 1), "mae_gain_ci95_hi": round(ci_hi, 1),
    }
    row_cv = {
        "brand": brand, "tier": g_records[0]["tier"], "n_states": n_s,
        "lc_insample_mae": round(float(np.mean(np.abs(Slc - St))), 1),
        "lc_unseen5fold_mae": round(float(np.mean(np.abs(Slc_cv - St))), 1),
        "zinb_insample_mae": round(float(np.mean(np.abs(Szb - St))), 1),
        "zinb_unseen5fold_mae": round(float(np.mean(np.abs(Szb_cv - St))), 1),
        "lc_unseen5fold_r": round(float(pearsonr(St, Slc_cv)[0]), 4),
        "zinb_unseen5fold_r": round(float(pearsonr(St, Szb_cv)[0]), 4),
        "lc_temporal_23to24_mae": round(float(np.mean(np.abs(Slc_tm - St))), 1) if has_temp else np.nan,
        "zinb_temporal_23to24_mae": round(float(np.mean(np.abs(Szb_tm - St))), 1) if has_temp else np.nan,
        "lc_temporal_23to24_r": round(float(pearsonr(St, Slc_tm)[0]), 4) if has_temp else np.nan,
    }
    print(f"  Exp2 {brand:10s}: true={row_main['true_S_nat']:,} LC={row_main['lc_S_nat']:,.0f} ZINB={row_main['zinb_S_nat']:,.0f} "
          f"CV5_MAE={row_cv['lc_unseen5fold_mae']:.1f}/{row_cv['zinb_unseen5fold_mae']:.1f}", flush=True)
    return brand_idx, row_main, row_cv, detail_rows


def run_experiment_2(df_state: pd.DataFrame, df_prov: pd.DataFrame, df_clms: pd.DataFrame) -> None:
    print(f"\n=== Running Experiment 2 ({N_WORKERS} cores): Held-Out Aggregate, LC-ZINB, 5-Fold CV & Temporal ===", flush=True)
    prov24 = df_prov[df_prov["year"] == 2024].copy().reset_index(drop=True)
    clms24 = df_clms[df_clms["year"] == 2024].copy()
    prov23 = df_prov[df_prov["year"] == 2023].copy().reset_index(drop=True)
    clms23 = df_clms[df_clms["year"] == 2023].copy()

    st24 = df_state[(df_state["year"] == 2024) & (df_state["is_primary"]) & (df_state["valid_1_10"] == 1)].copy()
    X24, off24 = build_feature_matrix(prov24)
    X23, off23 = build_feature_matrix(prov23)
    st_arr_24 = prov24["state"].to_numpy()
    fold_map = {st: i % 5 for i, st in enumerate(sorted(np.unique(st_arr_24)))}
    fold_arr_24 = np.array([fold_map[s] for s in st_arr_24])

    tasks = []
    for idx, (brand, g_st) in enumerate(st24.groupby("brand", sort=False)):
        y = prov24["pseudo_id"].map(clms24[clms24["brand"] == brand].set_index("pseudo_id")["tot_clms"]).fillna(0.0).to_numpy(dtype=float)
        y23 = prov23["pseudo_id"].map(clms23[clms23["brand"] == brand].set_index("pseudo_id")["tot_clms"]).fillna(0.0).to_numpy(dtype=float)
        tasks.append((idx, brand, g_st.to_dict("records"), y, y23, X24, off24, X23, off23, st_arr_24, fold_arr_24))

    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        res_list = list(ex.map(_exp2_brand_worker, tasks))
    res_list.sort(key=lambda t: t[0])

    df_e2 = pd.DataFrame([r[1] for r in res_list])
    df_e2_cv = pd.DataFrame([r[2] for r in res_list])
    df_e2_det_raw = pd.DataFrame([d for r in res_list for d in r[3]])
    df_e2_det_pub = apply_disclosure_suppression(
        df_e2_det_raw, group_cols=["brand"], s_col="S_true", m_col="M_true",
        mask_cols=["S_true", "M_true"], elig_col=None, min_s=11, min_m=3,
    )
    df_e2.to_csv(RESULTS_DIR / "exp2_heldout_state_totals.csv", index=False)
    df_e2_cv.to_csv(RESULTS_DIR / "exp2_cv_and_temporal_validation.csv", index=False)
    df_e2_det_pub.to_csv(RESULTS_DIR / "exp2_heldout_state_detail.csv", index=False)
    print("Exp 2 detail disclosure suppression counts:", df_e2_det_pub["disclosure_status"].value_counts().to_dict(), flush=True)


# ---------------------------------------------------------------------------
# EXPERIMENT 3: Multi-Cutoff Artificial Masking (c' in {20, 25, 30}) + Runtime Benchmark
# ---------------------------------------------------------------------------
def run_experiment_3(df_prov: pd.DataFrame, df_clms: pd.DataFrame) -> None:
    print("\n=== Running Experiment 3: Multi-Cutoff Artificial Masking (c'=20, 25, 30) & Runtime Benchmark ===", flush=True)
    prov24 = df_prov[df_prov["year"] == 2024].copy()
    clms24 = df_clms[df_clms["year"] == 2024].copy()
    target_brands = ["Ibrance", "Brukinsa", "Pomalyst", "Tagrisso", "Verzenio", "Cabometyx"]

    multicutoff_rows, c25_drug_rows, c25_state_rows = [], [], []
    for c_cut in [20, 25, 30]:
        U_shift = c_cut - 11 - 1
        ks_shift = np.arange(U_shift + 1, dtype=float)
        cut_eval_rows = []
        for brand in target_brands:
            c_sub = (
                clms24[clms24["brand"] == brand].rename(columns={"tot_clms": "drug_clms"})
                .merge(prov24, on=["pseudo_id", "state"], how="inner").reset_index(drop=True)
            )
            y_prime = (c_sub["drug_clms"].to_numpy(dtype=float) - 11.0).astype(int)
            cens_p = y_prime <= U_shift
            y_obs_p = np.where(cens_p, 0.0, y_prime.astype(float))
            X, off = build_feature_matrix(c_sub)

            m_lc = LeftCensoredNBGLM(U=U_shift, mode="left_censored", ridge=1e-4).fit(X, y_obs_p, cens_p, off)
            m_zb = LeftCensoredZINBGLM(U=U_shift, ridge_beta=1e-3, ridge_gamma=1e-1).fit(X, y_obs_p, cens_p, off, nb_warm=m_lc)
            m_zi = LeftCensoredNBGLM(U=U_shift, mode="zero_imputed", ridge=1e-4).fit(X, y_obs_p, cens_p, off)

            w_lc = compute_censored_pmf_matrix(m_lc.predict_mu(X, off), m_lc.r_, U=U_shift)
            w_zb = m_zb.predict_censored_pmf(X, off, U=U_shift)
            w_zi = compute_censored_pmf_matrix(m_zi.predict_mu(X, off), m_zi.r_, U=U_shift)

            st_arr = c_sub["state"].to_numpy()
            nm_arr = c_sub["is_nonmetro"].to_numpy() == 1
            drug_rows = []
            for st in sorted(np.unique(st_arr)):
                m_st = (st_arr == st) & cens_p
                if np.sum(m_st) < 5:
                    continue
                is_r = nm_arr[m_st]
                n_R, n_U = int(np.sum(is_r)), int(np.sum(~is_r))
                if n_R == 0 or n_U == 0:
                    continue
                y_st = y_prime[m_st]
                S_s, M_s, true_S_R = int(np.sum(y_st)), int(np.sum(y_st > 0)), int(np.sum(y_st[is_r]))
                b = compute_sharp_disclosure_bounds(S_s, M_s, n_R, n_U, U=U_shift)
                if not b["feasible"]:
                    continue

                rk = capped_raking_baseline(w_lc[m_st], is_r, S_s=S_s, M_s=M_s, U=U_shift)
                rk_zb = capped_raking_baseline(w_zb[m_st], is_r, S_s=S_s, M_s=M_s, U=U_shift)
                dp = exact_2d_dp_constrained_posterior(w_lc[m_st], is_r, S_s=S_s, M_s=M_s, U=U_shift)

                # Simple non-model allocation benchmarks (ChatGPT #9): candidate-share and published-share
                cand_share_sr = float(S_s * (n_R / max(n_R + n_U, 1)))
                obs_st = (st_arr == st) & (~cens_p)
                obs_tot_st = float(np.sum(y_prime[obs_st]))
                obs_r_st = float(np.sum(y_prime[obs_st & nm_arr]))
                pub_share_sr = float(S_s * (obs_r_st / obs_tot_st)) if obs_tot_st > 0 else cand_share_sr

                rec = {
                    "cutoff": c_cut, "brand": brand, "state": st, "n_R": n_R, "n_U": n_U, "S_s": S_s, "M_s": M_s, "true_S_R": true_S_R,
                    "b0_pub_only": 0.0, "b_cand_share": cand_share_sr, "b_pub_share": pub_share_sr,
                    "b1_zi_nb": float(np.sum(w_zi[m_st][is_r] @ ks_shift)),
                    "b2_uncon_lc_nb": float(np.sum(w_lc[m_st][is_r] @ ks_shift)),
                    "b2z_uncon_lc_zinb": float(np.sum(w_zb[m_st][is_r] @ ks_shift)),
                    "b3_raking_mean": rk["S_R_mean"], "b3_raking_lo": rk["S_R_ci_lo"], "b3_raking_hi": rk["S_R_ci_hi"],
                    "b3z_zinb_raking_mean": rk_zb["S_R_mean"],
                    "b4_bounds_mid": 0.5 * (b["S_R_min"] + b["S_R_max"]), "b4_lo": float(b["S_R_min"]), "b4_hi": float(b["S_R_max"]),
                    "dp_mean": dp["S_R_mean"], "dp_lo": dp["S_R_ci_lo"], "dp_hi": dp["S_R_ci_hi"],
                }
                drug_rows.append(rec); cut_eval_rows.append(rec)
                if c_cut == 25:
                    c25_state_rows.append(rec)

            if c_cut == 25:
                g = pd.DataFrame(drug_rows)
                yt = g["true_S_R"].to_numpy(dtype=float)
                c25_drug_rows.append({
                    "brand": brand, "n_states_eval": len(g), "mean_true_S_R": round(float(np.mean(yt)), 2),
                    "rmse_b0_pub": round(float(np.sqrt(np.mean((g["b0_pub_only"] - yt) ** 2))), 2),
                    "rmse_cand_share": round(float(np.sqrt(np.mean((g["b_cand_share"] - yt) ** 2))), 2),
                    "rmse_pub_share": round(float(np.sqrt(np.mean((g["b_pub_share"] - yt) ** 2))), 2),
                    "rmse_b1_zi": round(float(np.sqrt(np.mean((g["b1_zi_nb"] - yt) ** 2))), 2),
                    "rmse_b2_uncon": round(float(np.sqrt(np.mean((g["b2_uncon_lc_nb"] - yt) ** 2))), 2),
                    "rmse_b2z_zinb": round(float(np.sqrt(np.mean((g["b2z_uncon_lc_zinb"] - yt) ** 2))), 2),
                    "rmse_b3_raking": round(float(np.sqrt(np.mean((g["b3_raking_mean"] - yt) ** 2))), 2),
                    "rmse_b3z_zinb_raking": round(float(np.sqrt(np.mean((g["b3z_zinb_raking_mean"] - yt) ** 2))), 2),
                    "rmse_b4_bounds_mid": round(float(np.sqrt(np.mean((g["b4_bounds_mid"] - yt) ** 2))), 2),
                    "rmse_dp": round(float(np.sqrt(np.mean((g["dp_mean"] - yt) ** 2))), 2),
                    "cov95_b4_bounds": round(100.0 * float(np.mean((yt >= g["b4_lo"]) & (yt <= g["b4_hi"]))), 1),
                    "cov95_b3_raking": round(100.0 * float(np.mean((yt >= g["b3_raking_lo"]) & (yt <= g["b3_raking_hi"]))), 1),
                    "cov95_dp": round(100.0 * float(np.mean((yt >= g["dp_lo"]) & (yt <= g["dp_hi"]))), 1),
                    "winkler_b3_raking": round(float(np.mean(winkler_score(yt, g["b3_raking_lo"].to_numpy(), g["b3_raking_hi"].to_numpy()))), 2),
                    "winkler_dp": round(float(np.mean(winkler_score(yt, g["dp_lo"].to_numpy(), g["dp_hi"].to_numpy()))), 2),
                    "width_b4_bounds": round(float(np.mean(g["b4_hi"] - g["b4_lo"])), 2),
                    "width_dp": round(float(np.mean(g["dp_hi"] - g["dp_lo"])), 2),
                })

        gc = pd.DataFrame(cut_eval_rows)
        yt = gc["true_S_R"].to_numpy(dtype=float)
        dp_err2 = (gc["dp_mean"].to_numpy() - yt) ** 2
        rk_err2 = (gc["b3_raking_mean"].to_numpy() - yt) ** 2
        dp_w = winkler_score(yt, gc["dp_lo"].to_numpy(), gc["dp_hi"].to_numpy())
        rk_w = winkler_score(yt, gc["b3_raking_lo"].to_numpy(), gc["b3_raking_hi"].to_numpy())
        rng_b = np.random.default_rng(777 + c_cut)
        n_c = len(gc)
        d_rmse, d_wink = [], []
        for _ in range(500):
            idx = rng_b.integers(0, n_c, size=n_c)
            d_rmse.append(math.sqrt(float(np.mean(dp_err2[idx]))) - math.sqrt(float(np.mean(rk_err2[idx]))))
            d_wink.append(float(np.mean(dp_w[idx] - rk_w[idx])))

        multicutoff_rows.append({
            "cutoff": c_cut, "n_state_drug_cells": n_c,
            "rmse_b0_pub": round(float(np.sqrt(np.mean((gc["b0_pub_only"] - yt) ** 2))), 4),
            "rmse_cand_share": round(float(np.sqrt(np.mean((gc["b_cand_share"] - yt) ** 2))), 4),
            "rmse_pub_share": round(float(np.sqrt(np.mean((gc["b_pub_share"] - yt) ** 2))), 4),
            "rmse_b2_uncon_lc": round(float(np.sqrt(np.mean((gc["b2_uncon_lc_nb"] - yt) ** 2))), 4),
            "rmse_b2z_uncon_zinb": round(float(np.sqrt(np.mean((gc["b2z_uncon_lc_zinb"] - yt) ** 2))), 4),
            "rmse_b3_raking": round(float(np.sqrt(np.mean(rk_err2))), 4),
            "rmse_b3z_zinb_raking": round(float(np.sqrt(np.mean((gc["b3z_zinb_raking_mean"] - yt) ** 2))), 4),
            "rmse_dp": round(float(np.sqrt(np.mean(dp_err2))), 4),
            "dp_minus_rk_rmse": round(float(np.sqrt(np.mean(dp_err2)) - np.sqrt(np.mean(rk_err2))), 4),
            "dp_minus_rk_rmse_ci95_lo": round(float(np.percentile(d_rmse, 2.5)), 4),
            "dp_minus_rk_rmse_ci95_hi": round(float(np.percentile(d_rmse, 97.5)), 4),
            "cov95_b4_bounds": round(100.0 * float(np.mean((yt >= gc["b4_lo"]) & (yt <= gc["b4_hi"]))), 2),
            "cov95_b3_raking": round(100.0 * float(np.mean((yt >= gc["b3_raking_lo"]) & (yt <= gc["b3_raking_hi"]))), 2),
            "cov95_dp": round(100.0 * float(np.mean((yt >= gc["dp_lo"]) & (yt <= gc["dp_hi"]))), 2),
            "winkler_b3_raking": round(float(np.mean(rk_w)), 4), "winkler_dp": round(float(np.mean(dp_w)), 4),
            "dp_minus_rk_winkler": round(float(np.mean(dp_w - rk_w)), 4),
            "dp_minus_rk_winkler_ci95_lo": round(float(np.percentile(d_wink, 2.5)), 4),
            "dp_minus_rk_winkler_ci95_hi": round(float(np.percentile(d_wink, 97.5)), 4),
        })

    pd.DataFrame(c25_drug_rows).to_csv(RESULTS_DIR / "exp3_artificial_masking_c25.csv", index=False)
    pd.DataFrame(c25_state_rows).to_csv(RESULTS_DIR / "exp3_artificial_masking_detail.csv", index=False)
    df_mc = pd.DataFrame(multicutoff_rows)
    df_mc.to_csv(RESULTS_DIR / "exp3_multicutoff_summary.csv", index=False)

    bench_rows = []
    rng_bm = np.random.default_rng(42)
    for label, n_R, n_U, M_s, S_s in [
        ("Small state (n=40, M=12, S=45)", 8, 32, 12, 45),
        ("Medium state (n=250, M=65, S=240)", 35, 215, 65, 240),
        ("Large state (n=1200, M=220, S=850)", 110, 1090, 220, 850),
    ]:
        w_bm = compute_censored_pmf_matrix(rng_bm.lognormal(mean=0.2, sigma=0.8, size=n_R + n_U), r=0.5, U=10)
        is_r_bm = np.array([True] * n_R + [False] * n_U)
        for mname, fn in [
            ("Sharp Bounds (Closed-Form)", lambda: compute_sharp_disclosure_bounds(S_s, M_s, n_R, n_U, U=10)),
            ("Capped Raking (2D Tilt)", lambda: capped_raking_baseline(w_bm, is_r_bm, S_s=S_s, M_s=M_s, U=10)),
            ("Exact 2D-DP (Tilted 2D-FFT)", lambda: exact_2d_dp_constrained_posterior(w_bm, is_r_bm, S_s=S_s, M_s=M_s, U=10)),
        ]:
            tracemalloc.start()
            t0 = time.perf_counter()
            n_reps = 10 if "2D-DP" in mname else 30
            for _ in range(n_reps):
                fn()
            dt_ms = 1000.0 * (time.perf_counter() - t0) / n_reps
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            bench_rows.append({"state_size": label, "method": mname, "mean_runtime_ms": round(dt_ms, 3), "peak_memory_kb": round(peak_bytes / 1024.0, 1)})
    df_bm = pd.DataFrame(bench_rows)
    df_bm.to_csv(RESULTS_DIR / "exp3_runtime_memory_benchmark.csv", index=False)
    print(df_mc[["cutoff", "n_state_drug_cells", "rmse_b0_pub", "rmse_b3_raking", "rmse_dp", "dp_minus_rk_rmse", "cov95_b3_raking", "cov95_dp", "winkler_b3_raking", "winkler_dp"]].to_string(index=False), flush=True)
    print(df_bm.to_string(index=False), flush=True)


# ---------------------------------------------------------------------------
# EXPERIMENT 4 WORKER (per regime, parallelized across 4 CPU cores)
# ---------------------------------------------------------------------------
def _simulate_one_mc_dataset(rng: np.random.Generator, regime: str, n_states: int = 30):
    records, state_true_rr = [], {}
    for s in range(n_states):
        if regime == "R3_small_stratum_boundary":
            n_R, n_U = int(rng.integers(2, 6)), int(rng.integers(12, 26))
        else:
            n_R, n_U = int(rng.integers(6, 16)), int(rng.integers(35, 70))

        if regime == "R2_true_rural_shortfall":
            is_sc = s < int(0.40 * n_states)
            is_sm, rr_s = is_sc, (0.50 if is_sc else 1.00)
        elif regime == "R5_rural_unobserved_confounding":
            is_sc, is_sm, rr_s = False, True, 1.00
        else:
            is_sc, is_sm, rr_s = False, False, 1.00
        state_true_rr[s] = (rr_s, is_sc, is_sm)

        if regime == "R1b_empirical_cms_ratio_null":
            N_R = rng.lognormal(mean=math.log(73.0), sigma=0.45, size=n_R)
            N_U = rng.lognormal(mean=math.log(90.0), sigma=0.50, size=n_U)
        elif regime == "R1c_hidden_inclusive_ratio_null":
            # Calibrated to 2024 CMS hidden-inclusive all-active raked ratio (1.11x -> 90 / 1.106 = 81.4)
            N_R = rng.lognormal(mean=math.log(81.4), sigma=0.45, size=n_R)
            N_U = rng.lognormal(mean=math.log(90.0), sigma=0.50, size=n_U)
        else:
            N_R = rng.lognormal(mean=math.log(28.0), sigma=0.45, size=n_R)
            N_U = rng.lognormal(mean=math.log(90.0), sigma=0.50, size=n_U)

        N_all = np.concatenate([N_R, N_U])
        is_r = np.array([1] * n_R + [0] * n_U, dtype=float)
        x_cov = rng.normal(0.0, 1.0, size=n_R + n_U)
        mu_i = N_all * 0.14 * np.exp(0.35 * x_cov) * np.where(is_r == 1, rr_s, 1.0)

        if regime == "R4_clustered_refills_zinb":
            active = rng.uniform(size=len(mu_i)) > 0.35
            n_pts = rng.poisson(np.maximum(mu_i / 3.0, 1e-4))
            refills = np.array([int(np.sum(rng.geometric(p=0.33, size=k))) if k > 0 else 0 for k in n_pts])
            y_true = np.where(active, refills, 0)
        elif regime == "R5_rural_unobserved_confounding":
            active = rng.uniform(size=len(mu_i)) > np.where(is_r == 1, 0.55, 0.15)
            y_true = np.where(active, rng.poisson(rng.gamma(shape=1.2, scale=mu_i / 1.2)), 0)
        else:
            y_true = rng.poisson(rng.gamma(shape=1.2, scale=mu_i / 1.2))

        for i in range(n_R + n_U):
            records.append((s, int(is_r[i]), float(N_all[i]), float(x_cov[i]), int(y_true[i])))
    return pd.DataFrame(records, columns=["state", "is_rural", "N", "x_cov", "y_true"]), state_true_rr


def _gamma_poisson_shortfall_prob(tot_R: float, tot_U: float, M0_R: float, M0_U: float, phi_R: float, phi_U: float, c0: float = 0.5) -> float:
    aR = c0 + max(tot_R, 0.0) / phi_R
    bR = c0 + M0_R / phi_R
    aU = c0 + max(tot_U, 0.0) / phi_U
    bU = c0 + M0_U / phi_U
    return float(f_dist.cdf(0.80 * ((bR / aR) / (bU / aU)), 2.0 * aR, 2.0 * aU))


def _exp4_regime_worker(args):
    reg_idx, reg, n_seeds = args
    t_r = time.time()
    ks = np.arange(11, dtype=float)
    pub_bias_rr, cc_bias_rr = [], []
    zi_rmse, lc_rmse, rk_rmse, dp_rmse, zinb_rk_rmse = [], [], [], [], []
    b4_cov, rk_cov, dp_cov, rk_wink, dp_wink, b4_width, dp_width = [], [], [], [], [], [], []

    fac_keys = [
        ("Complete_Unsuppressed", "Raw_lt_080"), ("Complete_Unsuppressed", "Bayesian_lFDR_q10"),
        ("Published_Only", "Raw_lt_080"), ("Published_Only", "Bayesian_lFDR_q10"),
        ("Capped_Raking", "Raw_lt_080"), ("Capped_Raking", "Bayesian_lFDR_q10"),
        ("Exact_2D_DP", "Raw_lt_080"), ("Exact_2D_DP", "Bayesian_lFDR_q10"),
        ("Exact_2D_DP_Abstention", "Bayesian_lFDR_with_Bound_Gate"),
    ]
    fac_far = {k: [] for k in fac_keys}
    fac_fdp_cond = {k: [] for k in fac_keys}
    fac_pow_cond = {k: [] for k in fac_keys}
    fac_fdp_marg = {k: [] for k in fac_keys}
    fac_pow_marg = {k: [] for k in fac_keys}
    fac_abstain_pct = []
    r2_aucs = {s: [] for s in ["Complete_Unsuppressed", "Published_Only", "Capped_Raking", "Exact_2D_DP"]}
    r2_m10 = {s: [] for s in ["Complete_Unsuppressed", "Published_Only", "Capped_Raking", "Exact_2D_DP"]}
    seed_rows = []
    use_zinb = reg in ("R4_clustered_refills_zinb", "R5_rural_unobserved_confounding")

    for seed in range(n_seeds):
        rng = np.random.default_rng(10000 + seed * 31 + reg_idx * 7)
        df, st_truth = _simulate_one_mc_dataset(rng, reg, n_states=30)
        y_true = df["y_true"].to_numpy(dtype=int)
        cens = y_true < 11
        y_obs = np.where(cens, 0.0, y_true.astype(float))
        X = np.column_stack([np.ones(len(df)), df["is_rural"].to_numpy(dtype=float), df["x_cov"].to_numpy(dtype=float)])
        off = np.log(df["N"].to_numpy(dtype=float))

        m_lc = LeftCensoredNBGLM(U=10, mode="left_censored", ridge=1e-4).fit(X, y_obs, cens, off)
        m_zi = LeftCensoredNBGLM(U=10, mode="zero_imputed", ridge=1e-4).fit(X, y_obs, cens, off)
        w_lc = compute_censored_pmf_matrix(m_lc.predict_mu(X, off), m_lc.r_, U=10)
        w_zi = compute_censored_pmf_matrix(m_zi.predict_mu(X, off), m_zi.r_, U=10)
        w_zb = LeftCensoredZINBGLM(U=10, ridge_beta=1e-3, ridge_gamma=1e-1).fit(X, y_obs, cens, off, nb_warm=m_lc).predict_censored_pmf(X, off, U=10) if use_zinb else None

        is_r_all = df["is_rural"].to_numpy() == 1
        N_all = df["N"].to_numpy()
        true_rr_nat = (np.sum(y_true[is_r_all]) / np.sum(N_all[is_r_all])) / max(np.sum(y_true[~is_r_all]) / np.sum(N_all[~is_r_all]), 1e-12)
        pub_rr_nat = (np.sum(y_obs[is_r_all]) / np.sum(N_all[is_r_all])) / max(np.sum(y_obs[~is_r_all]) / np.sum(N_all[~is_r_all]), 1e-12)
        pub_bias_rr.append(float(pub_rr_nat - true_rr_nat))

        obs_r, obs_u = is_r_all & (~cens), (~is_r_all) & (~cens)
        if np.any(obs_r) and np.any(obs_u):
            cc_rr = (np.sum(y_obs[obs_r]) / np.sum(N_all[obs_r])) / max(np.sum(y_obs[obs_u]) / np.sum(N_all[obs_u]), 1e-12)
            cc_bias_rr.append(float(cc_rr - true_rr_nat))

        st_true_SR, st_zi_SR, st_lc_SR, st_rk_SR, st_dp_SR, st_zbrk_SR = [], [], [], [], [], []
        st_b4_in, st_rk_in, st_dp_in, st_rk_w, st_dp_w, st_b4_wid, st_dp_wid = [], [], [], [], [], [], []
        tf_cond_l, tf_marg_l, bound_decisive_l = [], [], []
        raw_flags = {s: [] for s in ["Complete_Unsuppressed", "Published_Only", "Capped_Raking", "Exact_2D_DP"]}
        post_probs = {s: [] for s in ["Complete_Unsuppressed", "Published_Only", "Capped_Raking", "Exact_2D_DP"]}

        for s, g in df.groupby("state"):
            idx = g.index.to_numpy()
            y_s, c_s, r_s, N_s = y_true[idx], cens[idx], is_r_all[idx], N_all[idx]
            obs_R_c, obs_U_c = int(np.sum(y_s[r_s & (~c_s)])), int(np.sum(y_s[(~r_s) & (~c_s)]))
            true_R_tot, true_U_tot = int(np.sum(y_s[r_s])), int(np.sum(y_s[~r_s]))
            N_R_tot, N_U_tot = float(np.sum(N_s[r_s])), float(np.sum(N_s[~r_s]))

            y_c, r_c = y_s[c_s], r_s[c_s]
            S_s, M_s, true_SR = int(np.sum(y_c)), int(np.sum(y_c > 0)), int(np.sum(y_c[r_c]))
            n_R_c, n_U_c = int(np.sum(r_c)), int(np.sum(~r_c))
            if n_R_c == 0 or n_U_c == 0 or M_s == 0:
                continue
            b = compute_sharp_disclosure_bounds(S_s, M_s, n_R_c, n_U_c, U=10)
            if not b["feasible"]:
                continue

            w_st_lc, w_st_zi = w_lc[idx][c_s], w_zi[idx][c_s]
            rk = capped_raking_baseline(w_st_lc, r_c, S_s=S_s, M_s=M_s, U=10)
            dp = exact_2d_dp_constrained_posterior(w_st_lc, r_c, S_s=S_s, M_s=M_s, U=10)

            st_true_SR.append(true_SR); st_zi_SR.append(float(np.sum(w_st_zi[r_c] @ ks)))
            st_lc_SR.append(float(np.sum(w_st_lc[r_c] @ ks)))
            st_rk_SR.append(rk["S_R_mean"]); st_dp_SR.append(dp["S_R_mean"])
            if use_zinb:
                st_zbrk_SR.append(capped_raking_baseline(w_zb[idx][c_s], r_c, S_s=S_s, M_s=M_s, U=10)["S_R_mean"])

            st_b4_in.append(int(b["S_R_min"] <= true_SR <= b["S_R_max"]))
            st_rk_in.append(int(rk["S_R_ci_lo"] <= true_SR <= rk["S_R_ci_hi"]))
            st_dp_in.append(int(dp["S_R_ci_lo"] <= true_SR <= dp["S_R_ci_hi"]))
            st_rk_w.append(float(winkler_score(np.array([true_SR]), np.array([rk["S_R_ci_lo"]]), np.array([rk["S_R_ci_hi"]]))[0]))
            st_dp_w.append(float(winkler_score(np.array([true_SR]), np.array([dp["S_R_ci_lo"]]), np.array([dp["S_R_ci_hi"]]))[0]))
            st_b4_wid.append(float(b["S_R_max"] - b["S_R_min"])); st_dp_wid.append(float(dp["S_R_ci_hi"] - dp["S_R_ci_lo"]))

            X_ref = X[idx].copy(); X_ref[:, 1] = 0.0
            mu_ref_s = m_lc.predict_mu(X_ref, off[idx])
            r_hat = float(m_lc.r_)
            M0_R, V0_R = float(np.sum(mu_ref_s[r_s])), float(np.sum((mu_ref_s[r_s] ** 2) / r_hat))
            M0_U, V0_U = float(np.sum(mu_ref_s[~r_s])), float(np.sum((mu_ref_s[~r_s] ** 2) / r_hat))
            phi_R, phi_U = 1.0 + V0_R / max(M0_R, 1e-9), 1.0 + V0_U / max(M0_U, 1e-9)

            raw_flags["Complete_Unsuppressed"].append(((true_R_tot / N_R_tot) / max(true_U_tot / N_U_tot, 1e-9)) < 0.80)
            post_probs["Complete_Unsuppressed"].append(_gamma_poisson_shortfall_prob(true_R_tot, true_U_tot, M0_R, M0_U, phi_R, phi_U))
            raw_flags["Published_Only"].append(((obs_R_c / N_R_tot) / max(obs_U_c / N_U_tot, 1e-9)) < 0.80)
            post_probs["Published_Only"].append(_gamma_poisson_shortfall_prob(obs_R_c, obs_U_c, M0_R, M0_U, phi_R, phi_U))
            rk_R, rk_U = obs_R_c + rk["S_R_mean"], obs_U_c + (S_s - rk["S_R_mean"])
            raw_flags["Capped_Raking"].append(((rk_R / N_R_tot) / max(rk_U / N_U_tot, 1e-9)) < 0.80)
            post_probs["Capped_Raking"].append(_gamma_poisson_shortfall_prob(rk_R, rk_U, M0_R, M0_U, phi_R, phi_U))
            dp_R, dp_U = obs_R_c + dp["S_R_mean"], obs_U_c + (S_s - dp["S_R_mean"])
            raw_flags["Exact_2D_DP"].append(((dp_R / N_R_tot) / max(dp_U / N_U_tot, 1e-9)) < 0.80)

            S_R_vals, S_R_probs = dp["S_R_vals"], dp["S_R_probs"]
            aR, bR = 0.5 + (obs_R_c + S_R_vals) / phi_R, 0.5 + M0_R / phi_R
            aU, bU = 0.5 + (obs_U_c + (S_s - S_R_vals)) / phi_U, 0.5 + M0_U / phi_U
            post_probs["Exact_2D_DP"].append(float(np.sum(S_R_probs * f_dist.cdf(0.80 * ((bR / aR) / (bU / aU)), 2.0 * aR, 2.0 * aU))))

            rr_b_hi = ((obs_R_c + b["S_R_max"]) / N_R_tot) / max((obs_U_c + S_s - b["S_R_max"]) / N_U_tot, 1e-9)
            rr_b_lo = ((obs_R_c + b["S_R_min"]) / N_R_tot) / max((obs_U_c + S_s - b["S_R_min"]) / N_U_tot, 1e-9)
            bound_decisive_l.append(bool(rr_b_hi < 0.80 or rr_b_lo >= 0.80))
            tf_cond_l.append(bool(st_truth[s][1])); tf_marg_l.append(bool(st_truth[s][2]))

        yt_a = np.array(st_true_SR, dtype=float)
        zi_rmse.append(float(np.sqrt(np.mean((np.array(st_zi_SR) - yt_a) ** 2))))
        lc_rmse.append(float(np.sqrt(np.mean((np.array(st_lc_SR) - yt_a) ** 2))))
        rk_rmse.append(float(np.sqrt(np.mean((np.array(st_rk_SR) - yt_a) ** 2))))
        dp_rmse.append(float(np.sqrt(np.mean((np.array(st_dp_SR) - yt_a) ** 2))))
        if use_zinb:
            zinb_rk_rmse.append(float(np.sqrt(np.mean((np.array(st_zbrk_SR) - yt_a) ** 2))))
        b4_cov.append(100.0 * float(np.mean(st_b4_in))); rk_cov.append(100.0 * float(np.mean(st_rk_in))); dp_cov.append(100.0 * float(np.mean(st_dp_in)))
        rk_wink.append(float(np.mean(st_rk_w))); dp_wink.append(float(np.mean(st_dp_w)))
        b4_width.append(float(np.mean(st_b4_wid))); dp_width.append(float(np.mean(st_dp_wid)))

        tf_c, tf_m, dec_a = np.array(tf_cond_l, dtype=bool), np.array(tf_marg_l, dtype=bool), np.array(bound_decisive_l, dtype=bool)
        fac_abstain_pct.append(100.0 * float(np.mean(~dec_a)))

        for src in ["Complete_Unsuppressed", "Published_Only", "Capped_Raking", "Exact_2D_DP"]:
            rf, pp = np.array(raw_flags[src], dtype=bool), np.array(post_probs[src], dtype=float)
            bf = bayesian_local_fdr_select(pp, q_target=0.10)["selected"]
            if reg == "R2_true_rural_shortfall":
                r2_aucs[src].append(roc_auc_binary(tf_c, pp))
                r2_m10[src].append(matched_fpr_power(tf_c, pp, target_fpr=0.10))
            for rname, flg in [("Raw_lt_080", rf), ("Bayesian_lFDR_q10", bf)]:
                key = (src, rname)
                if np.any(~tf_c):
                    fac_far[key].append(100.0 * float(np.mean(flg[~tf_c])))
                fac_fdp_cond[key].append(100.0 * (float(np.sum(flg & (~tf_c))) / float(np.sum(flg))) if np.any(flg) else 0.0)
                if np.any(tf_c):
                    fac_pow_cond[key].append(100.0 * float(np.mean(flg[tf_c])))
                fac_fdp_marg[key].append(100.0 * (float(np.sum(flg & (~tf_m))) / float(np.sum(flg))) if np.any(flg) else 0.0)
                if np.any(tf_m):
                    fac_pow_marg[key].append(100.0 * float(np.mean(flg[tf_m])))

        bf_abs = bayesian_local_fdr_select(np.array(post_probs["Exact_2D_DP"]), q_target=0.10, eligible_mask=dec_a)["selected"]
        k_abs = ("Exact_2D_DP_Abstention", "Bayesian_lFDR_with_Bound_Gate")
        if np.any(~tf_c):
            fac_far[k_abs].append(100.0 * float(np.mean(bf_abs[~tf_c])))
        fac_fdp_cond[k_abs].append(100.0 * (float(np.sum(bf_abs & (~tf_c))) / float(np.sum(bf_abs))) if np.any(bf_abs) else 0.0)
        if np.any(tf_c):
            fac_pow_cond[k_abs].append(100.0 * float(np.mean(bf_abs[tf_c])))
        fac_fdp_marg[k_abs].append(100.0 * (float(np.sum(bf_abs & (~tf_m))) / float(np.sum(bf_abs))) if np.any(bf_abs) else 0.0)
        if np.any(tf_m):
            fac_pow_marg[k_abs].append(100.0 * float(np.mean(bf_abs[tf_m])))

        seed_rows.append({"regime": reg, "seed": seed, "rk_rmse": rk_rmse[-1], "dp_rmse": dp_rmse[-1],
                          "rk_cov": rk_cov[-1], "dp_cov": dp_cov[-1], "b4_cov": b4_cov[-1],
                          "rk_winkler": rk_wink[-1], "dp_winkler": dp_wink[-1]})

    def _ci95(vals):
        if not vals:
            return (np.nan, np.nan)
        a = np.asarray(vals, dtype=float)
        se = float(np.std(a, ddof=1) / math.sqrt(len(a))) if len(a) > 1 else 0.0
        m = float(np.mean(a))
        return (round(max(0.0, m - 1.96 * se), 1), round(min(100.0, m + 1.96 * se), 1))

    # Paired 500-rep bootstrap 95% CI across the 50 seeds for (Winkler_DP - Winkler_RK)
    dw_seeds = np.asarray(dp_wink, dtype=float) - np.asarray(rk_wink, dtype=float)
    rng_dw = np.random.default_rng(8800 + reg_idx * 13)
    dw_boot = [float(np.mean(dw_seeds[rng_dw.integers(0, len(dw_seeds), size=len(dw_seeds))])) for _ in range(500)]
    dw_ci_lo, dw_ci_hi = float(np.percentile(dw_boot, 2.5)), float(np.percentile(dw_boot, 97.5))

    sum_row = {
        "regime": reg, "n_seeds": n_seeds,
        "pub_only_rr_bias": round(float(np.mean(pub_bias_rr)), 3),
        "cc_rr_bias": round(float(np.mean(cc_bias_rr)), 3) if cc_bias_rr else np.nan,
        "rmse_b1_zi": round(float(np.mean(zi_rmse)), 2), "rmse_b2_uncon_lc": round(float(np.mean(lc_rmse)), 2),
        "rmse_b3_raking": round(float(np.mean(rk_rmse)), 2), "rmse_dp": round(float(np.mean(dp_rmse)), 2),
        "rmse_zinb_raking": round(float(np.mean(zinb_rk_rmse)), 2) if zinb_rk_rmse else np.nan,
        "cov95_b4_sharp_bounds": round(float(np.mean(b4_cov)), 2), "cov95_b3_raking": round(float(np.mean(rk_cov)), 2),
        "cov95_dp": round(float(np.mean(dp_cov)), 2), "winkler_b3_raking": round(float(np.mean(rk_wink)), 2),
        "winkler_dp": round(float(np.mean(dp_wink)), 2),
        "dp_minus_rk_winkler": round(float(np.mean(dw_seeds)), 2),
        "dp_minus_rk_winkler_ci95_lo": round(dw_ci_lo, 2),
        "dp_minus_rk_winkler_ci95_hi": round(dw_ci_hi, 2),
        "width_b4_bounds": round(float(np.mean(b4_width)), 2),
        "width_dp": round(float(np.mean(dp_width)), 2),
        "pub_raw_far_pct": round(float(np.mean(fac_far[("Published_Only", "Raw_lt_080")])), 1),
        "complete_raw_far_pct": round(float(np.mean(fac_far[("Complete_Unsuppressed", "Raw_lt_080")])), 1),
        "raking_raw_far_pct": round(float(np.mean(fac_far[("Capped_Raking", "Raw_lt_080")])), 1),
        "dp_lfdr_far_pct": round(float(np.mean(fac_far[("Exact_2D_DP", "Bayesian_lFDR_q10")])), 1),
        "dp_lfdr_fdp_cond_pct": round(float(np.mean(fac_fdp_cond[("Exact_2D_DP", "Bayesian_lFDR_q10")])), 1),
        "dp_lfdr_fdp_marg_pct": round(float(np.mean(fac_fdp_marg[("Exact_2D_DP", "Bayesian_lFDR_q10")])), 1),
        "dp_lfdr_power_cond_pct": round(float(np.mean(fac_pow_cond[("Exact_2D_DP", "Bayesian_lFDR_q10")])), 1) if fac_pow_cond[("Exact_2D_DP", "Bayesian_lFDR_q10")] else np.nan,
        "dp_lfdr_power_marg_pct": round(float(np.mean(fac_pow_marg[("Exact_2D_DP", "Bayesian_lFDR_q10")])), 1) if fac_pow_marg[("Exact_2D_DP", "Bayesian_lFDR_q10")] else np.nan,
        "abstain_rate_pct": round(float(np.mean(fac_abstain_pct)), 1),
    }

    fac_rows = []
    for src, rule in fac_keys:
        key = (src, rule)
        far_lo, far_hi = _ci95(fac_far[key])
        fdp_c_lo, fdp_c_hi = _ci95(fac_fdp_cond[key])
        fac_rows.append({
            "regime": reg, "data_estimator": src, "decision_rule": rule,
            "null_far_pct": round(float(np.mean(fac_far[key])), 1) if fac_far[key] else np.nan,
            "null_far_ci95_lo": far_lo, "null_far_ci95_hi": far_hi,
            "fdp_cond_pct": round(float(np.mean(fac_fdp_cond[key])), 1),
            "fdp_cond_ci95_lo": fdp_c_lo, "fdp_cond_ci95_hi": fdp_c_hi,
            "power_cond_pct": round(float(np.mean(fac_pow_cond[key])), 1) if fac_pow_cond[key] else np.nan,
            "fdp_marg_pct": round(float(np.mean(fac_fdp_marg[key])), 1),
            "power_marg_pct": round(float(np.mean(fac_pow_marg[key])), 1) if fac_pow_marg[key] else np.nan,
            "r2_roc_auc": round(float(np.mean(r2_aucs[src])), 3) if (reg == "R2_true_rural_shortfall" and src in r2_aucs) else np.nan,
            "r2_power_at_10pct_fpr": round(float(np.mean(r2_m10[src])), 1) if (reg == "R2_true_rural_shortfall" and src in r2_m10) else np.nan,
        })
    print(f"  Exp4 {reg} done in {time.time()-t_r:.1f}s | DP-RK Winkler={sum_row['dp_minus_rk_winkler']:+.2f} [{dw_ci_lo:+.2f}, {dw_ci_hi:+.2f}]", flush=True)
    return reg_idx, sum_row, fac_rows, seed_rows


def run_experiment_4(n_seeds: int = 50) -> None:
    print(f"\n=== Running Experiment 4 ({N_WORKERS} cores): 7-Regime Monte Carlo + 2x4 Factorial ===", flush=True)
    # Fixed per-regime seed IDs so adding R1c preserves bit-for-bit reproducibility of R1, R1b, R2, R3, R4, R5
    regimes_with_seed_id = [
        ("R1_phantom_desert_null", 0),
        ("R1b_empirical_cms_ratio_null", 1),
        ("R1c_hidden_inclusive_ratio_null", 6),
        ("R2_true_rural_shortfall", 2),
        ("R3_small_stratum_boundary", 3),
        ("R4_clustered_refills_zinb", 4),
        ("R5_rural_unobserved_confounding", 5),
    ]
    display_order = {reg: pos for pos, (reg, _) in enumerate(regimes_with_seed_id)}
    tasks = [(sid, reg, n_seeds) for reg, sid in regimes_with_seed_id]
    with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
        res_list = list(ex.map(_exp4_regime_worker, tasks))
    res_list.sort(key=lambda t: display_order[t[1]["regime"]])

    df_e4 = pd.DataFrame([r[1] for r in res_list])
    df_fac = pd.DataFrame([f for r in res_list for f in r[2]])
    df_seeds = pd.DataFrame([s for r in res_list for s in r[3]])
    df_e4.to_csv(RESULTS_DIR / "exp4_montecarlo_regimes.csv", index=False)
    df_fac.to_csv(RESULTS_DIR / "exp4_factorial_decision_rules.csv", index=False)
    df_seeds.to_csv(RESULTS_DIR / "exp4_montecarlo_seeds.csv", index=False)
    print(df_e4[["regime", "pub_only_rr_bias", "rmse_b3_raking", "rmse_dp", "winkler_b3_raking", "winkler_dp", "dp_minus_rk_winkler", "dp_minus_rk_winkler_ci95_lo", "dp_minus_rk_winkler_ci95_hi"]].to_string(index=False), flush=True)


def write_sha256_manifest() -> None:
    manifest = {}
    for fp in sorted(RESULTS_DIR.glob("*")):
        if fp.is_file() and fp.name not in ("results_sha256_manifest.json", "gdrive_upload_manifest.json"):
            manifest[fp.name] = {"sha256": hashlib.sha256(fp.read_bytes()).hexdigest(), "bytes": fp.stat().st_size}
    with open(RESULTS_DIR / "results_sha256_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nWrote SHA-256 manifest covering {len(manifest)} result files.", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp", default="all", choices=["all", "1", "2", "3", "4", "mask"])
    args = parser.parse_args()
    t0 = time.time()

    working_ledger_path = DATA_DIR / "internal_working_ledger_2022_2024.parquet"
    df_state = pd.read_parquet(working_ledger_path) if working_ledger_path.exists() else pd.read_csv(RESULTS_DIR / "ledger_state_2022_2024.csv")
    df_prov = pd.read_parquet(DATA_DIR / "local_pseudonymized_providers_2022_2024.parquet")
    df_clms = pd.read_parquet(DATA_DIR / "local_pseudonymized_claims_2022_2024.parquet")

    if args.exp in ("all", "1"):
        run_experiment_1(df_state, df_prov, df_clms, n_boot_s1=200)
    if args.exp in ("all", "2"):
        run_experiment_2(df_state, df_prov, df_clms)
        apply_master_cross_file_disclosure_mask(df_state)
    if args.exp in ("all", "3"):
        run_experiment_3(df_prov, df_clms)
    if args.exp in ("all", "4"):
        run_experiment_4(n_seeds=50)
    if args.exp == "mask":
        apply_master_cross_file_disclosure_mask(df_state)
    write_sha256_manifest()
    print(f"\nEXPERIMENTS ({args.exp}) COMPLETE in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
