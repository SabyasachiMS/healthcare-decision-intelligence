"""Parallel 4-core runner for Experiment 2 (Prevalence Drift vs. Sign-Flip vs. Real Temporal Leakage, 10 seeds)."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, StratifiedKFold

sys.path.insert(0, os.path.dirname(__file__))
import experiments as ex
from hdi.diffusion.dgp import generate_adoption_panel
from hdi.diffusion.evaluation import evaluate_predictions, paired_ci_95
from hdi.diffusion.models import build_model_registry
from hdi.diffusion.preprocessing import ZeroAwarePreprocessor


EXP2_SCENARIOS = [
    # (scenario_name, frailty_sd, drift_slope, regime_shift_q8, strata_list)
    ("declining_no_shift", 0.0, -0.10, False, ["High"]),
    ("declining_no_shift", 0.65, -0.10, False, ["High", "Medium"]),
    ("declining_no_shift", 1.50, -0.10, False, ["High"]),
    ("rising_no_shift", 0.65, +0.22, False, ["High"]),
    ("temporal_regime_shift", 0.65, -0.10, True, ["High"]),
]


def _run_seed(seed: int) -> list[dict]:
    rows = []
    for scen_name, frailty_sd, drift_slope, rshift, strata_list in EXP2_SCENARIOS:
        panel = generate_adoption_panel(
            800,
            10,
            1,
            "logistic",
            frailty_sd=frailty_sd,
            drift_slope=drift_slope,
            regime_shift_q8=rshift,
            seed=seed,
        )
        for stratum in strata_list:
            sub = panel[panel["stratum"] == stratum].reset_index(drop=True)
            X_all = ex._make_design(sub)
            y_all = sub["adopted"].to_numpy(dtype=int)
            q_all = sub["quarter"].to_numpy(dtype=int)
            cids = sub["clinician_id"].to_numpy(dtype=int)
            q8_mask = q_all >= 8
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            gkf = GroupKFold(n_splits=5)

            for m_name in ["Logistic_Hazard", "Random_Forest", "Gradient_Boosting"]:
                oof_rand = np.zeros(len(y_all))
                for tr_i, te_i in skf.split(X_all, y_all):
                    p = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", ex.BINARY_FEATURE_INDICES)
                    m = build_model_registry(seed=seed)[m_name]
                    m.fit(p.fit_transform(X_all[tr_i]), y_all[tr_i])
                    oof_rand[te_i] = m.predict_proba(p.transform(X_all[te_i]))[:, 1]
                thr_rand = 0.15
                m_allq = evaluate_predictions(y_all, oof_rand, f1_threshold=thr_rand)
                m_rand_m = evaluate_predictions(y_all[q8_mask], oof_rand[q8_mask], f1_threshold=thr_rand)

                oof_grp = np.zeros(len(y_all))
                for tr_i, te_i in gkf.split(X_all, y_all, groups=cids):
                    p = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", ex.BINARY_FEATURE_INDICES)
                    m = build_model_registry(seed=seed)[m_name]
                    m.fit(p.fit_transform(X_all[tr_i]), y_all[tr_i])
                    oof_grp[te_i] = m.predict_proba(p.transform(X_all[te_i]))[:, 1]
                thr_grp = 0.15
                m_grp_m = evaluate_predictions(y_all[q8_mask], oof_grp[q8_mask], f1_threshold=thr_grp)

                tr_m = q_all <= 7
                p_h = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", ex.BINARY_FEATURE_INDICES)
                m_h = build_model_registry(seed=seed)[m_name]
                m_h.fit(p_h.fit_transform(X_all[tr_m]), y_all[tr_m])
                sc_h = m_h.predict_proba(p_h.transform(X_all[q8_mask]))[:, 1]
                m_hold = evaluate_predictions(y_all[q8_mask], sc_h, f1_threshold=thr_grp)

                sc_roll = np.zeros(q8_mask.sum())
                q8_indices = np.where(q8_mask)[0]
                for q_eval in [8, 9, 10]:
                    tr_r = q_all < q_eval
                    te_r = q_all == q_eval
                    p_r = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", ex.BINARY_FEATURE_INDICES)
                    m_r = build_model_registry(seed=seed)[m_name]
                    m_r.fit(p_r.fit_transform(X_all[tr_r]), y_all[tr_r])
                    loc_pos = np.isin(q8_indices, np.where(te_r)[0])
                    sc_roll[loc_pos] = m_r.predict_proba(p_r.transform(X_all[te_r]))[:, 1]
                m_roll = evaluate_predictions(y_all[q8_mask], sc_roll, f1_threshold=thr_grp)

                for proto, met, br in [
                    ("Random_5Fold_AllQ", m_allq, float(y_all.mean())),
                    ("Random_5Fold_MatchedQ8_10", m_rand_m, float(y_all[q8_mask].mean())),
                    ("Grouped_5Fold_MatchedQ8_10", m_grp_m, float(y_all[q8_mask].mean())),
                    ("Fixed_Temporal_Holdout_Q8_10", m_hold, float(y_all[q8_mask].mean())),
                    ("Expanding_Rolling_Origin_Q8_10", m_roll, float(y_all[q8_mask].mean())),
                ]:
                    rows.append(
                        {
                            "scenario": scen_name,
                            "frailty_sd": frailty_sd,
                            "seed": seed,
                            "stratum": stratum,
                            "model": m_name,
                            "protocol": proto,
                            "base_rate": br,
                            "roc_auc": met["roc_auc"],
                            "pr_auc": met["pr_auc"],
                            "f1_at_tuned": met["f1_at_tuned"],
                        }
                    )
    return rows


def run_exp2_parallel(results_dir: str, start: int = 200, end: int = 230, append: bool = False) -> pd.DataFrame:
    seeds = list(range(start, end))
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for idx, sub in enumerate(pool.map(_run_seed, seeds), 1):
            all_rows.extend(sub)
            print(f"Exp 2 progress: {idx}/{len(seeds)} seeds done", flush=True)

    raw_path = os.path.join(results_dir, "exp2_prevalence_vs_leakage_raw.csv")
    df_new = pd.DataFrame(all_rows)
    if append and os.path.exists(raw_path):
        df = pd.concat([pd.read_csv(raw_path), df_new], ignore_index=True)
    else:
        df = df_new
    df.to_csv(raw_path, index=False)

    sum_rows = []
    for (scen, fsd, st, m_name), grp in df.groupby(["scenario", "frailty_sd", "stratum", "model"]):
        piv_pr = grp.pivot(index="seed", columns="protocol", values="pr_auc")
        piv_auc = grp.pivot(index="seed", columns="protocol", values="roc_auc")
        piv_br = grp.pivot(index="seed", columns="protocol", values="base_rate")
        for proto in piv_pr.columns:
            pr_m, pr_se, _, _ = paired_ci_95(piv_pr[proto].to_numpy())
            auc_m, auc_se, _, _ = paired_ci_95(piv_auc[proto].to_numpy())
            d_pr, _, d_lo, d_hi = paired_ci_95((piv_pr[proto] - piv_pr["Fixed_Temporal_Holdout_Q8_10"]).to_numpy())
            sum_rows.append(
                {
                    "scenario": scen,
                    "frailty_sd": fsd,
                    "stratum": st,
                    "model": m_name,
                    "protocol": proto,
                    "base_rate_mean": piv_br[proto].mean(),
                    "roc_auc_mean": auc_m,
                    "roc_auc_mcse": auc_se,
                    "pr_auc_mean": pr_m,
                    "pr_auc_mcse": pr_se,
                    "diff_vs_temporal_pr_auc": d_pr,
                    "diff_ci95_lo": d_lo,
                    "diff_ci95_hi": d_hi,
                }
            )
    pd.DataFrame(sum_rows).to_csv(os.path.join(results_dir, "exp2_prevalence_vs_leakage_summary.csv"), index=False)
    print(f"DONE EXP 2 PARALLEL ({df['seed'].nunique()} SEEDS)!", flush=True)
    return df


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=200)
    ap.add_argument("--end", type=int, default=230)
    ap.add_argument("--append", action="store_true")
    args = ap.parse_args()
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    run_exp2_parallel(results_dir, start=args.start, end=args.end, append=args.append)
