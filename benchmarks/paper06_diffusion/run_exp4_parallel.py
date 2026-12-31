"""Parallel 40-seed runner for Experiment 4 (Scarce Early-Adopter Study)."""
from __future__ import annotations

import os
import sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
import experiments as ex
from hdi.diffusion.dgp import generate_adoption_panel
from hdi.diffusion.evaluation import evaluate_predictions, paired_ci_95
from hdi.diffusion.models import build_model_registry
from hdi.diffusion.preprocessing import ZeroAwarePreprocessor


def _run_seed(seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    panel = generate_adoption_panel(n_clinicians_per_stratum=1000, n_quarters=10, lag_months=1, seed=seed)
    tr_pool = panel[(panel["stratum"].isin(["High", "Medium"])) & (panel["quarter"] <= 6)]
    te_df = panel[(panel["stratum"].isin(["High", "Medium"])) & (panel["quarter"] >= 7)]

    pos_idx = tr_pool.index[tr_pool["adopted"] == 1].to_numpy()
    neg_idx = tr_pool.index[tr_pool["adopted"] == 0].to_numpy()
    fixed_neg = rng.choice(neg_idx, size=min(4000, len(neg_idx)), replace=False)

    X_te_raw = ex._make_design(te_df, include_quarter=False)
    y_te = te_df["adopted"].to_numpy(dtype=int)

    rows = []
    for n_pos in [10, 20, 40, 80, 160, 320]:
        if len(pos_idx) < n_pos:
            continue
        sel_pos = rng.choice(pos_idx, size=n_pos, replace=False)
        sub_tr = tr_pool.loc[np.concatenate([sel_pos, fixed_neg])]
        prep = ZeroAwarePreprocessor("positive_iqr", 5.0, "zscore", ex.BINARY_FEATURE_INDICES)
        X_tr = prep.fit_transform(ex._make_design(sub_tr, include_quarter=False))
        y_tr = sub_tr["adopted"].to_numpy(dtype=int)
        X_te = prep.transform(X_te_raw)

        for m_name, model in build_model_registry(seed=seed).items():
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
    return rows


if __name__ == "__main__":
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    seeds = list(range(400, 460))
    all_rows = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for idx, sub in enumerate(pool.map(_run_seed, seeds), 1):
            all_rows.extend(sub)
            if idx % 10 == 0:
                print(f"Exp 4 progress: {idx}/{len(seeds)} seeds done", flush=True)

    df = pd.DataFrame(all_rows)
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
    print("DONE EXP 4 PARALLEL (60 SEEDS)!", flush=True)
