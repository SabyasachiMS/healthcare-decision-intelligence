"""Experiment 5: Real-World Out-of-Time CMS Part D (Exp 5A) and CMS Open Payments Audit (Exp 5B).

Evaluates retrospective calendar-year out-of-time cold-start transfer (2022 features -> 2023-2024
launches) on N = 12,434 Medicare Part D oncologists and audits CMS Open Payments records across
10 oral oncology therapies under binary-outcome-feasible Theorem 2 partial-identification bounds.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.optimize import minimize_scalar
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from hdi.targeting.models import _logit, _newton_prior_shift, _sigmoid, compute_mnar_partial_id_bounds

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT_DEFAULT = Path(__file__).resolve().parent.parent

# 23 pre-launch 2022 provider features (19 provider/anchor features + 4 disjoint 2022 SoC tumor sums)
CMS_FEATURE_COLS = [
    "is_hem_onc",
    "log_tot_clms_2022",
    "log_tot_cst_2022",
    "log_cost_per_claim_2022",
    "brnd_share_2022",
    "brnd_unmasked_2022",
    "fills_per_claim_2022",
    "clms_per_bene_2022",
    "bene_avg_age_2022",
    "bene_risk_score_2022",
    "bene_dual_share_2022",
    "bene_feml_share_2022",
    "state_onc_density",
    "anchor_breadth_2022",
    "anchor_log_clms_2022",
    "anc_egfr_clms",
    "anc_cdk46_clms",
    "anc_parp_clms",
    "anc_arpi_clms",
    "log_soc_hem_2022",
    "log_soc_breast_2022",
    "log_soc_nsclc_2022",
    "log_soc_gi_2022",
]

# Pre-specified clinical tumor/modality descriptors:
# [hematology, thoracic_nsclc, breast, solid_gi_other, kinase_pathway_affinity]
ANALOG_ATTRS = {
    "A1_hem_btk": np.array([1.0, 0.0, 0.0, 0.0, 1.0]),
    "A2_nsclc_kras": np.array([0.0, 1.0, 0.0, 0.2, 0.8]),
    "A3_breast_pi3k": np.array([0.0, 0.0, 1.0, 0.2, 0.9]),
    "A4_solid_her2": np.array([0.0, 0.1, 0.8, 0.4, 0.9]),
}

PRIMARY_TARGET_ATTRS = {
    "T1_hem_btk_launch": np.array([1.0, 0.0, 0.0, 0.0, 1.0]),      # Pirtobrutinib (FDA 2023-01-27)
    "T2_nsclc_kras_launch": np.array([0.0, 1.0, 0.0, 0.2, 0.8]),   # Adagrasib (FDA 2022-12-12)
    "T3_breast_akt_launch": np.array([0.0, 0.0, 1.0, 0.2, 0.9]),   # Capivasertib (FDA 2023-11-16)
    "T4_breast_esr1_launch": np.array([0.0, 0.0, 1.0, 0.2, 0.5]),  # Elacestrant (FDA 2023-01-27)
    "T5_hem_jak_launch": np.array([1.0, 0.0, 0.0, 0.0, 0.6]),      # Momelotinib (FDA 2023-09-15)
    "T6_crc_tki_launch": np.array([0.0, 0.2, 0.1, 1.0, 0.7]),      # Fruquintinib (FDA 2023-11-08)
}

# Small-sample exploratory novel-tumor launches without a close 2022 analog
UNSEEN_TARGET_ATTRS = {
    "T7_desmoid_gsi_launch": np.array([0.0, 0.0, 0.0, 1.0, 0.3]),  # Nirogacestat (FDA 2023-11-27)
    "T8_cca_fgfr_launch": np.array([0.0, 0.1, 0.0, 1.0, 0.8]),     # Futibatinib (FDA 2022-09-30)
}

# Full same-tumor 2022 prescription count (includes 19 SoC drugs + anchor EGFR/CDK4/6 + 2022 analog claims)
FULL_SAME_TUMOR_COLS = {
    "T1_hem_btk_launch": ["soc_hem_2022", "A1_hem_btk_clms"],
    "T2_nsclc_kras_launch": ["soc_nsclc_2022", "anc_egfr_clms", "A2_nsclc_kras_clms"],
    "T3_breast_akt_launch": ["soc_breast_2022", "anc_cdk46_clms", "A3_breast_pi3k_clms", "A4_solid_her2_clms"],
    "T4_breast_esr1_launch": ["soc_breast_2022", "anc_cdk46_clms", "A3_breast_pi3k_clms", "A4_solid_her2_clms"],
    "T5_hem_jak_launch": ["soc_hem_2022", "A1_hem_btk_clms"],
    "T6_crc_tki_launch": ["soc_gi_2022"],
    "T7_desmoid_gsi_launch": ["tot_clms_2022"],
    "T8_cca_fgfr_launch": ["soc_gi_2022"],
}

# Strictly 23-feature-identical same-tumor count (excludes A1-A4 analog claim columns for exact ML feature parity)
DISJOINT_23FEAT_TUMOR_COLS = {
    "T1_hem_btk_launch": ["soc_hem_2022"],
    "T2_nsclc_kras_launch": ["soc_nsclc_2022", "anc_egfr_clms"],
    "T3_breast_akt_launch": ["soc_breast_2022", "anc_cdk46_clms"],
    "T4_breast_esr1_launch": ["soc_breast_2022", "anc_cdk46_clms"],
    "T5_hem_jak_launch": ["soc_hem_2022"],
    "T6_crc_tki_launch": ["soc_gi_2022"],
    "T7_desmoid_gsi_launch": ["tot_clms_2022"],
    "T8_cca_fgfr_launch": ["soc_gi_2022"],
}

# Non-leaking same-tumor 2022 count inputs for each historical analog (used to learn calibration slope on A1-A4)
ANALOG_NONLEAKING_TUMOR_COLS = {
    "A1_hem_btk": ["soc_hem_2022"],
    "A2_nsclc_kras": ["soc_nsclc_2022", "anc_egfr_clms"],
    "A3_breast_pi3k": ["soc_breast_2022", "anc_cdk46_clms"],
    "A4_solid_her2": ["soc_breast_2022", "anc_cdk46_clms"],
}


def _ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    bins = np.quantile(p_pred, np.linspace(0, 1, n_bins + 1))
    bins[0] -= 1e-6
    bins[-1] += 1e-6
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = (p_pred > bins[i]) & (p_pred <= bins[i + 1])
        if mask.sum() > 0:
            ece += (mask.sum() / n) * abs(float(y_true[mask].mean()) - float(p_pred[mask].mean()))
    return float(ece)


def _calibrate_score_to_prior(score: np.ndarray, pi_prior: float) -> np.ndarray:
    z = (score - np.mean(score)) / (np.std(score) + 1e-8)
    p, _ = _newton_prior_shift(z, pi_prior)
    return np.clip(p, 1e-5, 1.0 - 1e-5)


def run_exp5a_and_5b_v3(root: Path = ROOT_DEFAULT, n_boot_op: int = 50) -> Dict:
    data_csv = root / "data" / "cms_2022_2024_oncology_v3_anonymized.csv"
    prov_json = root / "data" / "cms_2022_2024_openpayments_v2_provenance.json"
    out_dir = root / "results_v2"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_csv)
    prov = json.loads(prov_json.read_text(encoding="utf-8"))

    X_df = df[CMS_FEATURE_COLS].copy()
    for c in ["anc_egfr_clms", "anc_cdk46_clms", "anc_parp_clms", "anc_arpi_clms"]:
        X_df[c] = np.log1p(X_df[c].fillna(0.0).clip(lower=0))
    for c in X_df.columns:
        X_df[c] = X_df[c].fillna(X_df[c].median())
    X = X_df.values.astype(float)
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    n = len(df)
    k10 = int(round(0.10 * n))
    k20 = int(round(0.20 * n))

    analog_names = list(ANALOG_ATTRS.keys())
    K = len(analog_names)
    seed = 42
    vol_raw = df["log_tot_clms_2022"].values.astype(float)
    vol_z = (vol_raw - vol_raw.mean()) / (vol_raw.std() + 1e-8)

    # Train per-analog 2022 models on the 23-feature pre-launch schema (strictly 2022)
    rf_probs, lr_logits, gb_logits, analog_prevs, analog_st_slopes = {}, {}, {}, {}, {}
    for idx, an in enumerate(analog_names):
        y_a = df[f"{an}_adopt"].values.astype(int)
        analog_prevs[an] = float(y_a.mean())

        rf = RandomForestClassifier(n_estimators=120, max_depth=8, min_samples_leaf=15, random_state=seed + idx, n_jobs=1)
        rf.fit(X, y_a)
        rf_probs[an] = np.clip(rf.predict_proba(X)[:, 1], 1e-5, 1.0 - 1e-5)

        lr = LogisticRegression(max_iter=500).fit(Xs, y_a)
        lr_logits[an] = _logit(lr.predict_proba(Xs)[:, 1])

        gb = HistGradientBoostingClassifier(max_depth=4, max_iter=100, min_samples_leaf=25, l2_regularization=3.0, random_state=seed + idx)
        gb.fit(X, y_a)
        gb_logits[an] = _logit(gb.predict_proba(X)[:, 1])

        # Learn a 1D logistic calibration slope strictly on each 2022 analog's non-leaking same-tumor count
        st_a = sum(df[c].values.astype(float) for c in ANALOG_NONLEAKING_TUMOR_COLS[an])
        s_a = np.log1p(st_a) + 0.05 * vol_raw
        z_a = (s_a - s_a.mean()) / (s_a.std() + 1e-8)
        lr_st = LogisticRegression(C=10.0, max_iter=300).fit(z_a[:, None], y_a)
        analog_st_slopes[an] = float(lr_st.coef_[0, 0])

    X_pool = np.vstack([X] * K)
    Xs_pool = np.vstack([Xs] * K)
    y_pool = np.concatenate([df[f"{an}_adopt"].values.astype(int) for an in analog_names])
    M_pool = np.vstack([np.tile(ANALOG_ATTRS[an], (n, 1)) for an in analog_names])

    lr_pooled = LogisticRegression(max_iter=500).fit(np.hstack([Xs_pool, M_pool]), y_pool)
    gb_pooled = HistGradientBoostingClassifier(
        max_depth=4, max_iter=100, min_samples_leaf=30, l2_regularization=3.0, random_state=seed
    ).fit(np.hstack([X_pool, M_pool]), y_pool)

    # Tune similarity temperature theta strictly on 2022 analogs via LOAO log-loss
    D_pair = np.zeros((K, K))
    for i in range(K):
        for j in range(K):
            if i != j:
                D_pair[i, j] = float(np.linalg.norm(ANALOG_ATTRS[analog_names[i]] - ANALOG_ATTRS[analog_names[j]]))

    def loao_loss(th: float) -> float:
        tot = 0.001 * th * th
        for j, aj in enumerate(analog_names):
            yj = df[f"{aj}_adopt"].values.astype(int)
            pij = float(yj.mean())
            others = [k for k in range(K) if k != j]
            w = np.exp(-th * np.array([D_pair[j, k] for k in others]))
            w = w / (w.sum() + 1e-12)
            comb = np.zeros(n)
            for wi, k in zip(w, others):
                ak = analog_names[k]
                blend_lg = 0.5 * lr_logits[ak] + 0.5 * gb_logits[ak]
                p_sh, _ = _newton_prior_shift(blend_lg, pij)
                comb += wi * _logit(p_sh)
            ph = np.clip(_sigmoid(comb), 1e-6, 1.0 - 1e-6)
            tot += float(-np.mean(yj * np.log(ph) + (1.0 - yj) * np.log(1.0 - ph)))
        return tot

    theta_opt = float(minimize_scalar(loao_loss, bounds=(0.0, 8.0), method="bounded").x)
    print(f"[Exp 5A] 23-feature 2022 LOAO similarity temperature theta_hat = {theta_opt:.3f}", flush=True)

    avg_pi_2022 = float(np.mean(list(analog_prevs.values())))
    all_targets = {**PRIMARY_TARGET_ATTRS, **UNSEEN_TARGET_ATTRS}
    per_launch_preds: Dict[str, Dict[str, np.ndarray]] = {}
    per_launch_y: Dict[str, np.ndarray] = {}
    per_launch_comb_lg: Dict[str, np.ndarray] = {}
    per_launch_meta: Dict[str, Dict] = {}
    rows = []

    for tn, t_attr in all_targets.items():
        cohort_tag = "Primary_6" if tn in PRIMARY_TARGET_ATTRS else "Unseen_Exploratory"
        y_t = df[f"{tn}_adopt"].values.astype(int)
        clms_t = df[f"{tn}_clms"].values.astype(float)
        base_rate = float(y_t.mean())
        brier_const = float(base_rate * (1.0 - base_rate))

        dists = np.array([float(np.linalg.norm(ANALOG_ATTRS[an] - t_attr)) for an in analog_names])
        d_min = float(dists.min())
        w_star = np.exp(-theta_opt * dists)
        w_star = w_star / (w_star.sum() + 1e-12)
        pi_star_est = float(sum(w_star[k] * analog_prevs[analog_names[k]] for k in range(K)))

        # Adaptive fallback gate (retrospectively motivated by T6; frozen tau_0=0.50, sigma_d=0.30)
        tau_gate, sigma_gate = 0.50, 0.30
        transfer_gate = float(np.exp(-max(0.0, d_min - tau_gate) ** 2 / (2.0 * sigma_gate ** 2)))

        M_t = np.tile(t_attr, (n, 1))
        preds: Dict[str, np.ndarray] = {}
        preds["B0a_Total_Oncology_Volume"] = _calibrate_score_to_prior(vol_z, avg_pi_2022)

        # Full same-tumor 2022 count (19 SoC + anchor EGFR/CDK4/6 + same-tumor A1-A4 analog claims)
        st_full = sum(df[c].values.astype(float) for c in FULL_SAME_TUMOR_COLS[tn])
        st_full_score = np.log1p(st_full) + 0.05 * vol_raw
        preds["B0b_Full_Same_Tumor_Count"] = _calibrate_score_to_prior(st_full_score, pi_star_est)

        # Historically slope-calibrated full same-tumor count (slope learned strictly on 2022 analogs A1-A4)
        st_full_z = (st_full_score - st_full_score.mean()) / (st_full_score.std() + 1e-8)
        slope_w = float(sum(w_star[k] * analog_st_slopes[analog_names[k]] for k in range(K)))
        p_st_scal, _ = _newton_prior_shift(slope_w * st_full_z, pi_star_est)
        preds["B0b_SlopeCal_Same_Tumor"] = np.clip(p_st_scal, 1e-5, 1.0 - 1e-5)

        # Strictly 23-feature-parity same-tumor count (excludes A1-A4 analog claim columns)
        st_disj = sum(df[c].values.astype(float) for c in DISJOINT_23FEAT_TUMOR_COLS[tn])
        st_disj_score = np.log1p(st_disj) + 0.05 * vol_raw
        preds["B0b_Disjoint_23Feat_Count"] = _calibrate_score_to_prior(st_disj_score, pi_star_est)

        preds["B0c_Constant_Prior_Ref"] = np.full(n, pi_star_est)
        preds["B1_Equal_RF_Composite"] = np.mean([rf_probs[an] for an in analog_names], axis=0)
        preds["B2_Pooled_Ridge_Logistic"] = np.clip(lr_pooled.predict_proba(np.hstack([Xs, M_t]))[:, 1], 1e-5, 1.0 - 1e-5)
        preds["B3_Pooled_HGBT"] = np.clip(gb_pooled.predict_proba(np.hstack([X, M_t]))[:, 1], 1e-5, 1.0 - 1e-5)
        preds["B4_Equal_MultiAnalog_Stack"] = _sigmoid(
            np.mean([0.5 * lr_logits[an] + 0.5 * gb_logits[an] for an in analog_names], axis=0)
        )

        comb_lg = np.zeros(n)
        for k, an in enumerate(analog_names):
            bl = 0.5 * lr_logits[an] + 0.5 * gb_logits[an]
            p_sh, _ = _newton_prior_shift(bl, pi_star_est)
            comb_lg += w_star[k] * _logit(p_sh)
        p_mact_base = np.clip(_sigmoid(comb_lg), 1e-5, 1.0 - 1e-5)
        preds["MACT_Transfer_Base"] = p_mact_base

        if transfer_gate >= 0.999:
            preds["MACT_Transfer_Adaptive"] = p_mact_base
        else:
            vol_cal_lg = _logit(_calibrate_score_to_prior(vol_z, pi_star_est))
            adap_lg = transfer_gate * comb_lg + (1.0 - transfer_gate) * vol_cal_lg
            preds["MACT_Transfer_Adaptive"] = np.clip(_sigmoid(adap_lg), 1e-5, 1.0 - 1e-5)

        per_launch_preds[tn] = preds
        per_launch_y[tn] = y_t
        per_launch_comb_lg[tn] = comb_lg
        per_launch_meta[tn] = {"d_min": d_min, "pi_star_est": pi_star_est, "brier_const": brier_const}

        # Per-drug 200-replicate bootstrap 95% CIs
        rng_d = np.random.default_rng(1000 + len(rows))
        boot_idx_list = [rng_d.integers(0, n, size=n) for _ in range(200)]
        boot_methods = {
            "MACT_Transfer_Adaptive", "MACT_Transfer_Base", "B0b_Full_Same_Tumor_Count",
            "B0b_SlopeCal_Same_Tumor", "B0b_Disjoint_23Feat_Count", "B3_Pooled_HGBT", "B0a_Total_Oncology_Volume",
        }

        for mname, p_hat in preds.items():
            auc = float(roc_auc_score(y_t, p_hat)) if np.std(p_hat) > 1e-12 else 0.5
            ap = float(average_precision_score(y_t, p_hat))
            top10 = np.argsort(-p_hat)[:k10]
            top20 = np.argsort(-p_hat)[:k20]
            rec10 = float(y_t[top10].sum() / max(y_t.sum(), 1))
            rec20 = float(y_t[top20].sum() / max(y_t.sum(), 1))
            clm_share10 = float(clms_t[top10].sum() / max(clms_t.sum(), 1.0))
            brier = float(brier_score_loss(y_t, p_hat))
            bss_pct = 100.0 * (1.0 - brier / max(brier_const, 1e-9))
            ece_val = _ece(y_t, p_hat)

            if mname in boot_methods:
                aucs_b, recs_b = [], []
                for bidx in boot_idx_list:
                    yb = y_t[bidx]
                    if yb.sum() >= 2:
                        pb = p_hat[bidx]
                        aucs_b.append(roc_auc_score(yb, pb))
                        recs_b.append(100.0 * yb[np.argsort(-pb)[:k10]].sum() / yb.sum())
                auc_lo, auc_hi = float(np.quantile(aucs_b, 0.025)), float(np.quantile(aucs_b, 0.975))
                rec_lo, rec_hi = float(np.quantile(recs_b, 0.025)), float(np.quantile(recs_b, 0.975))
            else:
                auc_lo = auc_hi = rec_lo = rec_hi = np.nan

            rows.append({
                "cohort": cohort_tag,
                "target_launch": tn,
                "n_adopters": int(y_t.sum()),
                "base_rate_pct": base_rate * 100.0,
                "min_analog_dist": d_min,
                "transfer_gate": transfer_gate,
                "method": mname,
                "roc_auc": auc,
                "roc_auc_ci_lo": auc_lo,
                "roc_auc_ci_hi": auc_hi,
                "pr_auc": ap,
                "pr_auc_lift": ap / max(base_rate, 1e-6),
                "top10_recall_pct": rec10 * 100.0,
                "top10_recall_ci_lo": rec_lo,
                "top10_recall_ci_hi": rec_hi,
                "top20_recall_pct": rec20 * 100.0,
                "top10_claims_share_pct": clm_share10 * 100.0,
                "brier_x1000": brier * 1000.0,
                "bss_pct": bss_pct,
                "ece_x1000": ece_val * 1000.0,
                "theta_hat": theta_opt,
            })

    res_df = pd.DataFrame(rows)
    prim_df = res_df[res_df["cohort"] == "Primary_6"]
    unseen_df = res_df[res_df["cohort"] == "Unseen_Exploratory"]

    summary_df = (
        prim_df.groupby("method", as_index=False)
        .agg(
            mean_roc_auc=("roc_auc", "mean"),
            mean_pr_auc=("pr_auc", "mean"),
            mean_pr_lift=("pr_auc_lift", "mean"),
            mean_top10_recall_pct=("top10_recall_pct", "mean"),
            mean_top10_claims_pct=("top10_claims_share_pct", "mean"),
            mean_brier_x1000=("brier_x1000", "mean"),
            mean_bss_pct=("bss_pct", "mean"),
            mean_ece_x1000=("ece_x1000", "mean"),
        )
        .sort_values("mean_roc_auc", ascending=False)
    )

    # Strict 2023-only FDA approval sensitivity (excluding T2 Adagrasib approved Dec 12, 2022)
    strict23_df = (
        prim_df[prim_df["target_launch"] != "T2_nsclc_kras_launch"]
        .groupby("method", as_index=False)
        .agg(
            mean_roc_auc=("roc_auc", "mean"),
            mean_pr_auc=("pr_auc", "mean"),
            mean_top10_recall_pct=("top10_recall_pct", "mean"),
            mean_bss_pct=("bss_pct", "mean"),
            mean_ece_x1000=("ece_x1000", "mean"),
        )
        .sort_values("mean_roc_auc", ascending=False)
    )

    # Leave-one-launch-out sensitivity across the 6 primary launches
    lolo_rows = []
    prim_keys = list(PRIMARY_TARGET_ATTRS.keys())
    for drop_t in prim_keys:
        sub_l = prim_df[prim_df["target_launch"] != drop_t]
        for m in ["MACT_Transfer_Adaptive", "B0b_Full_Same_Tumor_Count", "B0b_SlopeCal_Same_Tumor", "B0b_Disjoint_23Feat_Count", "B3_Pooled_HGBT"]:
            sm = sub_l[sub_l["method"] == m]
            lolo_rows.append({
                "dropped_launch": drop_t,
                "method": m,
                "mean_roc_auc": float(sm["roc_auc"].mean()),
                "mean_pr_auc": float(sm["pr_auc"].mean()),
                "mean_top10_recall_pct": float(sm["top10_recall_pct"].mean()),
                "mean_bss_pct": float(sm["bss_pct"].mean()),
                "mean_ece_x1000": float(sm["ece_x1000"].mean()),
            })
    lolo_df = pd.DataFrame(lolo_rows)

    # Fallback gate hyperparameter grid sensitivity (tau_0 x sigma_d) on T6, T7, T8
    gate_rows = []
    for tg in [0.35, 0.50, 0.65]:
        for sg in [0.20, 0.30, 0.45]:
            for tn in ["T6_crc_tki_launch", "T7_desmoid_gsi_launch", "T8_cca_fgfr_launch"]:
                meta = per_launch_meta[tn]
                lam = float(np.exp(-max(0.0, meta["d_min"] - tg) ** 2 / (2.0 * sg ** 2)))
                vol_cal_lg = _logit(_calibrate_score_to_prior(vol_z, meta["pi_star_est"]))
                p_g = np.clip(_sigmoid(lam * per_launch_comb_lg[tn] + (1.0 - lam) * vol_cal_lg), 1e-5, 1.0 - 1e-5)
                yt = per_launch_y[tn]
                br_g = float(brier_score_loss(yt, p_g))
                gate_rows.append({
                    "tau_gate": tg, "sigma_gate": sg, "target_launch": tn, "transfer_gate": lam,
                    "roc_auc": float(roc_auc_score(yt, p_g)),
                    "bss_pct": 100.0 * (1.0 - br_g / max(meta["brier_const"], 1e-9)),
                    "ece_x1000": _ece(yt, p_g) * 1000.0,
                })
    gate_df = pd.DataFrame(gate_rows)

    # Paired Bootstrap 95% CIs (300 replicates across primary 6 launches)
    n_boot = 300
    pair_specs = [
        ("MACT_Transfer_Adaptive", "B3_Pooled_HGBT"),
        ("MACT_Transfer_Adaptive", "B0b_Full_Same_Tumor_Count"),
        ("MACT_Transfer_Adaptive", "B0b_SlopeCal_Same_Tumor"),
        ("MACT_Transfer_Adaptive", "B0b_Disjoint_23Feat_Count"),
        ("MACT_Transfer_Adaptive", "B1_Equal_RF_Composite"),
        ("MACT_Transfer_Adaptive", "B0a_Total_Oncology_Volume"),
        ("MACT_Transfer_Adaptive", "MACT_Transfer_Base"),
    ]
    needed = sorted({m for p in pair_specs for m in p})

    def _one_boot(b_seed: int) -> Dict:
        rb = np.random.default_rng(b_seed)
        bidx = rb.integers(0, n, size=n)
        ms = {m: {"auc": [], "ap": [], "rec10": [], "ece": [], "bss": []} for m in needed}
        for tn in prim_keys:
            yb = per_launch_y[tn][bidx]
            if yb.sum() < 2:
                continue
            br_c = float(yb.mean() * (1.0 - yb.mean()))
            for m in needed:
                pb = per_launch_preds[tn][m][bidx]
                ms[m]["auc"].append(roc_auc_score(yb, pb))
                ms[m]["ap"].append(average_precision_score(yb, pb))
                ms[m]["rec10"].append((yb[np.argsort(-pb)[:k10]].sum() / yb.sum()) * 100.0)
                ms[m]["ece"].append(_ece(yb, pb) * 1000.0)
                ms[m]["bss"].append(100.0 * (1.0 - brier_score_loss(yb, pb) / max(br_c, 1e-9)))
        out_b = {}
        for mA, mB in pair_specs:
            out_b[(mA, mB)] = {
                "d_auc": float(np.mean(ms[mA]["auc"]) - np.mean(ms[mB]["auc"])),
                "d_ap": float(np.mean(ms[mA]["ap"]) - np.mean(ms[mB]["ap"])),
                "d_rec10": float(np.mean(ms[mA]["rec10"]) - np.mean(ms[mB]["rec10"])),
                "d_ece": float(np.mean(ms[mA]["ece"]) - np.mean(ms[mB]["ece"])),
                "d_bss": float(np.mean(ms[mA]["bss"]) - np.mean(ms[mB]["bss"])),
            }
        return out_b

    boot_list = Parallel(n_jobs=4)(delayed(_one_boot)(2026 + i) for i in range(n_boot))
    paired_rows = []
    for pair in pair_specs:
        row = {"method_A": pair[0], "method_B": pair[1]}
        for k in ["d_auc", "d_ap", "d_rec10", "d_ece", "d_bss"]:
            arr = np.asarray([b[pair][k] for b in boot_list])
            row[f"{k}_mean"] = float(arr.mean())
            row[f"{k}_ci_lo"] = float(np.quantile(arr, 0.025))
            row[f"{k}_ci_hi"] = float(np.quantile(arr, 0.975))
        paired_rows.append(row)
    paired_df = pd.DataFrame(paired_rows)

    res_df.to_csv(out_dir / "exp5a_real_cms_6launches_by_launch.csv", index=False)
    summary_df.to_csv(out_dir / "exp5a_real_cms_6launches_summary.csv", index=False)
    strict23_df.to_csv(out_dir / "exp5a_strict_2023_sensitivity.csv", index=False)
    paired_df.to_csv(out_dir / "exp5a_paired_bootstrap_cis.csv", index=False)
    lolo_df.to_csv(out_dir / "exp5a_leave_one_launch_out.csv", index=False)
    gate_df.to_csv(out_dir / "exp5a_fallback_gate_sensitivity.csv", index=False)

    # ======================================================================================
    # EXP 5B: Live CMS Open Payments Reconciliation + Strict Empty-Set Theorem 2 + Refit Bootstrap
    # ======================================================================================
    print(f"[Exp 5B] Running strict Theorem 2 bounds + {n_boot_op}-rep refit bootstrap across 10 drugs...", flush=True)
    high_complex = (
        (df["log_cost_per_claim_2022"] >= df["log_cost_per_claim_2022"].quantile(0.75))
        | (df["bene_risk_score_2022"] >= df["bene_risk_score_2022"].quantile(0.75))
    ).values.astype(int)

    drug_specs = [
        ("2022_Analog", "A1_hem_btk", "Zanubrutinib", "op22_A1_hem_btk", ["A1_hem_btk_2022"]),
        ("2022_Analog", "A2_nsclc_kras", "Sotorasib", "op22_A2_nsclc_kras", ["A2_nsclc_kras_2022"]),
        ("2022_Analog", "A3_breast_pi3k", "Alpelisib", "op22_A3_breast_pi3k", ["A3_breast_pi3k_2022"]),
        ("2022_Analog", "A4_solid_her2", "Tucatinib", "op22_A4_solid_her2", ["A4_solid_her2_2022"]),
        ("2023_2024_Launch", "T1_hem_btk_launch", "Pirtobrutinib", "op2324_T1_hem_btk_launch", ["T1_hem_btk_launch_2023", "T1_hem_btk_launch_2024"]),
        ("2023_2024_Launch", "T2_nsclc_kras_launch", "Adagrasib", "op2324_T2_nsclc_kras_launch", ["T2_nsclc_kras_launch_2023", "T2_nsclc_kras_launch_2024"]),
        ("2023_2024_Launch", "T3_breast_akt_launch", "Capivasertib", "op2324_T3_breast_akt_launch", ["T3_breast_akt_launch_2023", "T3_breast_akt_launch_2024"]),
        ("2023_2024_Launch", "T4_breast_esr1_launch", "Elacestrant Hcl", "op2324_T4_breast_esr1_launch", ["T4_breast_esr1_launch_2023", "T4_breast_esr1_launch_2024"]),
        ("2023_2024_Launch", "T5_hem_jak_launch", "Momelotinib Dihydrochloride", "op2324_T5_hem_jak_launch", ["T5_hem_jak_launch_2023", "T5_hem_jak_launch_2024"]),
        ("2023_2024_Launch", "T6_crc_tki_launch", "Fruquintinib", "op2324_T6_crc_tki_launch", ["T6_crc_tki_launch_2023", "T6_crc_tki_launch_2024"]),
    ]

    def _fit_and_bound_once(X_in, y_in, z_in, hc_in, rseed: int, max_iter: int = 60):
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=rseed)
        m1_oof = np.zeros(len(y_in))
        m0_oof = np.zeros(len(y_in))
        pz_oof = np.zeros(len(y_in))
        for tr, va in skf.split(X_in, z_in):
            cz = HistGradientBoostingClassifier(max_depth=3, max_iter=max_iter, min_samples_leaf=30, random_state=rseed).fit(X_in[tr], z_in[tr])
            pz_oof[va] = np.clip(cz.predict_proba(X_in[va])[:, 1], 0.005, 0.90)
            y1_tr = y_in[tr][z_in[tr] == 1]
            y0_tr = y_in[tr][z_in[tr] == 0]
            if len(np.unique(y1_tr)) < 2:
                m1_oof[va] = float(np.clip(y1_tr.mean() if len(y1_tr) > 0 else 0.01, 1e-4, 0.999))
            else:
                c1 = HistGradientBoostingClassifier(max_depth=3, max_iter=max_iter, min_samples_leaf=20, random_state=rseed).fit(X_in[tr][z_in[tr] == 1], y1_tr)
                m1_oof[va] = np.clip(c1.predict_proba(X_in[va])[:, 1], 1e-4, 0.999)
            if len(np.unique(y0_tr)) < 2:
                m0_oof[va] = float(np.clip(y0_tr.mean() if len(y0_tr) > 0 else 0.01, 1e-4, 0.999))
            else:
                c0 = HistGradientBoostingClassifier(max_depth=3, max_iter=max_iter, min_samples_leaf=30, random_state=rseed).fit(X_in[tr][z_in[tr] == 0], y0_tr)
                m0_oof[va] = np.clip(c0.predict_proba(X_in[va])[:, 1], 1e-4, 0.999)
        rho_lo = np.where(hc_in == 1, 0.15, 0.25)
        rho_hi = np.where(hc_in == 1, 0.45, 0.65)
        bnds = compute_mnar_partial_id_bounds(
            tau_proxy=m1_oof - m0_oof,
            pz_hat=pz_oof,
            rho_low=rho_lo,
            rho_high=rho_hi,
            eps_max=0.005,
            e_max=1.0,
            kappa_min=0.0,
            p1_hat=m1_oof,
            p0_hat=m0_oof,
        )
        return m1_oof - m0_oof, bnds

    op_rows = []
    recon_rows = []
    for d_idx, (cohort, col, gnrc, op_pref, audit_keys) in enumerate(drug_specs):
        y_d = df[f"{col}_adopt"].values.astype(int)
        z_d = df[f"{op_pref}_any"].values.astype(int)
        cnt_d = df[f"{op_pref}_cnt"].values.astype(float)
        meal_d = df[f"{op_pref}_meal"].values.astype(float)

        api_rows = sum(int(prov["open_payments_audit"][k]["api_total_rows"]) for k in audit_keys)
        linked_rows = int(cnt_d.sum())
        excl_rows = api_rows - linked_rows
        n_exposed = int(z_d.sum())
        n_exposed_adopters = int(((z_d == 1) & (y_d == 1)).sum())
        pz_all = float(z_d.mean())
        meal_share = float(meal_d.sum() / max(cnt_d.sum(), 1.0))
        y_z1 = float(y_d[z_d == 1].mean()) if z_d.sum() > 0 else 0.0
        y_z0 = float(y_d[z_d == 0].mean()) if (z_d == 0).sum() > 0 else 0.0

        recon_rows.append({
            "cohort": cohort,
            "generic_name": gnrc,
            "api_raw_records": api_rows,
            "linked_oncology_records": linked_rows,
            "excluded_non_cohort_records": excl_rows,
            "cohort_match_rate_pct": 100.0 * linked_rows / max(api_rows, 1),
            "exposed_hcps": n_exposed,
            "total_adopters": int(y_d.sum()),
            "exposed_adopters": n_exposed_adopters,
        })

        tau_proxy_vec, bnds = _fit_and_bound_once(X, y_d, z_d, high_complex, rseed=seed, max_iter=60)
        feas = bnds["feasible_mask"]
        incons = ~feas
        # Verify unclipped implied probabilities on consistent subpopulation are strictly within [0, 1]
        if np.any(feas):
            assert np.all(bnds["mu0_unclipped"][feas] >= -1e-9) and np.all(bnds["mu0_unclipped"][feas] <= 1.0 + 1e-9)
            assert np.all(bnds["mu1_unclipped"][feas] >= -1e-9) and np.all(bnds["mu1_unclipped"][feas] <= 1.0 + 1e-9)
        if np.any(incons):
            assert np.all(np.isnan(bnds["tau_L"][incons])) and np.all(np.isnan(bnds["tau_U"][incons]))

        pct_incons_zero_w = float(
            100.0 * np.mean(bnds["width_relaxed"][incons] < 0.002)
        ) if np.any(incons) else 0.0

        # Refit bootstrap across resampled providers (refits cz, c1, c0 on each resample)
        def _one_op_boot(b_i: int):
            rb = np.random.default_rng(7000 + d_idx * 200 + b_i)
            idx_b = rb.integers(0, n, size=n)
            tp_b, bn_b = _fit_and_bound_once(X[idx_b], y_d[idx_b], z_d[idx_b], high_complex[idx_b], rseed=seed + b_i, max_iter=40)
            fb = bn_b["feasible_mask"]
            return (
                float(np.nanmean(bn_b["tau_L"]) * 100.0) if np.any(fb) else np.nan,
                float(np.nanmean(bn_b["tau_U"]) * 100.0) if np.any(fb) else np.nan,
                float(np.mean(bn_b["tau_L_relaxed"]) * 100.0),
                float(np.mean(bn_b["tau_U_relaxed"]) * 100.0),
                float(np.mean(bn_b["prior_inconsistent"]) * 100.0),
                float(np.mean(tp_b) * 100.0),
            )

        b_res = Parallel(n_jobs=4)(delayed(_one_op_boot)(bi) for bi in range(n_boot_op))
        arr_b = np.asarray(b_res, dtype=float)

        op_rows.append({
            "cohort": cohort,
            "drug_col": col,
            "generic_name": gnrc,
            "api_raw_records": api_rows,
            "linked_oncology_records": linked_rows,
            "n_adopters": int(y_d.sum()),
            "n_exposed_adopters": n_exposed_adopters,
            "base_adopt_pct": float(y_d.mean() * 100.0),
            "n_op_exposed": n_exposed,
            "op_coverage_pct": pz_all * 100.0,
            "meal_transfer_share_pct": meal_share * 100.0,
            "adopt_rate_op1_pct": y_z1 * 100.0,
            "adopt_rate_op0_pct": y_z0 * 100.0,
            "cov_adj_proxy_lift_pp": float(np.mean(tau_proxy_vec) * 100.0),
            "cov_adj_proxy_lift_ci_lo": float(np.nanquantile(arr_b[:, 5], 0.025)),
            "cov_adj_proxy_lift_ci_hi": float(np.nanquantile(arr_b[:, 5], 0.975)),
            "n_consistent_hcps": int(feas.sum()),
            "prior_inconsistent_pct": float(np.mean(bnds["prior_inconsistent"]) * 100.0),
            "prior_inconsistent_ci_lo": float(np.nanquantile(arr_b[:, 4], 0.025)),
            "prior_inconsistent_ci_hi": float(np.nanquantile(arr_b[:, 4], 0.975)),
            "strict_bound_L_pp": float(np.nanmean(bnds["tau_L"]) * 100.0) if np.any(feas) else np.nan,
            "strict_bound_U_pp": float(np.nanmean(bnds["tau_U"]) * 100.0) if np.any(feas) else np.nan,
            "strict_L_ci_lo": float(np.nanquantile(arr_b[:, 0], 0.025)),
            "strict_U_ci_hi": float(np.nanquantile(arr_b[:, 1], 0.975)),
            "relaxed_bound_L_pp": float(np.mean(bnds["tau_L_relaxed"]) * 100.0),
            "relaxed_bound_U_pp": float(np.mean(bnds["tau_U_relaxed"]) * 100.0),
            "relaxed_L_ci_lo": float(np.nanquantile(arr_b[:, 2], 0.025)),
            "relaxed_U_ci_hi": float(np.nanquantile(arr_b[:, 3], 0.975)),
            "pct_inconsistent_near_zero_width": pct_incons_zero_w,
            "mean_rho_bin_pct": float(np.mean(bnds["rho_bin"]) * 100.0),
            "min_mu0_unclipped_consistent": float(np.min(bnds["mu0_unclipped"][feas])) if np.any(feas) else np.nan,
        })

    op_df = pd.DataFrame(op_rows)
    recon_df = pd.DataFrame(recon_rows)
    op_df.to_csv(out_dir / "exp5b_real_openpayments_bounds.csv", index=False)
    recon_df.to_csv(out_dir / "exp5b_openpayments_reconciliation.csv", index=False)

    return {
        "by_launch": res_df,
        "summary": summary_df,
        "strict23": strict23_df,
        "unseen": unseen_df,
        "paired_cis": paired_df,
        "lolo": lolo_df,
        "gate_sens": gate_df,
        "open_payments": op_df,
        "reconciliation": recon_df,
    }


if __name__ == "__main__":
    out = run_exp5a_and_5b_v3(ROOT_DEFAULT, n_boot_op=50)
    print("\n=== EXP 5A SUMMARY (PRIMARY 6 LAUNCHES) ===")
    print(out["summary"].to_string(index=False))
    print("\n=== EXP 5A STRICT 2023-ONLY SENSITIVITY (5 LAUNCHES, EXCLUDING 2022-APPROVED ADAGRASIB) ===")
    print(out["strict23"].to_string(index=False))
    print("\n=== EXP 5A PER-LAUNCH BSS (%) ===")
    piv = out["by_launch"].pivot(index="target_launch", columns="method", values="bss_pct")
    print(piv[["MACT_Transfer_Adaptive", "MACT_Transfer_Base", "B0b_Full_Same_Tumor_Count", "B0b_SlopeCal_Same_Tumor", "B0b_Disjoint_23Feat_Count", "B3_Pooled_HGBT"]].round(2).to_string())
    print("\n=== EXP 5B OPEN PAYMENTS RECONCILIATION (78,253 API -> 39,420 LINKED) ===")
    print(out["reconciliation"].to_string(index=False))
    print("\n=== EXP 5B STRICT VS RELAXED THEOREM 2 BOUNDS (WITH 50-REP REFIT BOOTSTRAP CIs) ===")
    print(out["open_payments"][[
        "generic_name", "cov_adj_proxy_lift_pp", "prior_inconsistent_pct",
        "strict_bound_L_pp", "strict_bound_U_pp", "relaxed_bound_L_pp", "relaxed_bound_U_pp",
        "pct_inconsistent_near_zero_width"
    ]].round(2).to_string(index=False))
