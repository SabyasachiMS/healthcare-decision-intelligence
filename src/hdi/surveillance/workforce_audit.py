"""
Reproducible Audit of 2024 CMS Part D Oncology Workforce Panel Sizes & Rural-Urban Ratios.
Generates results/cms_workforce_ratio_2024.csv containing:
  1. Published-only mean claims per published clinician (complete-case ratio, 1.23x) — explicitly
     flagged as subject to Proposition 1 complete-case selection bias.
  2. Total Part D panel size summary across all Part D drugs (mean all-Part-D beneficiaries and
     total all-Part-D claims — NOT oncology-specific or drug-eligible denominators).
  3. Hidden-inclusive all-active-prescriber and per-candidate-clinician ratios across audited 2024
     states combining published claims with constrained raking estimates of hidden claims.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"


def main():
    prov = pd.read_parquet(DATA_DIR / "local_pseudonymized_providers_2022_2024.parquet")
    clms = pd.read_parquet(DATA_DIR / "local_pseudonymized_claims_2022_2024.parquet")
    led_raw = pd.read_parquet(DATA_DIR / "internal_working_ledger_2022_2024.parquet")
    dp_nat = pd.read_csv(RESULTS_DIR / "exp1_dp_national_2024.csv")

    p24 = prov[prov["year"] == 2024].copy()
    p24 = p24.rename(columns={"tot_clms": "tot_clms_all"})
    c24 = clms[(clms["year"] == 2024) & (clms["brand"] != "Calquence")].copy()
    c24 = c24.merge(p24[["pseudo_id", "is_nonmetro", "ruca_group", "tot_benes", "tot_clms_all"]], on="pseudo_id", how="inner")

    # 1. Overall Part D workforce panel summary (all Part D drugs, known RUCA only)
    p24_known = p24[p24["is_nonmetro"].isin([0, 1])]
    nm_p = p24_known[p24_known["is_nonmetro"] == 1]
    mt_p = p24_known[p24_known["is_nonmetro"] == 0]

    # 2. Published-only per-drug claims per published clinician (complete-case, Y >= 11)
    c24_known = c24[c24["is_nonmetro"].isin([0, 1])]
    nm_c = c24_known[c24_known["is_nonmetro"] == 1]["tot_clms"]
    mt_c = c24_known[c24_known["is_nonmetro"] == 0]["tot_clms"]
    pub_ratio_u_to_r = float(mt_c.mean() / nm_c.mean())

    # 3. Hidden-inclusive ratio across audited 2024 primary cells using reconciled totals + raked non-metro share
    l24 = led_raw[(led_raw["year"] == 2024) & (led_raw["is_primary"]) & (led_raw["valid_1_10"] == 1)].copy()
    cand_nm_share = float(len(nm_p) / max(len(p24_known), 1))

    rows = []
    tot_nm_clms_rk, tot_mt_clms_rk = 0.0, 0.0
    tot_nm_hcps_est, tot_mt_hcps_est = 0.0, 0.0

    for _, drow in dp_nat.iterrows():
        brand = drow["brand"]
        sub_l = l24[l24["brand"] == brand]
        geo_clms = float(sub_l["geo_clms"].sum())
        obs_nm_hcps = float(sub_l["obs_R_hcps"].sum())
        obs_mt_hcps = float(sub_l["obs_U_hcps"].sum())
        hid_hcps = float(sub_l["M_s_hid_hcps"].sum())

        rk_nm_share = float(drow["rk_nonmetro_pct"]) / 100.0
        nm_clms_rk = geo_clms * rk_nm_share
        mt_clms_rk = geo_clms * (1.0 - rk_nm_share)

        est_nm_hcps = obs_nm_hcps + hid_hcps * cand_nm_share
        est_mt_hcps = obs_mt_hcps + hid_hcps * (1.0 - cand_nm_share)

        tot_nm_clms_rk += nm_clms_rk
        tot_mt_clms_rk += mt_clms_rk
        tot_nm_hcps_est += est_nm_hcps
        tot_mt_hcps_est += est_mt_hcps

        bc = c24_known[c24_known["brand"] == brand]
        b_mt_pub = float(bc[bc["is_nonmetro"] == 0]["tot_clms"].mean()) if (bc["is_nonmetro"] == 0).any() else np.nan
        b_nm_pub = float(bc[bc["is_nonmetro"] == 1]["tot_clms"].mean()) if (bc["is_nonmetro"] == 1).any() else np.nan

        rows.append({
            "brand": brand,
            "tier": drow["tier"],
            "pub_mean_clms_metro": round(b_mt_pub, 2) if np.isfinite(b_mt_pub) else np.nan,
            "pub_mean_clms_nonmetro": round(b_nm_pub, 2) if np.isfinite(b_nm_pub) else np.nan,
            "pub_complete_case_ratio_u_to_r": round(b_mt_pub / b_nm_pub, 3) if (np.isfinite(b_mt_pub) and np.isfinite(b_nm_pub) and b_nm_pub > 0) else np.nan,
            "all_active_mean_clms_metro_est": round(mt_clms_rk / max(est_mt_hcps, 1.0), 2),
            "all_active_mean_clms_nonmetro_est": round(nm_clms_rk / max(est_nm_hcps, 1.0), 2),
            "all_active_ratio_u_to_r_est": round((mt_clms_rk / max(est_mt_hcps, 1.0)) / max(nm_clms_rk / max(est_nm_hcps, 1.0), 1e-6), 3),
        })

    pooled_mt_all = tot_mt_clms_rk / tot_mt_hcps_est
    pooled_nm_all = tot_nm_clms_rk / tot_nm_hcps_est
    all_active_ratio_u_to_r = pooled_mt_all / pooled_nm_all

    cand_mt_rate = tot_mt_clms_rk / (len(mt_p) * len(dp_nat))
    cand_nm_rate = tot_nm_clms_rk / (len(nm_p) * len(dp_nat))
    cand_ratio_u_to_r = cand_mt_rate / cand_nm_rate

    summary_row = {
        "brand": "POOLED_12_PRIMARY",
        "tier": "All",
        "pub_mean_clms_metro": round(float(mt_c.mean()), 2),
        "pub_mean_clms_nonmetro": round(float(nm_c.mean()), 2),
        "pub_complete_case_ratio_u_to_r": round(pub_ratio_u_to_r, 3),
        "all_active_mean_clms_metro_est": round(pooled_mt_all, 2),
        "all_active_mean_clms_nonmetro_est": round(pooled_nm_all, 2),
        "all_active_ratio_u_to_r_est": round(all_active_ratio_u_to_r, 3),
    }
    df_out = pd.DataFrame(rows + [summary_row])
    df_out["workforce_n_metro_2024"] = int(len(mt_p))
    df_out["workforce_n_nonmetro_2024"] = int(len(nm_p))
    df_out["workforce_mean_all_partd_benes_metro"] = round(float(mt_p["tot_benes"].mean()), 1)
    df_out["workforce_mean_all_partd_benes_nonmetro"] = round(float(nm_p["tot_benes"].mean()), 1)
    df_out["workforce_mean_all_partd_clms_metro"] = round(float(mt_p["tot_clms_all"].mean()), 1)
    df_out["workforce_mean_all_partd_clms_nonmetro"] = round(float(nm_p["tot_clms_all"].mean()), 1)
    df_out["per_candidate_ratio_u_to_r_est"] = round(float(cand_ratio_u_to_r), 3)

    df_out.to_csv(RESULTS_DIR / "cms_workforce_ratio_2024.csv", index=False)
    print(df_out[["brand", "pub_mean_clms_metro", "pub_mean_clms_nonmetro", "pub_complete_case_ratio_u_to_r", "all_active_mean_clms_metro_est", "all_active_mean_clms_nonmetro_est", "all_active_ratio_u_to_r_est"]].to_string(index=False))
    print(f"\n2024 Workforce (known RUCA): Metro n={len(mt_p):,} (mean {mt_p['tot_benes'].mean():.1f} Part D benes, {mt_p['tot_clms_all'].mean():.1f} Part D clms)")
    print(f"                             Non-Metro n={len(nm_p):,} (mean {nm_p['tot_benes'].mean():.1f} Part D benes, {nm_p['tot_clms_all'].mean():.1f} Part D clms)")
    print(f"Published-only complete-case U/R ratio: {pub_ratio_u_to_r:.3f}x")
    print(f"Hidden-inclusive all-active U/R ratio (raked totals): {all_active_ratio_u_to_r:.3f}x")
    print(f"Per-candidate-clinician U/R ratio (raked totals / workforce): {cand_ratio_u_to_r:.3f}x")


if __name__ == "__main__":
    main()
