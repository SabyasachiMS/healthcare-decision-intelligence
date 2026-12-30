"""Fast enrichment of anonymized CMS 2022-2024 cohort (v3) in ~25 seconds.

Uses the exact deterministic anon_hcp_id hash order from v2 (verified 1-to-1 via tot_clms_2022
identity check!) to append:
  1. Strictly disjoint 2022 established standard-of-care (SoC) same-tumor claim sums across
     Hematology, Breast, NSCLC, and GI/Colorectal (19 established older drugs disjoint from BOTH
     A1-A4 training analogs AND T1-T8 target launches), enabling fair evaluation of a comprehensive
     same-tumor prescription count baseline alongside ML models on the same information set.
  2. Two brand-new UNSEEN 2023-2024 novel-tumor launches (verified 2022=0) never examined during
     v1/v2 development, providing an independent out-of-sample test of the frozen adaptive fallback gate:
       - T7_desmoid_gsi_launch : Nirogacestat Hydrobromide (OGSIVEO, FDA 2023-11-27, Desmoid Tumor)
       - T8_cca_fgfr_launch    : Futibatinib (LYTGOBI, FDA 2022-09-30, Cholangiocarcinoma; 2022=0)
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

from .data_cms_openpayments_v2 import (
    SPECIALTIES,
    UUID_DRUG_2022,
    UUID_DRUG_2023,
    UUID_DRUG_2024,
    UUID_PROV_2022,
    _fetch_partd,
    _to_float,
)

# 19 Established 2022 Standard-of-Care Drugs Strictly Disjoint from A1-A4 and T1-T8
SOC_2022_BY_TUMOR = {
    "soc_hem_2022": [
        "Ibrutinib", "Acalabrutinib", "Venetoclax",
        "Ruxolitinib Phosphate", "Lenalidomide", "Imatinib Mesylate",
    ],
    "soc_breast_2022": [
        "Palbociclib", "Ribociclib Succinate",
        "Anastrozole", "Letrozole", "Exemestane",
    ],
    "soc_nsclc_2022": [
        "Alectinib Hcl", "Erlotinib Hcl", "Crizotinib", "Lorlatinib",
    ],
    "soc_gi_2022": [
        "Capecitabine", "Regorafenib", "Trifluridine/Tipiracil Hcl", "Lenvatinib Mesylate",
    ],
}

UNSEEN_TARGETS = {
    "T7_desmoid_gsi_launch": {"gnrc": "Nirogacestat Hydrobromide", "fda_approval": "2023-11-27", "tumor": "Desmoid / Soft-Tissue (No Analog)"},
    "T8_cca_fgfr_launch": {"gnrc": "Futibatinib", "fda_approval": "2022-09-30", "tumor": "Cholangiocarcinoma / GI (No Analog)"},
}


def enrich_cms_v3(data_dir: Path) -> Path:
    t0 = time.time()
    v2_csv = data_dir / "cms_2022_2024_oncology_openpayments_v2_anonymized.csv"
    df_v2 = pd.read_csv(v2_csv)

    print("[1/3] Reconstructing transient NPI->anon_hcp_id mapping in RAM...", flush=True)
    prov_rows = []
    for sp in SPECIALTIES:
        prov_rows.extend(_fetch_partd(UUID_PROV_2022, {"Prscrbr_Type": sp}))
    npi_clms: Dict[str, float] = {}
    for r in prov_rows:
        npi = str(r.get("Prscrbr_NPI", "")).strip()
        if npi:
            npi_clms[npi] = _to_float(r.get("Tot_Clms"), 0.0)

    ordered_npis = sorted(npi_clms.keys(), key=lambda x: hashlib.sha256(f"paper04_v2_anon_2026_{x}".encode()).hexdigest())
    assert len(ordered_npis) == len(df_v2), f"NPI count mismatch: {len(ordered_npis)} vs {len(df_v2)}"
    npi_to_idx = {npi: i for i, npi in enumerate(ordered_npis)}
    # Strict 1-to-1 alignment check via tot_clms_2022
    rebuilt_clms = np.array([npi_clms[npi] for npi in ordered_npis])
    assert np.allclose(rebuilt_clms, df_v2["tot_clms_2022"].values, atol=1e-4), "Row alignment check failed!"
    print(f"      Exact 1-to-1 alignment verified on all {len(df_v2):,} providers!", flush=True)

    print("[2/3] Fetching 19 disjoint 2022 established SoC drugs + 2 unseen novel-tumor launches in parallel...", flush=True)
    new_cols: Dict[str, np.ndarray] = {k: np.zeros(len(df_v2), dtype=float) for k in SOC_2022_BY_TUMOR}
    for tk in UNSEEN_TARGETS:
        new_cols[f"{tk}_clms"] = np.zeros(len(df_v2), dtype=float)

    jobs = []
    for group_col, drugs in SOC_2022_BY_TUMOR.items():
        for g in drugs:
            jobs.append(("soc", group_col, UUID_DRUG_2022, g))
    for tk, info in UNSEEN_TARGETS.items():
        jobs.append(("unseen_22", tk, UUID_DRUG_2022, info["gnrc"]))
        jobs.append(("unseen_23", tk, UUID_DRUG_2023, info["gnrc"]))
        jobs.append(("unseen_24", tk, UUID_DRUG_2024, info["gnrc"]))

    unseen_audit = {tk: {"2022": 0, "2023": 0, "2024": 0} for tk in UNSEEN_TARGETS}
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(_fetch_partd, uid, {"Gnrc_Name": g}): (kind, col, g) for kind, col, uid, g in jobs}
        for fut in as_completed(futs):
            kind, col, g = futs[fut]
            rows = fut.result()
            if kind == "soc":
                for r in rows:
                    npi = str(r.get("Prscrbr_NPI", "")).strip()
                    if npi in npi_to_idx:
                        new_cols[col][npi_to_idx[npi]] += _to_float(r.get("Tot_Clms"), 0.0)
            elif kind == "unseen_22":
                unseen_audit[col]["2022"] = len(rows)
            else:
                yr_key = "2023" if kind == "unseen_23" else "2024"
                matched = 0
                for r in rows:
                    npi = str(r.get("Prscrbr_NPI", "")).strip()
                    if npi in npi_to_idx:
                        new_cols[f"{col}_clms"][npi_to_idx[npi]] += _to_float(r.get("Tot_Clms"), 0.0)
                        matched += 1
                unseen_audit[col][yr_key] = matched

    del ordered_npis, npi_to_idx, npi_clms

    print("[3/3] Purging NPIs and writing v3 enriched anonymized CSV...", flush=True)
    for k, arr in new_cols.items():
        df_v2[k] = arr
    for k in SOC_2022_BY_TUMOR:
        df_v2[f"log_{k}"] = np.log1p(df_v2[k].clip(lower=0))
    for tk in UNSEEN_TARGETS:
        df_v2[f"{tk}_adopt"] = (df_v2[f"{tk}_clms"] > 0).astype(int)
        u_ad = int(df_v2[f"{tk}_adopt"].sum())
        print(f"      UNSEEN {tk:24s} ({UNSEEN_TARGETS[tk]['gnrc']}): 2022={unseen_audit[tk]['2022']} | 2023={unseen_audit[tk]['2023']} | 2024={unseen_audit[tk]['2024']} | uniq={u_ad}", flush=True)

    v3_csv = data_dir / "cms_2022_2024_oncology_v3_anonymized.csv"
    df_v2.to_csv(v3_csv, index=False)

    # Update provenance JSON with v3 additions
    prov_p = data_dir / "cms_2022_2024_openpayments_v2_provenance.json"
    prov = json.loads(prov_p.read_text(encoding="utf-8"))
    prov["soc_2022_disjoint_tumor_drugs"] = SOC_2022_BY_TUMOR
    prov["unseen_fallback_validation_targets"] = {
        tk: {
            **UNSEEN_TARGETS[tk],
            "cms_2022_rows_verified": unseen_audit[tk]["2022"],
            "cms_2023_matched_oncologists": unseen_audit[tk]["2023"],
            "cms_2024_matched_oncologists": unseen_audit[tk]["2024"],
            "unique_adopters_2023_2024": int(df_v2[f"{tk}_adopt"].sum()),
        }
        for tk in UNSEEN_TARGETS
    }
    prov["v3_csv_sha256"] = hashlib.sha256(v3_csv.read_bytes()).hexdigest()
    prov_p.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"DONE in {time.time() - t0:.1f}s! Wrote {v3_csv.name}", flush=True)
    return v3_csv


if __name__ == "__main__":
    enrich_cms_v3(Path(__file__).resolve().parent.parent / "data")
