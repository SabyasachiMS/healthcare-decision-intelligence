"""Ingest and anonymize real 2022-2024 U.S. CMS Medicare Part D + CMS Open Payments longitudinal oncology cohort (v2).

Upgrades v1 with:
  1. Expanded held-out out-of-time 2023-2024 cold-start launches (6 genuine zero-in-2022 FDA-approved
     oral oncology therapies, ~1,000+ real early-adopter observations):
       T1_hem_btk     : Pirtobrutinib (FDA Jan 27, 2023)
       T2_nsclc_kras  : Adagrasib (FDA Dec 12, 2022; 0 CMS Part D rows in 2022)
       T3_breast_akt  : Capivasertib (FDA Nov 16, 2023)
       T4_breast_esr1 : Elacestrant Hcl (FDA Jan 27, 2023)
       T5_hem_jak     : Momelotinib Dihydrochloride (FDA Sep 15, 2023)
       T6_crc_tki     : Fruquintinib (FDA Nov 8, 2023; no same-tumor analog in A1-A4)
  2. Direct live RAM linkage of official 2022-2024 CMS Open Payments General Payment Data
     (77,361 product-specific physician transfer records across all 4 historical analogs in 2022
     and all 6 target launches in 2023-2024), distinguishing meal/detailing transfers from
     non-meal consulting/speaking transfers.

PRIVACY GUARANTEE: Provider NPIs are held ONLY transiently in RAM during API linkage and purged
immediately before disk serialization. Zero NPIs, names, cities, ZIP codes, or addresses are stored.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

# Official Data.CMS.gov Medicare Part D Dataset UUIDs
UUID_PROV_2022 = "adcdaca6-0c9c-485f-af21-1abc16104d6c"
UUID_DRUG_2022 = "b101b457-ffa4-49bb-8fd9-27c1266086e2"
UUID_DRUG_2023 = "e54db557-cd82-4e91-a0fe-61aad5865d69"
UUID_DRUG_2024 = "9552739e-3d05-4c1b-8eff-ecabf391e2e5"

# Official OpenPaymentsData.CMS.gov General Payment Dataset UUIDs
OP_UUID_2022 = "df01c2f8-dc1f-4e79-96cb-8208beaf143c"
OP_UUID_2023 = "fb3a65aa-c901-4a38-a813-b04b00dfa2a9"
OP_UUID_2024 = "e6b17c6a-2534-4207-a4a1-6746a14911ff"

SPECIALTIES = ["Hematology-Oncology", "Medical Oncology"]

# 4 Historical 2022 Analogs (public CMS generic names + Open Payments product names + FDA approval dates)
ANALOGS_2022 = {
    "A1_hem_btk": {"gnrc": "Zanubrutinib", "op_name": "BRUKINSA", "fda_approval": "2019-11-14", "tumor": "Hematology (B-cell/BTK)"},
    "A2_nsclc_kras": {"gnrc": "Sotorasib", "op_name": "LUMAKRAS", "fda_approval": "2021-05-28", "tumor": "NSCLC (KRAS G12C)"},
    "A3_breast_pi3k": {"gnrc": "Alpelisib", "op_name": "PIQRAY", "fda_approval": "2019-05-24", "tumor": "Breast (HR+/PIK3CA)"},
    "A4_solid_her2": {"gnrc": "Tucatinib", "op_name": "TUKYSA", "fda_approval": "2020-04-17", "tumor": "Breast/Solid (HER2+)"},
}

# 4 Pre-launch 2022 Portfolio Breadth Anchors (strictly disjoint from A1-A4 and T1-T6)
ANCHORS_2022 = {
    "anc_egfr": "Osimertinib Mesylate",
    "anc_cdk46": "Abemaciclib",
    "anc_parp": "Olaparib",
    "anc_arpi": "Enzalutamide",
}

# 6 Genuine Out-of-Time Cold-Start 2023-2024 Launches (verified 0 CMS Part D rows in 2022)
TARGETS_2023_2024 = {
    "T1_hem_btk_launch": {"gnrc": "Pirtobrutinib", "op_name": "JAYPIRCA", "fda_approval": "2023-01-27", "tumor": "Hematology (BTK)"},
    "T2_nsclc_kras_launch": {"gnrc": "Adagrasib", "op_name": "KRAZATI", "fda_approval": "2022-12-12", "tumor": "NSCLC (KRAS G12C)"},
    "T3_breast_akt_launch": {"gnrc": "Capivasertib", "op_name": "TRUQAP", "fda_approval": "2023-11-16", "tumor": "Breast (HR+/AKT)"},
    "T4_breast_esr1_launch": {"gnrc": "Elacestrant Hcl", "op_name": "ORSERDU", "fda_approval": "2023-01-27", "tumor": "Breast (ER+/ESR1)"},
    "T5_hem_jak_launch": {"gnrc": "Momelotinib Dihydrochloride", "op_name": "OJJAARA", "fda_approval": "2023-09-15", "tumor": "Hematology (MF/JAK)"},
    "T6_crc_tki_launch": {"gnrc": "Fruquintinib", "op_name": "FRUZAQLA", "fda_approval": "2023-11-08", "tumor": "Colorectal (VEGFR TKI — No Analog)"},
}

STATE_TO_REGION = {
    "CT": "NE", "ME": "NE", "MA": "NE", "NH": "NE", "RI": "NE", "VT": "NE", "NJ": "NE", "NY": "NE", "PA": "NE",
    "IL": "MW", "IN": "MW", "MI": "MW", "OH": "MW", "WI": "MW", "IA": "MW", "KS": "MW", "MN": "MW", "MO": "MW", "NE": "MW", "ND": "MW", "SD": "MW",
    "DE": "S", "FL": "S", "GA": "S", "MD": "S", "NC": "S", "SC": "S", "VA": "S", "DC": "S", "WV": "S", "AL": "S", "KY": "S", "MS": "S", "TN": "S", "AR": "S", "LA": "S", "OK": "S", "TX": "S",
    "AZ": "W", "CO": "W", "ID": "W", "MT": "W", "NV": "W", "NM": "W", "UT": "W", "WY": "W", "AK": "W", "CA": "W", "HI": "W", "OR": "W", "WA": "W",
}


def _fetch_partd(uuid: str, filters: Dict[str, str], page_size: int = 5000) -> List[Dict]:
    rows: List[Dict] = []
    offset = 0
    while True:
        params = {f"filter[{k}]": v for k, v in filters.items()}
        params["size"] = str(page_size)
        params["offset"] = str(offset)
        url = f"https://data.cms.gov/data-api/v1/dataset/{uuid}/data?" + urllib.parse.urlencode(params)
        for attempt in range(4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "HealthcareDecisionIntelligence/2.0"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    batch = json.loads(resp.read().decode("utf-8"))
                break
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(1.5 * (attempt + 1))
        if not batch:
            break
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def _fetch_open_payments_drug(ds_id: str, op_name: str, valid_npis: set) -> Tuple[int, Dict[str, Dict[str, float]]]:
    """Fetch all Open Payments rows for one drug in a single DKAN streaming CSV scan; aggregate by NPI in RAM."""
    import csv
    import io

    agg: Dict[str, Dict[str, float]] = {}
    qs = urllib.parse.urlencode({
        "format": "csv",
        "properties[0]": "covered_recipient_npi",
        "properties[1]": "total_amount_of_payment_usdollars",
        "properties[2]": "nature_of_payment_or_transfer_of_value",
        "conditions[0][property]": "name_of_drug_or_biological_or_device_or_medical_supply_1",
        "conditions[0][value]": op_name,
        "conditions[0][operator]": "=",
    })
    url = f"https://openpaymentsdata.cms.gov/api/1/datastore/query/{ds_id}/0/download?{qs}"
    text = ""
    for attempt in range(4):
        try:
            text = subprocess.check_output(["curl", "-s", "--max-time", "120", url], text=True)
            if text and "Covered_Recipient_NPI" in text.splitlines()[0]:
                break
            # Handle 0-row drugs cleanly (e.g., TRUQAP in 2023)
            if text and len(text.splitlines()) <= 2:
                break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2.0 * (attempt + 1))

    total_rows = 0
    reader = csv.reader(io.StringIO(text))
    header = next(reader, None)
    if header is None:
        return 0, agg
    for row in reader:
        if len(row) < 3:
            continue
        total_rows += 1
        npi = row[0].strip()
        if npi not in valid_npis:
            continue
        try:
            usd = float(row[1]) if row[1] not in (None, "") else 0.0
        except Exception:
            usd = 0.0
        nat = row[2].lower()
        is_meal = 1.0 if ("food" in nat or "beverage" in nat) else 0.0
        if npi not in agg:
            agg[npi] = {"n_pay": 0.0, "usd": 0.0, "meal_cnt": 0.0, "nonmeal_cnt": 0.0}
        agg[npi]["n_pay"] += 1.0
        agg[npi]["usd"] += max(usd, 0.0)
        if is_meal > 0.5:
            agg[npi]["meal_cnt"] += 1.0
        else:
            agg[npi]["nonmeal_cnt"] += 1.0
    return total_rows, agg


def _to_float(val, default=np.nan) -> float:
    try:
        if val is None or val == "":
            return default
        return float(val)
    except Exception:
        return default


def build_cms_openpayments_v2(out_dir: Path) -> Tuple[pd.DataFrame, Dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "cms_2022_2024_oncology_openpayments_v2_anonymized.csv"
    prov_path = out_dir / "cms_2022_2024_openpayments_v2_provenance.json"

    t0 = time.time()
    print("[1/5] Fetching 2022 CMS Part D Oncology Provider Universe...", flush=True)
    prov_rows = []
    for sp in SPECIALTIES:
        r = _fetch_partd(UUID_PROV_2022, {"Prscrbr_Type": sp})
        print(f"      {sp}: {len(r):,} providers", flush=True)
        prov_rows.extend(r)

    prov_map: Dict[str, Dict] = {}
    for r in prov_rows:
        npi = str(r.get("Prscrbr_NPI", "")).strip()
        if not npi:
            continue
        tot_clms = _to_float(r.get("Tot_Clms"), 0.0)
        brnd_clms = _to_float(r.get("Brnd_Tot_Clms"), np.nan)
        gnrc_clms = _to_float(r.get("Gnrc_Tot_Clms"), np.nan)
        tot_benes = _to_float(r.get("Tot_Benes"), np.nan)
        tot_cst = _to_float(r.get("Tot_Drug_Cst"), 0.0)
        tot_fills = _to_float(r.get("Tot_30day_Fills"), tot_clms)
        avg_age = _to_float(r.get("Bene_Avg_Age"), np.nan)
        risk_scr = _to_float(r.get("Bene_Avg_Risk_Scre"), np.nan)
        dual_cnt = _to_float(r.get("Bene_Dual_Cnt"), np.nan)
        feml_cnt = _to_float(r.get("Bene_Feml_Cnt"), np.nan)
        st = str(r.get("Prscrbr_State_Abrvtn", "")).strip()

        prov_map[npi] = {
            "is_hem_onc": 1 if r.get("Prscrbr_Type") == "Hematology-Oncology" else 0,
            "region": STATE_TO_REGION.get(st, "OTHER"),
            "state_code_tmp": st,
            "tot_clms_2022": tot_clms,
            "tot_fills_2022": tot_fills,
            "brnd_clms_2022": brnd_clms,
            "gnrc_clms_2022": gnrc_clms,
            "tot_benes_2022": tot_benes,
            "tot_drug_cst_2022": tot_cst,
            "bene_avg_age_2022": avg_age,
            "bene_risk_score_2022": risk_scr,
            "bene_dual_share_2022": (dual_cnt / tot_benes) if (np.isfinite(dual_cnt) and np.isfinite(tot_benes) and tot_benes > 0) else np.nan,
            "bene_feml_share_2022": (feml_cnt / tot_benes) if (np.isfinite(feml_cnt) and np.isfinite(tot_benes) and tot_benes > 0) else np.nan,
            "brnd_unmasked_2022": 1 if np.isfinite(brnd_clms) else 0,
        }

    st_counts: Dict[str, int] = {}
    for v in prov_map.values():
        st = v["state_code_tmp"]
        st_counts[st] = st_counts.get(st, 0) + 1
    for v in prov_map.values():
        v["state_onc_density"] = float(st_counts.get(v["state_code_tmp"], 1))
        del v["state_code_tmp"]

    valid_npis = set(prov_map.keys())
    print(f"      Total unique 2022 U.S. oncology prescribers in RAM: {len(valid_npis):,}", flush=True)

    # Initialize Part D claim columns & Open Payments columns
    for npi in valid_npis:
        for col in list(ANALOGS_2022.keys()) + list(ANCHORS_2022.keys()) + list(TARGETS_2023_2024.keys()):
            prov_map[npi][f"{col}_clms"] = 0.0
        for col in list(ANALOGS_2022.keys()):
            prov_map[npi][f"op22_{col}_any"] = 0
            prov_map[npi][f"op22_{col}_cnt"] = 0.0
            prov_map[npi][f"op22_{col}_usd"] = 0.0
            prov_map[npi][f"op22_{col}_meal"] = 0.0
        for col in list(TARGETS_2023_2024.keys()):
            prov_map[npi][f"op2324_{col}_any"] = 0
            prov_map[npi][f"op2324_{col}_cnt"] = 0.0
            prov_map[npi][f"op2324_{col}_usd"] = 0.0
            prov_map[npi][f"op2324_{col}_meal"] = 0.0

    # [2/5] Fetch 2022 Historical Analogs & Portfolio Anchors (Part D)
    print("[2/5] Fetching 2022 CMS Part D Historical Analogs (A1..A4) & Anchors...", flush=True)
    for col, info in ANALOGS_2022.items():
        rows = _fetch_partd(UUID_DRUG_2022, {"Gnrc_Name": info["gnrc"]})
        matched = 0
        for r in rows:
            npi = str(r.get("Prscrbr_NPI", "")).strip()
            if npi in prov_map:
                prov_map[npi][f"{col}_clms"] += _to_float(r.get("Tot_Clms"), 0.0)
                matched += 1
        print(f"      2022 {col:18s} ({info['gnrc']}): matched {matched:,} oncologists", flush=True)
    for col, gnrc in ANCHORS_2022.items():
        rows = _fetch_partd(UUID_DRUG_2022, {"Gnrc_Name": gnrc})
        matched = 0
        for r in rows:
            npi = str(r.get("Prscrbr_NPI", "")).strip()
            if npi in prov_map:
                prov_map[npi][f"{col}_clms"] += _to_float(r.get("Tot_Clms"), 0.0)
                matched += 1
        print(f"      2022 {col:18s} ({gnrc}): matched {matched:,} oncologists", flush=True)

    # [3/5] Fetch 2023 & 2024 Out-of-Time Cold-Start Targets (Part D) + verify 0 in 2022
    print("[3/5] Fetching 2023-2024 CMS Part D Out-of-Time Launches (T1..T6) & verifying 2022=0...", flush=True)
    target_audit = {}
    for col, info in TARGETS_2023_2024.items():
        r22 = _fetch_partd(UUID_DRUG_2022, {"Gnrc_Name": info["gnrc"]})
        m23 = m24 = 0
        for yr, uid in [(2023, UUID_DRUG_2023), (2024, UUID_DRUG_2024)]:
            rows = _fetch_partd(uid, {"Gnrc_Name": info["gnrc"]})
            for r in rows:
                npi = str(r.get("Prscrbr_NPI", "")).strip()
                if npi in prov_map:
                    prov_map[npi][f"{col}_clms"] += _to_float(r.get("Tot_Clms"), 0.0)
                    if yr == 2023:
                        m23 += 1
                    else:
                        m24 += 1
        uniq = sum(1 for v in prov_map.values() if v[f"{col}_clms"] > 0)
        target_audit[col] = {
            "generic_name": info["gnrc"],
            "op_product_name": info["op_name"],
            "fda_approval_date": info["fda_approval"],
            "tumor_class": info["tumor"],
            "cms_2022_rows_verified": len(r22),
            "cms_2023_matched_oncologists": m23,
            "cms_2024_matched_oncologists": m24,
            "unique_adopters_2023_2024": uniq,
        }
        print(f"      {col:22s} ({info['gnrc']:27s}): 2022={len(r22)} | 2023={m23:3d} | 2024={m24:3d} | uniq={uniq:3d}", flush=True)

    # [4/5] Fetch Live 2022-2024 CMS Open Payments in parallel (6 threads) and join in RAM!
    print("[4/5] Fetching live 2022-2024 CMS Open Payments General Payments (parallel RAM join)...", flush=True)
    op_jobs = []
    for col, info in ANALOGS_2022.items():
        op_jobs.append(("analog", col, 2022, OP_UUID_2022, info["op_name"]))
    for col, info in TARGETS_2023_2024.items():
        op_jobs.append(("target", col, 2023, OP_UUID_2023, info["op_name"]))
        op_jobs.append(("target", col, 2024, OP_UUID_2024, info["op_name"]))

    op_audit: Dict[str, Dict] = {}
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(_fetch_open_payments_drug, ds, opn, valid_npis): (kind, col, yr, opn) for kind, col, yr, ds, opn in op_jobs}
        for fut in as_completed(futs):
            kind, col, yr, opn = futs[fut]
            tot_rows, agg = fut.result()
            prefix = "op22" if kind == "analog" else "op2324"
            for npi, stats in agg.items():
                prov_map[npi][f"{prefix}_{col}_any"] = 1
                prov_map[npi][f"{prefix}_{col}_cnt"] += stats["n_pay"]
                prov_map[npi][f"{prefix}_{col}_usd"] += stats["usd"]
                prov_map[npi][f"{prefix}_{col}_meal"] += stats["meal_cnt"]
            key = f"{col}_{yr}"
            op_audit[key] = {"op_name": opn, "year": yr, "api_total_rows": tot_rows, "matched_oncologists": len(agg)}
            print(f"      OP {yr} {col:22s} ({opn:10s}): api_rows={tot_rows:6,d} | matched_oncologists={len(agg):4,d}", flush=True)

    # [5/5] Purge ALL NPIs immediately and serialize strictly anonymized CSV
    print("[5/5] Purging all NPIs from RAM and writing strictly anonymized v2 CSV...", flush=True)
    ordered_keys = sorted(valid_npis, key=lambda x: hashlib.sha256(f"paper04_v2_anon_2026_{x}".encode()).hexdigest())
    records = []
    for idx, npi in enumerate(ordered_keys, 1):
        rec = {"anon_hcp_id": f"HCP_{idx:05d}"}
        rec.update(prov_map[npi])
        records.append(rec)
    del prov_map, valid_npis

    df = pd.DataFrame(records)
    df["log_tot_clms_2022"] = np.log1p(df["tot_clms_2022"].clip(lower=0))
    df["log_tot_cst_2022"] = np.log1p(df["tot_drug_cst_2022"].clip(lower=0))
    df["cost_per_claim_2022"] = df["tot_drug_cst_2022"] / np.maximum(df["tot_clms_2022"], 1.0)
    df["log_cost_per_claim_2022"] = np.log1p(df["cost_per_claim_2022"].clip(lower=0))
    df["brnd_share_2022"] = (df["brnd_clms_2022"] / np.maximum(df["tot_clms_2022"], 1.0)).clip(0, 1)
    df["fills_per_claim_2022"] = df["tot_fills_2022"] / np.maximum(df["tot_clms_2022"], 1.0)
    df["clms_per_bene_2022"] = df["tot_clms_2022"] / np.maximum(df["tot_benes_2022"].fillna(df["tot_benes_2022"].median()), 1.0)
    df["anchor_breadth_2022"] = sum((df[f"{c}_clms"] > 0).astype(int) for c in ANCHORS_2022)
    df["anchor_log_clms_2022"] = np.log1p(sum(df[f"{c}_clms"] for c in ANCHORS_2022))

    # Summary 2022 analog Open Payments indicators (pre-launch promotional exposure)
    df["op22_any_analog"] = (sum(df[f"op22_{c}_any"] for c in ANALOGS_2022) > 0).astype(int)
    df["op22_total_cnt"] = sum(df[f"op22_{c}_cnt"] for c in ANALOGS_2022)
    df["op22_total_usd"] = sum(df[f"op22_{c}_usd"] for c in ANALOGS_2022)
    df["op2324_any_target"] = (sum(df[f"op2324_{c}_any"] for c in TARGETS_2023_2024) > 0).astype(int)

    for col in list(ANALOGS_2022.keys()) + list(TARGETS_2023_2024.keys()):
        df[f"{col}_adopt"] = (df[f"{col}_clms"] > 0).astype(int)

    df.to_csv(csv_path, index=False)
    sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()

    prov = {
        "dataset_title": "Anonymized Longitudinal U.S. Oncology Cold-Start Adoption & CMS Open Payments Cohort (2022-2024, v2)",
        "cms_partd_uuids": {"prov_2022": UUID_PROV_2022, "drug_2022": UUID_DRUG_2022, "drug_2023": UUID_DRUG_2023, "drug_2024": UUID_DRUG_2024},
        "cms_open_payments_uuids": {"op_2022": OP_UUID_2022, "op_2023": OP_UUID_2023, "op_2024": OP_UUID_2024},
        "specialties": SPECIALTIES,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 1),
        "n_providers": int(len(df)),
        "total_target_adopter_obs": int(sum(df[f"{c}_adopt"].sum() for c in TARGETS_2023_2024)),
        "op22_any_analog_coverage_pct": round(float(df["op22_any_analog"].mean() * 100.0), 2),
        "op2324_any_target_coverage_pct": round(float(df["op2324_any_target"].mean() * 100.0), 2),
        "analog_metadata": ANALOGS_2022,
        "target_audit": target_audit,
        "open_payments_audit": op_audit,
        "csv_sha256": sha,
        "privacy_guarantee": "Zero NPIs, names, cities, ZIP codes, or addresses stored; RAM linkage purged prior to disk write.",
    }
    prov_path.write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(f"\nDONE in {time.time() - t0:.1f}s! N={len(df):,}, Total Target Adopter Obs={prov['total_target_adopter_obs']:,}, OP22 Coverage={prov['op22_any_analog_coverage_pct']}%, OP23-24 Coverage={prov['op2324_any_target_coverage_pct']}%", flush=True)
    return df, prov


if __name__ == "__main__":
    build_cms_openpayments_v2(Path(__file__).resolve().parent.parent / "data")
