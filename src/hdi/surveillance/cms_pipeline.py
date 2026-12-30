"""
2022-2024 Multi-Year CMS Medicare Part D Ingestion & Exact-Grain Reconciliation Ledger
for Paper 05 (hdi.surveillance):
  'Constrained Inference and Sharp Disclosure Bounds for Suppressed
   Geographic Prescribing Counts in U.S. Medicare Oncology'

Data Sources (100% Official Public U.S. Federal CMS Open Data APIs):
  - Medicare Part D Prescribers - by Provider (2022, 2023, 2024)
  - Medicare Part D Prescribers - by Provider and Drug (2022, 2023, 2024)
  - Medicare Part D Prescribers - by Geography and Drug (2022, 2023, 2024)

Strict Privacy & Governance Discipline:
  - Raw NPIs are matched strictly in memory to join year-matched RUCA and
    covariates, then discarded immediately.
  - Zero provider names, addresses, cities, ZIPs, or raw 10-digit NPIs are
    ever written to disk.
  - Publicly shareable outputs in results/ are strictly aggregate
    (National, State, and State x RUCA) with zero NPI-level <11 reconstruction.
"""
from __future__ import annotations

import hashlib
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
DATA_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

CMS_UUIDS = {
    2022: {
        "provider": "adcdaca6-0c9c-485f-af21-1abc16104d6c",
        "prov_drug": "b101b457-ffa4-49bb-8fd9-27c1266086e2",
        "geo_drug": "1fc57194-a51d-4864-aee6-de0889488151",
    },
    2023: {
        "provider": "42888afe-3b85-4a61-a4ee-091f00bd62bc",
        "prov_drug": "e54db557-cd82-4e91-a0fe-61aad5865d69",
        "geo_drug": "3463648b-1971-478d-84ca-80cadc758153",
    },
    2024: {
        "provider": "14d8e8a9-7e9b-4370-a044-bf97c46b4b44",
        "prov_drug": "9552739e-3d05-4c1b-8eff-ecabf391e2e5",
        "geo_drug": "c8ea3f8e-3a09-4fea-86f2-8902fb4b0920",
    },
}

# 12 primary single-grain oral oncology targeted therapies (ZERO overlap with Paper 04's 6 target launches)
# + 2 Calquence salt rows for explicit two-salt grain-trap case study
DRUG_PANEL = [
    # High-volume / low-suppression tier
    ("Ibrance", "Palbociclib", "Breast (CDK4/6)", "High", True),
    ("Tagrisso", "Osimertinib Mesylate", "NSCLC (EGFR)", "High", True),
    ("Pomalyst", "Pomalidomide", "Myeloma (IMiD)", "High", True),
    ("Brukinsa", "Zanubrutinib", "CLL/MCL (BTK)", "High", True),
    # Medium-volume / moderate-suppression tier
    ("Verzenio", "Abemaciclib", "Breast (CDK4/6)", "Medium", True),
    ("Cabometyx", "Cabozantinib S-Malate", "RCC/HCC (TKI)", "Medium", True),
    ("Lynparza", "Olaparib", "Multi-Tumor (PARP)", "Medium", True),
    ("Lenvima", "Lenvatinib Mesylate", "Multi-Tumor (TKI)", "Medium", True),
    # Low-volume / rare-biomarker / high-suppression tier
    ("Lumakras", "Sotorasib", "NSCLC (KRAS G12C)", "Low", True),
    ("Tibsovo", "Ivosidenib", "AML/CCA (IDH1)", "Low", True),
    ("Retevmo", "Selpercatinib", "NSCLC/Thyroid (RET)", "Low", True),
    ("Pemazyre", "Pemigatinib", "CCA (FGFR2)", "Low", True),
    # Two-salt formulation switch audit case study
    ("Calquence", "Acalabrutinib", "CLL/MCL (BTK Capsule)", "CaseStudy", False),
    ("Calquence", "Acalabrutinib Maleate", "CLL/MCL (BTK Tablet)", "CaseStudy", False),
]

ONCOLOGY_MD_SPECIALTIES = [
    "Hematology-Oncology",
    "Medical Oncology",
    "Hematology",
    "Gynecological Oncology",
    "Surgical Oncology",
    "Radiation Oncology",
]

US_STATE_NAME_TO_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA",
    "Colorado": "CO", "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC",
    "Florida": "FL", "Georgia": "GA", "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL",
    "Indiana": "IN", "Iowa": "IA", "Kansas": "KS", "Kentucky": "KY", "Louisiana": "LA",
    "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA", "Michigan": "MI", "Minnesota": "MN",
    "Mississippi": "MS", "Missouri": "MO", "Montana": "MT", "Nebraska": "NE", "Nevada": "NV",
    "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM", "New York": "NY",
    "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK", "Oregon": "OR",
    "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA",
    "Washington": "WA", "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}
US_51_STATES = set(US_STATE_NAME_TO_ABBR.values())


def _cms_get_json(url: str, retries: int = 4) -> list:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Paper05-HSR-Surveillance/1.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            if attempt == retries - 1:
                raise RuntimeError(f"CMS API failed after {retries} retries for {url}: {e}")
            time.sleep(1.5 * (attempt + 1))
    return []


def _fetch_paginated(uuid: str, filters: Dict[str, str], page_size: int = 5000) -> list:
    rows = []
    offset = 0
    while True:
        params = dict(filters)
        params["size"] = str(page_size)
        params["offset"] = str(offset)
        url = f"https://data.cms.gov/data-api/v1/dataset/{uuid}/data?{urllib.parse.urlencode(params)}"
        batch = _cms_get_json(url)
        rows.extend(batch)
        if len(batch) < page_size:
            break
        offset += page_size
    return rows


def _fetch_providers_by_npi_batch(uuid: str, npis: List[str], chunk_size: int = 80) -> list:
    """Fetch exact Provider Summary records for a list of NPIs using batched IN queries."""
    chunks = [npis[i : i + chunk_size] for i in range(0, len(npis), chunk_size)]

    def _one_chunk(npi_list: List[str]) -> list:
        params = [
            ("filter[npi_in][condition][path]", "Prscrbr_NPI"),
            ("filter[npi_in][condition][operator]", "IN"),
            ("size", str(len(npi_list) + 10)),
        ]
        for idx, npi in enumerate(npi_list):
            params.append((f"filter[npi_in][condition][value][{idx}]", str(npi)))
        url = f"https://data.cms.gov/data-api/v1/dataset/{uuid}/data?{urllib.parse.urlencode(params)}"
        return _cms_get_json(url)

    out = []
    with ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_one_chunk, ch) for ch in chunks]
        for fut in as_completed(futs):
            out.extend(fut.result())
    return out


def _safe_float(val, default: float = np.nan) -> float:
    if val is None or val == "":
        return default
    try:
        return float(val)
    except Exception:
        return default


def _safe_int(val, default: int = 0) -> int:
    if val is None or val == "":
        return default
    try:
        return int(float(val))
    except Exception:
        return default


def _classify_ruca(ruca_val: float) -> Tuple[int, str]:
    """Classify USDA-ERS RUCA primary code (1-10):
      - Metro: RUCA 1.0 - 3.9 -> is_nonmetro = 0
      - Non-Metro (Micropolitan, Small Town, Rural): RUCA 4.0 - 10.9 -> is_nonmetro = 1
      - Invalid/Unknown (99 or NaN): is_nonmetro = -1
    """
    if np.isnan(ruca_val) or ruca_val < 1.0 or ruca_val >= 99.0:
        return -1, "Unknown"
    if ruca_val < 4.0:
        return 0, "Metro (RUCA 1-3)"
    if ruca_val < 7.0:
        return 1, "Micropolitan (RUCA 4-6)"
    return 1, "Small Town/Rural (RUCA 7-10)"


def run_ingestion_and_reconciliation(years: List[int] = [2022, 2023, 2024]) -> None:
    t0 = time.time()
    print(f"=== Starting 2022-2024 CMS Part D Ingestion & Reconciliation Ledger ===")

    nat_ledger_rows = []
    state_ledger_rows = []
    specialty_breakdown_rows = []
    modeling_provider_frames = []
    modeling_claims_frames = []

    for yr in years:
        t_yr = time.time()
        uuids = CMS_UUIDS[yr]
        print(f"\n--- Year {yr} ---")

        # 1. Fetch ALL oncology-specialty physicians for year yr
        onc_rows = []
        with ThreadPoolExecutor(max_workers=6) as ex:
            futs = {
                ex.submit(_fetch_paginated, uuids["provider"], {"filter[Prscrbr_Type]": spec}): spec
                for spec in ONCOLOGY_MD_SPECIALTIES
            }
            for fut in as_completed(futs):
                spec = futs[fut]
                batch = fut.result()
                onc_rows.extend(batch)
        print(f"  Fetched {len(onc_rows):,} oncology-specialty physician summary rows")

        # Index provider summary by NPI in RAM
        prov_map: Dict[str, dict] = {}
        for r in onc_rows:
            npi = str(r.get("Prscrbr_NPI", "")).strip()
            if npi:
                prov_map[npi] = r

        # 2. Fetch Geo-Drug AND Provider-Drug for all 14 (Brnd_Name, Gnrc_Name) pairs
        drug_data_yr: Dict[Tuple[str, str], Tuple[list, list]] = {}

        def _fetch_drug_pair(brand: str, gnrc: str):
            geo = _fetch_paginated(
                uuids["geo_drug"],
                {"filter[Brnd_Name]": brand, "filter[Gnrc_Name]": gnrc},
            )
            prv = _fetch_paginated(
                uuids["prov_drug"],
                {"filter[Brnd_Name]": brand, "filter[Gnrc_Name]": gnrc},
            )
            return (brand, gnrc), (geo, prv)

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_fetch_drug_pair, b, g) for (b, g, _, _, _) in DRUG_PANEL]
            for fut in as_completed(futs):
                key, val = fut.result()
                drug_data_yr[key] = val

        # 3. Collect ALL published NPIs across all 14 drugs that are NOT yet in prov_map (NPs, PAs, etc.)
        missing_npis = set()
        for (brand, gnrc), (_, prv_rows) in drug_data_yr.items():
            for r in prv_rows:
                npi = str(r.get("Prscrbr_NPI", "")).strip()
                if npi and npi not in prov_map:
                    missing_npis.add(npi)

        print(f"  Fetching year-matched Provider Summary (RUCA/covariates) for {len(missing_npis):,} non-MD oncology-active prescribers...")
        if missing_npis:
            extra_rows = _fetch_providers_by_npi_batch(uuids["provider"], sorted(missing_npis))
            for r in extra_rows:
                npi = str(r.get("Prscrbr_NPI", "")).strip()
                if npi:
                    prov_map[npi] = r
            print(f"  Matched {len(extra_rows):,} / {len(missing_npis):,} non-MD prescribers in CMS Provider Summary")

        # 4. Build clean pseudonymized candidate frame for year yr (51 U.S. jurisdictions)
        # Fresh cryptographically random in-memory salt per run (never saved or logged)
        import secrets
        salt = secrets.token_hex(32)
        npi_to_pseudo: Dict[str, str] = {}
        frame_records = []
        for npi, r in prov_map.items():
            st = str(r.get("Prscrbr_State_Abrvtn", "")).strip().upper()
            if st not in US_51_STATES:
                continue
            ruca_val = _safe_float(r.get("Prscrbr_RUCA"))
            is_nonmetro, ruca_grp = _classify_ruca(ruca_val)
            if is_nonmetro < 0:
                continue  # exclude rare unknown/99 RUCA (<0.2%)
            spec = str(r.get("Prscrbr_Type", "Other")).strip()
            is_onc_md = int(spec in ONCOLOGY_MD_SPECIALTIES)
            pseudo_id = hashlib.sha256(f"{salt}:{npi}".encode()).hexdigest()[:16]
            npi_to_pseudo[npi] = pseudo_id
            tot_clms = _safe_float(r.get("Tot_Clms"), 0.0)
            tot_benes = _safe_float(r.get("Tot_Benes"), np.nan)
            brnd_clms = _safe_float(r.get("Brnd_Tot_Clms"), 0.0)
            lis_clms = _safe_float(r.get("LIS_Tot_Clms"), 0.0)
            avg_risk = _safe_float(r.get("Bene_Avg_Risk_Scre"), np.nan)
            frame_records.append({
                "year": yr,
                "pseudo_id": pseudo_id,
                "state": st,
                "ruca": ruca_val,
                "is_nonmetro": is_nonmetro,
                "ruca_group": ruca_grp,
                "specialty": spec,
                "is_onc_md": is_onc_md,
                "tot_clms": tot_clms,
                "tot_benes": tot_benes,
                "brnd_share": (brnd_clms / tot_clms) if tot_clms > 0 else 0.0,
                "lis_share": (lis_clms / tot_clms) if tot_clms > 0 else 0.0,
                "avg_risk": avg_risk,
            })
        df_frame_yr = pd.DataFrame(frame_records)
        # Impute rare missing tot_benes / avg_risk with year median (and keep indicator)
        df_frame_yr["tot_benes_imp"] = df_frame_yr["tot_benes"].fillna(df_frame_yr["tot_benes"].median())
        df_frame_yr["avg_risk_imp"] = df_frame_yr["avg_risk"].fillna(df_frame_yr["avg_risk"].median())
        modeling_provider_frames.append(df_frame_yr)

        # Precompute state candidate counts (n_R, n_U) for BOTH:
        # (a) Primary audited frame (all onc MDs + oncology-active NPs/PAs)
        # (b) MD-only frame (sensitivity)
        st_frame_counts = (
            df_frame_yr.groupby("state")["is_nonmetro"]
            .agg(frame_n_tot="count", frame_n_R="sum")
            .to_dict("index")
        )
        st_md_counts = (
            df_frame_yr[df_frame_yr["is_onc_md"] == 1]
            .groupby("state")["is_nonmetro"]
            .agg(md_n_tot="count", md_n_R="sum")
            .to_dict("index")
        )

        # 5. Reconcile every (Brnd_Name, Gnrc_Name) drug pair at National & State levels
        for brand, gnrc, indication, tier, is_primary in DRUG_PANEL:
            geo_rows, prv_rows = drug_data_yr[(brand, gnrc)]

            # Verify 1-to-1 NPI uniqueness inside (Brnd_Name, Gnrc_Name)
            raw_npis = [str(r.get("Prscrbr_NPI", "")).strip() for r in prv_rows]
            n_dup_npi = len(raw_npis) - len(set(raw_npis))

            # National row in Geo-Drug
            nat_rows = [r for r in geo_rows if r.get("Prscrbr_Geo_Lvl") == "National"]
            nat_clms = _safe_int(nat_rows[0].get("Tot_Clms")) if nat_rows else 0
            nat_hcps = _safe_int(nat_rows[0].get("Tot_Prscrbrs")) if nat_rows else 0
            nat_benes = _safe_int(nat_rows[0].get("Tot_Benes")) if nat_rows else 0
            nat_cost = _safe_float(nat_rows[0].get("Tot_Drug_Cst"), 0.0) if nat_rows else 0.0

            # State rows in Geo-Drug (separate 51 U.S. states vs territories)
            geo_state_map: Dict[str, Tuple[int, int, int, float]] = {}
            geo_terr_clms = 0
            geo_terr_hcps = 0
            for r in geo_rows:
                if r.get("Prscrbr_Geo_Lvl") != "State":
                    continue
                gdesc = str(r.get("Prscrbr_Geo_Desc", "")).strip()
                c_val = _safe_int(r.get("Tot_Clms"))
                p_val = _safe_int(r.get("Tot_Prscrbrs"))
                b_val = _safe_int(r.get("Tot_Benes"))
                cost_val = _safe_float(r.get("Tot_Drug_Cst"), 0.0)
                if gdesc in US_STATE_NAME_TO_ABBR:
                    st_abbr = US_STATE_NAME_TO_ABBR[gdesc]
                    geo_state_map[st_abbr] = (c_val, p_val, b_val, cost_val)
                else:
                    geo_terr_clms += c_val
                    geo_terr_hcps += p_val

            # Aggregate Provider-Drug rows by state (51 states vs territories) and RUCA
            obs_state_clms: Dict[str, int] = {}
            obs_state_hcps: Dict[str, int] = {}
            obs_state_R_clms: Dict[str, int] = {}
            obs_state_R_hcps: Dict[str, int] = {}
            obs_state_U_clms: Dict[str, int] = {}
            obs_state_U_hcps: Dict[str, int] = {}
            obs_state_unk_ruca_hcps: Dict[str, int] = {}
            obs_terr_clms = 0
            obs_terr_hcps = 0
            spec_counts = {"Oncology MD/DO": 0, "NP/PA": 0, "Other": 0}

            for r in prv_rows:
                npi = str(r.get("Prscrbr_NPI", "")).strip()
                st = str(r.get("Prscrbr_State_Abrvtn", "")).strip().upper()
                clms = _safe_int(r.get("Tot_Clms"))
                spec = str(r.get("Prscrbr_Type", "Other")).strip()
                if spec in ONCOLOGY_MD_SPECIALTIES:
                    spec_counts["Oncology MD/DO"] += 1
                elif spec in ("Nurse Practitioner", "Physician Assistant"):
                    spec_counts["NP/PA"] += 1
                else:
                    spec_counts["Other"] += 1

                if st not in US_51_STATES:
                    obs_terr_clms += clms
                    obs_terr_hcps += 1
                    continue

                obs_state_clms[st] = obs_state_clms.get(st, 0) + clms
                obs_state_hcps[st] = obs_state_hcps.get(st, 0) + 1

                p_info = prov_map.get(npi)
                ruca_val = _safe_float(p_info.get("Prscrbr_RUCA")) if p_info else np.nan
                is_nm, _ = _classify_ruca(ruca_val)
                if is_nm == 1:
                    obs_state_R_clms[st] = obs_state_R_clms.get(st, 0) + clms
                    obs_state_R_hcps[st] = obs_state_R_hcps.get(st, 0) + 1
                elif is_nm == 0:
                    obs_state_U_clms[st] = obs_state_U_clms.get(st, 0) + clms
                    obs_state_U_hcps[st] = obs_state_U_hcps.get(st, 0) + 1
                else:
                    obs_state_unk_ruca_hcps[st] = obs_state_unk_ruca_hcps.get(st, 0) + 1

                # Store pseudonymized claim record for primary drugs (for local Experiments 2 & 3)
                if is_primary and npi in npi_to_pseudo:
                    modeling_claims_frames.append({
                        "year": yr,
                        "brand": brand,
                        "gnrc": gnrc,
                        "tier": tier,
                        "pseudo_id": npi_to_pseudo[npi],
                        "state": st,
                        "tot_clms": clms,
                    })

            specialty_breakdown_rows.append({
                "year": yr,
                "brand": brand,
                "gnrc": gnrc,
                "is_primary": is_primary,
                "obs_hcps_all": len(prv_rows),
                "obs_onc_md": spec_counts["Oncology MD/DO"],
                "obs_nppa": spec_counts["NP/PA"],
                "obs_other": spec_counts["Other"],
                "pct_nppa": round(100.0 * spec_counts["NP/PA"] / max(len(prv_rows), 1), 2),
                "pct_non_onc_md": round(100.0 * (spec_counts["NP/PA"] + spec_counts["Other"]) / max(len(prv_rows), 1), 2),
            })

            # State-level exact conservation audit across all 51 jurisdictions
            n_states_pub_geo = 0
            n_states_valid_1_10 = 0
            n_states_violations = 0
            n_states_erased = 0
            n_states_geo_suppressed = 0

            for st in sorted(US_51_STATES):
                if st not in geo_state_map:
                    n_states_geo_suppressed += 1
                    continue
                n_states_pub_geo += 1
                g_clms, g_hcps, g_benes, g_cost = geo_state_map[st]
                o_clms = obs_state_clms.get(st, 0)
                o_hcps = obs_state_hcps.get(st, 0)
                o_R_clms = obs_state_R_clms.get(st, 0)
                o_R_hcps = obs_state_R_hcps.get(st, 0)
                o_U_clms = obs_state_U_clms.get(st, 0)
                o_U_hcps = obs_state_U_hcps.get(st, 0)
                o_unk_hcps = obs_state_unk_ruca_hcps.get(st, 0)

                S_s = g_clms - o_clms
                M_s = g_hcps - o_hcps

                valid_1_10 = (M_s == 0 and S_s == 0) or (M_s > 0 and M_s <= S_s <= 10 * M_s)
                if valid_1_10:
                    n_states_valid_1_10 += 1
                else:
                    n_states_violations += 1
                if g_clms > 0 and o_hcps == 0:
                    n_states_erased += 1

                # Censored candidate frame sizes in state st
                fc = st_frame_counts.get(st, {"frame_n_tot": 0, "frame_n_R": 0})
                n_R_tot = int(fc["frame_n_R"])
                n_U_tot = int(fc["frame_n_tot"] - fc["frame_n_R"])
                # Subtract already-observed providers in each RUCA group (floor at 0)
                n_R_cens = max(0, n_R_tot - o_R_hcps)
                n_U_cens = max(0, n_U_tot - o_U_hcps)

                mc = st_md_counts.get(st, {"md_n_tot": 0, "md_n_R": 0})
                md_R_tot = int(mc["md_n_R"])
                md_U_tot = int(mc["md_n_tot"] - mc["md_n_R"])

                state_ledger_rows.append({
                    "year": yr,
                    "brand": brand,
                    "gnrc": gnrc,
                    "indication": indication,
                    "tier": tier,
                    "is_primary": is_primary,
                    "state": st,
                    "geo_clms": g_clms,
                    "geo_hcps": g_hcps,
                    "geo_benes": g_benes,
                    "geo_cost": round(g_cost, 2),
                    "obs_clms": o_clms,
                    "obs_hcps": o_hcps,
                    "obs_R_clms": o_R_clms,
                    "obs_R_hcps": o_R_hcps,
                    "obs_U_clms": o_U_clms,
                    "obs_U_hcps": o_U_hcps,
                    "obs_unk_ruca_hcps": o_unk_hcps,
                    "S_s_hid_clms": S_s,
                    "M_s_hid_hcps": M_s,
                    "pct_clms_hid": round(100.0 * S_s / max(g_clms, 1), 2),
                    "pct_hcps_hid": round(100.0 * M_s / max(g_hcps, 1), 2),
                    "avg_hid_clms_per_hcp": round(S_s / M_s, 3) if M_s > 0 else 0.0,
                    "valid_1_10": int(valid_1_10),
                    "state_erased_to_zero": int(g_clms > 0 and o_hcps == 0),
                    "frame_n_R_tot": n_R_tot,
                    "frame_n_U_tot": n_U_tot,
                    "frame_n_R_cens": n_R_cens,
                    "frame_n_U_cens": n_U_cens,
                    "frame_covers_M_s": int((n_R_cens + n_U_cens) >= M_s),
                    "md_n_R_tot": md_R_tot,
                    "md_n_U_tot": md_U_tot,
                })

            # National summary row
            obs_clms_all = sum(_safe_int(r.get("Tot_Clms")) for r in prv_rows)
            obs_hcps_all = len(prv_rows)
            hid_clms_nat = nat_clms - obs_clms_all
            hid_hcps_nat = nat_hcps - obs_hcps_all
            sum_51_geo_clms = sum(v[0] for v in geo_state_map.values())
            sum_51_obs_clms = sum(obs_state_clms.values())

            nat_ledger_rows.append({
                "year": yr,
                "brand": brand,
                "gnrc": gnrc,
                "indication": indication,
                "tier": tier,
                "is_primary": is_primary,
                "n_dup_npi": n_dup_npi,
                "nat_clms": nat_clms,
                "nat_hcps": nat_hcps,
                "nat_benes": nat_benes,
                "nat_cost_usd": round(nat_cost, 2),
                "obs_clms_all": obs_clms_all,
                "obs_hcps_all": obs_hcps_all,
                "hid_clms_nat": hid_clms_nat,
                "hid_hcps_nat": hid_hcps_nat,
                "pct_clms_hid": round(100.0 * hid_clms_nat / max(nat_clms, 1), 2),
                "pct_hcps_hid": round(100.0 * hid_hcps_nat / max(nat_hcps, 1), 2),
                "avg_hid_clms_per_hcp": round(hid_clms_nat / hid_hcps_nat, 3) if hid_hcps_nat > 0 else 0.0,
                "sum_51_geo_clms": sum_51_geo_clms,
                "geo_terr_clms": geo_terr_clms,
                "geo_state_suppressed_clms_residual": nat_clms - sum_51_geo_clms - geo_terr_clms,
                "states_pub_geo": n_states_pub_geo,
                "states_geo_suppressed": n_states_geo_suppressed,
                "states_valid_1_10": n_states_valid_1_10,
                "states_violations": n_states_violations,
                "states_erased_to_zero": n_states_erased,
            })

        print(f"  Year {yr} complete in {time.time() - t_yr:.1f}s")

    # Save aggregate Reconciliation Ledgers (100% public-safe!)
    df_nat = pd.DataFrame(nat_ledger_rows)
    df_state = pd.DataFrame(state_ledger_rows)
    df_spec = pd.DataFrame(specialty_breakdown_rows)

    df_nat.to_csv(RESULTS_DIR / "ledger_national_2022_2024.csv", index=False)
    df_state.to_csv(RESULTS_DIR / "ledger_state_2022_2024.csv", index=False)
    df_spec.to_csv(RESULTS_DIR / "specialty_composition_2022_2024.csv", index=False)

    # Save pseudonymized local modeling panels (for local Experiments 2 & 3 ONLY — NOT in public ZIP)
    df_prov_all = pd.concat(modeling_provider_frames, ignore_index=True)
    df_clms_all = pd.DataFrame(modeling_claims_frames)
    df_prov_all.to_parquet(DATA_DIR / "local_pseudonymized_providers_2022_2024.parquet", index=False)
    df_clms_all.to_parquet(DATA_DIR / "local_pseudonymized_claims_2022_2024.parquet", index=False)

    # Print crystal-clear audit summary
    prim_nat = df_nat[df_nat["is_primary"]]
    prim_st = df_state[df_state["is_primary"]]
    print("\n================ RECONCILIATION LEDGER SUMMARY (2022-2024) ================")
    print(f"Primary Drug-Year Panels: {len(prim_nat)} (12 drugs x 3 years)")
    print(f"Primary Published State-Drug-Year Cells: {len(prim_st)}")
    print(f"Exact [M_s <= S_s <= 10*M_s] Valid Cells: {int(prim_st['valid_1_10'].sum())} / {len(prim_st)} (Violations: {int((prim_st['valid_1_10'] == 0).sum())})")
    print(f"Duplicate NPI rows inside (Brnd_Name, Gnrc_Name): {int(df_nat['n_dup_npi'].sum())}")
    print(f"Total Erased State-Drug-Year Cells (Geo > 0, Obs = 0): {int(prim_st['state_erased_to_zero'].sum())}")
    print(f"Total Hidden Claims (Primary 2022-2024): {int(prim_nat['hid_clms_nat'].sum()):,} / {int(prim_nat['nat_clms'].sum()):,} ({100*prim_nat['hid_clms_nat'].sum()/prim_nat['nat_clms'].sum():.2f}%)")
    print(f"Total NP/PA share across published prescribers: {df_spec[df_spec['is_primary']]['pct_nppa'].mean():.2f}% mean (range {df_spec[df_spec['is_primary']]['pct_nppa'].min():.1f}%-{df_spec[df_spec['is_primary']]['pct_nppa'].max():.1f}%)")
    print(f"Elapsed: {time.time() - t0:.1f}s")
    print("\n--- 2024 Primary Drugs Snapshot ---")
    print(prim_nat[prim_nat["year"] == 2024][["brand", "tier", "nat_clms", "nat_hcps", "pct_clms_hid", "pct_hcps_hid", "states_pub_geo", "states_violations", "states_erased_to_zero"]].to_string(index=False))
    print("\n--- Calquence Two-Salt Formulation Migration Audit (2022-2024) ---")
    print(df_nat[~df_nat["is_primary"]][["year", "brand", "gnrc", "nat_clms", "nat_hcps", "pct_clms_hid", "states_pub_geo", "states_violations"]].to_string(index=False))


if __name__ == "__main__":
    run_ingestion_and_reconciliation()
