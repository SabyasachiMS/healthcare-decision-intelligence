"""Fetch and cache anonymized empirical prescribing volume distribution from the
public CMS 2024 Medicare Part D Prescribers - by Provider dataset.

Provenance:
- Source: Centers for Medicare & Medicaid Services (CMS), Medicare Part D Prescribers - by Provider (2024)
- Dataset UUID: 14d8e8a9-7e9b-4370-a044-bf97c46b4b44
- Endpoint: https://data.cms.gov/data-api/v1/dataset/14d8e8a9-7e9b-4370-a044-bf97c46b4b44/data
- Privacy & Governance: No provider names, NPIs, patient records, or drug brand names
  are stored. Only anonymized aggregate provider-level prescribing totals (Total Claims,
  Total 30-Day Fills, Brand Claims, Specialty, State) are retained to empirically calibrate
  heavy-tailed oncology baseline account volume dispersion.
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

CMS_DATASET_UUID = "14d8e8a9-7e9b-4370-a044-bf97c46b4b44"
CMS_API_BASE = f"https://data.cms.gov/data-api/v1/dataset/{CMS_DATASET_UUID}/data"
TARGET_SPECIALTIES = ["Hematology-Oncology", "Medical Oncology"]


def fetch_cms_oncology_providers(
    cache_dir: str | Path,
    max_per_specialty: int = 10000,
    page_size: int = 1000,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Download anonymized provider-level claim totals for US oncology specialties."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    csv_path = cache_dir / "cms_2024_oncology_tot_clms_shuffled.csv"
    meta_path = cache_dir / "cms_2024_oncology_provenance.json"

    if csv_path.exists() and not force_refresh:
        return pd.read_csv(csv_path)

    rows: List[Dict] = []
    for spec in TARGET_SPECIALTIES:
        offset = 0
        fetched = 0
        while fetched < max_per_specialty:
            params = urllib.parse.urlencode(
                {
                    "size": min(page_size, max_per_specialty - fetched),
                    "offset": offset,
                    "filter[Prscrbr_Type]": spec,
                }
            )
            url = f"{CMS_API_BASE}?{params}"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                batch = json.loads(resp.read().decode("utf-8"))
            if not batch:
                break
            for rec in batch:
                tot_clms = _safe_float(rec.get("Tot_Clms"))
                tot_30 = _safe_float(rec.get("Tot_30day_Fills"))
                brnd_clms = _safe_float(rec.get("Brnd_Tot_Clms"))
                tot_cost = _safe_float(rec.get("Tot_Drug_Cst"))
                tot_benes = _safe_float(rec.get("Tot_Benes"))
                if tot_clms is None or tot_clms <= 0:
                    continue
                rows.append(
                    {
                        "specialty": spec,
                        "state": str(rec.get("Prscrbr_State_Abrvtn", "")).strip(),
                        "tot_clms": tot_clms,
                        "tot_30day_fills": tot_30 if tot_30 is not None else np.nan,
                        "brnd_tot_clms": brnd_clms if brnd_clms is not None else np.nan,
                        "tot_drug_cst": tot_cost if tot_cost is not None else np.nan,
                        "tot_benes": tot_benes if tot_benes is not None else np.nan,
                    }
                )
            n_batch = len(batch)
            fetched += n_batch
            offset += n_batch
            if n_batch < page_size:
                break

    df_raw = pd.DataFrame(rows)
    rng_shuf = np.random.default_rng(20261229)
    clms_only = df_raw["tot_clms"].dropna().to_numpy(dtype=float, copy=True)
    rng_shuf.shuffle(clms_only)
    df = pd.DataFrame({"tot_clms": clms_only})
    df.to_csv(csv_path, index=False)

    sha256 = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    summary = compute_cms_empirical_summary(df)
    meta = {
        "dataset_title": "Medicare Part D Prescribers - by Provider (2024)",
        "dataset_uuid": CMS_DATASET_UUID,
        "api_url": CMS_API_BASE,
        "specialties": TARGET_SPECIALTIES,
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "n_providers": int(len(df)),
        "csv_sha256": sha256,
        "empirical_summary": summary,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return df


def _safe_float(val) -> float | None:
    if val is None or val == "" or str(val).strip() == "*":
        return None
    try:
        return float(val)
    except (ValueError, TypeError):
        return None


def compute_cms_empirical_summary(df: pd.DataFrame) -> dict:
    """Compute distributional summary of public CMS provider claim totals (single shuffled column)."""
    clms = df["tot_clms"].dropna().to_numpy(dtype=float)
    clms = clms[clms > 0]
    return {
        "n_providers": int(len(clms)),
        "mean_claims": float(np.mean(clms)),
        "median_claims": float(np.median(clms)),
        "p90_claims": float(np.percentile(clms, 90)),
        "p99_claims": float(np.percentile(clms, 99)),
        "iqr_claims": float(np.percentile(clms, 75) - np.percentile(clms, 25)),
        "log_claims_mean": float(np.mean(np.log(clms))),
        "log_claims_sd": float(np.std(np.log(clms), ddof=1)),
    }


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parent.parent / "data"
    df = fetch_cms_oncology_providers(out_dir, max_per_specialty=15000)
    summary = compute_cms_empirical_summary(df)
    print(json.dumps(summary, indent=2))
