# Data Dictionary — `data/cms_2022_2024_oncology_v3_anonymized.csv`

- **Rows:** `12,434` U.S. Medicare Part D physicians (`8,888` Hematology-Oncology; `3,546` Medical Oncology)
- **Columns:** `104`
- **Source:** Exclusively public U.S. federal CMS Medicare Part D Prescriber Public Use Files (2022–2024) and CMS Open Payments General Payment Files (2022–2024); see `data/cms_2022_2024_openpayments_v2_provenance.json` for exact API dataset UUIDs and SHA-256 checksums.
- **Privacy / Governance Classification:** **Pseudonymized public federal data** (direct NPIs, names, cities, and ZIP codes removed in RAM prior to disk serialization; rows remain potentially re-linkable to public CMS files via unique 2022 claim and cost profiles). Zero patient-level data or PHI.

## Column Groups

### 1. Identifier & 2022 Pre-Launch Provider Features (19 Base Features)
| Column(s) | Type | Description |
|---|---|---|
| `anon_hcp_id` | string | Sequential pseudonym (`HCP_00001`–`HCP_12434`); no NPIs stored |
| `is_hem_onc` | binary (0/1) | 1 = Hematology-Oncology; 0 = Medical Oncology |
| `tot_clms_2022`, `log_tot_clms_2022` | float | Total 2022 Medicare Part D claims and `log1p(tot_clms_2022)` |
| `tot_cst_2022`, `log_tot_cst_2022` | float | Total 2022 Medicare Part D drug cost (USD) and `log1p` |
| `log_cost_per_claim_2022` | float | `log1p(tot_cst_2022 / max(tot_clms_2022, 1))` |
| `brnd_share_2022`, `brnd_unmasked_2022` | float / binary | Share of 2022 claims for branded drugs and CMS non-suppression indicator |
| `fills_per_claim_2022`, `clms_per_bene_2022` | float | Mean 30-day fills per claim and claims per Part D beneficiary (2022) |
| `bene_avg_age_2022`, `bene_risk_score_2022`, `bene_dual_share_2022`, `bene_feml_share_2022` | float | 2022 beneficiary panel demographics & HCC risk score |
| `state_onc_density` | float | Number of cohort oncologists in provider's state (scaled) |
| `anchor_breadth_2022`, `anchor_log_clms_2022` | int / float | Count of distinct 2022 anchor oral targeted drugs prescribed (0–4) and `log1p` sum |
| `anc_egfr_clms`, `anc_cdk46_clms`, `anc_parp_clms`, `anc_arpi_clms` | float | 2022 Medicare Part D claims for the 4 anchor drugs: **Osimertinib** (EGFR), **Abemaciclib** (CDK4/6), **Olaparib** (PARP), **Enzalutamide** (ARPI) |

### 2. Disjoint 2022 Established Standard-of-Care (SoC) Tumor-Volume Sums (4 Additional ML Features = 23 Total)
Strictly disjoint from all 2022 training analogs (`A1–A4`) and all 2023–2024 targets (`T1–T8`):
| Column(s) | Included 2022 Established Oral SoC Drugs (19 Total) |
|---|---|
| `soc_hem_2022`, `log_soc_hem_2022` | Ibrutinib, Acalabrutinib, Venetoclax, Ruxolitinib Phosphate, Lenalidomide, Imatinib Mesylate (6 drugs) |
| `soc_breast_2022`, `log_soc_breast_2022` | Palbociclib, Ribociclib Succinate, Anastrozole, Letrozole, Exemestane (5 drugs) |
| `soc_nsclc_2022`, `log_soc_nsclc_2022` | Alectinib Hcl, Erlotinib Hcl, Crizotinib, Lorlatinib (4 drugs) |
| `soc_gi_2022`, `log_soc_gi_2022` | Capecitabine, Regorafenib, Trifluridine/Tipiracil Hcl, Lenvatinib Mesylate (4 drugs) |

### 3. 2022 Historical Analog Labels (`A1–A4`)
Each analog (`A1_hem_btk` = Zanubrutinib, `A2_nsclc_kras` = Sotorasib, `A3_breast_pi3k` = Alpelisib, `A4_solid_her2` = Tucatinib) includes `*_adopt` (binary >= 11 Medicare claims in 2022), `*_clms` (2022 claims), and `*_cst` (2022 drug cost).

### 4. 2023–2024 Target Launch Outcomes (`T1–T6` Primary + `T7–T8` Exploratory)
All 8 targets were verified to have **0 publicly visible 2022 CMS Part D records** (i.e., `< 11` Medicare claims under CMS privacy suppression):
- Primary 6 (`895` total adopter observations): `T1_hem_btk_launch` (Pirtobrutinib, FDA 2023-01-27), `T2_nsclc_kras_launch` (Adagrasib, FDA 2022-12-12), `T3_breast_akt_launch` (Capivasertib, FDA 2023-11-16), `T4_breast_esr1_launch` (Elacestrant Hcl, FDA 2023-01-27), `T5_hem_jak_launch` (Momelotinib Dihydrochloride, FDA 2023-09-15), `T6_crc_tki_launch` (Fruquintinib, FDA 2023-11-08).
- Exploratory small-sample novel-tumor 2: `T7_desmoid_gsi_launch` (Nirogacestat Hydrobromide, FDA 2023-11-27, `n=13`), `T8_cca_fgfr_launch` (Futibatinib, FDA 2022-09-30, `n=14`).

### 5. CMS Open Payments Linkage (`op22_*`, `op2324_*`)
Across the 10 primary study drugs (`A1–A4` in 2022; `T1–T6` in 2023–2024), **`78,253` raw CMS Open Payments API records** (`24,803` in 2022; `53,450` in 2023–2024) were queried; **`39,420` records (`50.4%`)** matched NPIs inside the `N = 12,434` Medicare Part D Hematology-Oncology / Medical Oncology cohort (`13,026` in 2022; `26,394` in 2023–2024), while `38,833` records belonged to non-cohort specialties (e.g., internal medicine, NP/PA, pharmacists) or physicians without 2022 Part D records. For each drug: `*_any` (binary >= 1 transfer), `*_cnt` (record count), `*_usd` (total USD), `*_meal` (Food & Beverage count).
