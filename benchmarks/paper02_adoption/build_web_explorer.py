"""Generate the self-contained public interactive Oncology Early-Adopter Benchmark Explorer.

Reads all verified federal Medicare Part D / FDA CDER / Open Payments benchmark CSVs
from benchmarks/paper02_adoption/results/ and compiles a zero-dependency interactive
web application at docs/index.html (served live via GitHub Pages).
"""

from __future__ import annotations

import json
import os
import pandas as pd

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES_DIR = os.path.join(REPO_ROOT, "benchmarks", "paper02_adoption", "results")
OUT_HTML = os.path.join(REPO_ROOT, "docs", "index.html")


def load_payload() -> dict:
    s2_launches = pd.read_csv(os.path.join(RES_DIR, "s2_launches.csv"))
    s2_perf = pd.read_csv(os.path.join(RES_DIR, "s2_performance.csv"))
    s2_summary = pd.read_csv(os.path.join(RES_DIR, "s2_summary.csv"))
    s2_list = pd.read_csv(os.path.join(RES_DIR, "s2_list_size.csv"))
    within_vol = pd.read_csv(os.path.join(RES_DIR, "within_volume.csv"))

    # Replace NaN with None for strict JSON serialization
    def clean(df: pd.DataFrame) -> list[dict]:
        return json.loads(df.to_json(orient="records"))

    return {
        "launches": clean(s2_launches),
        "performance": clean(s2_perf),
        "summary": clean(s2_summary),
        "list_size": clean(s2_list),
        "within_volume": clean(within_vol),
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Oncology Early-Adopter Benchmark Explorer | Healthcare Decision Intelligence (hdi.adoption)</title>
<meta name="description" content="Interactive public benchmark of 33 FDA oral cancer drug launches across 15,480 U.S. Medicare Part D oncologists (2013–2024). Part of the Healthcare Decision Intelligence (HDI) open-source framework." />
<style>
  :root {
    --bg: #f8fafc;
    --surface: #ffffff;
    --surface-2: #f1f5f9;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #475569;
    --subtle: #64748b;
    --teal: #0f766e;
    --teal-soft: #ccfbf1;
    --teal-dark: #115e59;
    --blue: #1d4ed8;
    --blue-soft: #dbeafe;
    --amber: #b45309;
    --amber-soft: #fef3c7;
    --rose: #be123c;
    --rose-soft: #ffe4e6;
    --slate: #475569;
    --radius: 12px;
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.55;
    -webkit-font-smoothing: antialiased;
  }
  a { color: var(--teal); text-decoration: none; }
  a:hover { text-decoration: underline; }
  .num { font-variant-numeric: tabular-nums; }

  /* Header */
  header {
    background: linear-gradient(135deg, #0f172a 0%, #134e4a 100%);
    color: #f8fafc;
    padding: 32px 24px 28px;
    border-bottom: 1px solid rgba(255,255,255,0.08);
  }
  .container { max-width: 1180px; margin: 0 auto; }
  .eyebrow {
    display: inline-flex; align-items: center; gap: 8px;
    font-size: 12px; font-weight: 600; letter-spacing: 0.06em; text-transform: uppercase;
    color: #99f6e4; background: rgba(15, 118, 110, 0.35);
    border: 1px solid rgba(153, 246, 228, 0.25);
    padding: 4px 10px; border-radius: 999px; margin-bottom: 12px;
  }
  h1 {
    margin: 0 0 10px;
    font-size: clamp(24px, 3vw, 34px);
    font-weight: 750;
    letter-spacing: -0.02em;
    line-height: 1.18;
  }
  .subtitle {
    margin: 0 0 18px;
    max-width: 820px;
    color: #cbd5e1;
    font-size: 15px;
  }
  .badge-row {
    display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
  }
  .pill-link {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12.5px; font-weight: 600;
    color: #f8fafc; background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.18);
    padding: 6px 12px; border-radius: 8px; transition: background 0.15s;
  }
  .pill-link:hover { background: rgba(255,255,255,0.18); text-decoration: none; }

  /* KPI Strip */
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 14px;
    margin: -20px auto 22px;
    padding: 0 24px;
    max-width: 1228px;
  }
  .kpi-card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 16px 18px;
    box-shadow: var(--shadow);
  }
  .kpi-label { font-size: 12px; font-weight: 600; color: var(--subtle); text-transform: uppercase; letter-spacing: 0.04em; }
  .kpi-value { font-size: 28px; font-weight: 800; color: var(--text); margin: 4px 0 2px; letter-spacing: -0.02em; }
  .kpi-value.teal { color: var(--teal); }
  .kpi-sub { font-size: 12.5px; color: var(--muted); }

  /* Main & Tabs */
  main { padding: 0 24px 48px; }
  .tabs {
    display: flex; flex-wrap: wrap; gap: 6px;
    border-bottom: 1px solid var(--border);
    margin-bottom: 20px;
  }
  .tab-btn {
    appearance: none; background: transparent; border: none;
    padding: 11px 16px; font-size: 14px; font-weight: 600;
    color: var(--muted); cursor: pointer;
    border-bottom: 2px solid transparent; margin-bottom: -1px;
    transition: color 0.15s, border-color 0.15s;
  }
  .tab-btn:hover { color: var(--text); }
  .tab-btn.active { color: var(--teal); border-bottom-color: var(--teal); }
  .tab-panel { display: none; }
  .tab-panel.active { display: block; }

  /* Cards & Controls */
  .card {
    background: var(--surface);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    padding: 20px 22px;
    box-shadow: var(--shadow);
    margin-bottom: 18px;
  }
  .card h2 { margin: 0 0 6px; font-size: 18px; font-weight: 700; letter-spacing: -0.01em; }
  .card p.desc { margin: 0 0 16px; font-size: 13.5px; color: var(--muted); }

  .controls {
    display: flex; flex-wrap: wrap; gap: 12px; align-items: flex-end;
    margin-bottom: 16px; padding: 12px 14px;
    background: var(--surface-2); border-radius: 10px;
  }
  .ctrl-group { display: flex; flex-direction: column; gap: 4px; }
  .ctrl-group label { font-size: 11.5px; font-weight: 700; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  select, input[type="text"], input[type="number"] {
    padding: 7px 11px; border: 1px solid #cbd5e1; border-radius: 8px;
    font-size: 13.5px; background: #fff; color: var(--text);
    min-width: 150px;
  }
  .seg-group { display: inline-flex; background: #e2e8f0; border-radius: 8px; padding: 3px; gap: 2px; }
  .seg-btn {
    border: none; background: transparent; padding: 6px 12px; border-radius: 6px;
    font-size: 13px; font-weight: 600; color: var(--muted); cursor: pointer;
  }
  .seg-btn.active { background: #fff; color: var(--text); box-shadow: 0 1px 2px rgba(0,0,0,0.08); }
  .btn-primary {
    border: none; background: var(--teal); color: #fff; font-weight: 600;
    padding: 8px 14px; border-radius: 8px; font-size: 13px; cursor: pointer;
  }
  .btn-primary:hover { background: var(--teal-dark); }

  /* Two-column layout */
  .two-col { display: grid; grid-template-columns: 1.35fr 1fr; gap: 18px; }
  @media (max-width: 900px) { .two-col { grid-template-columns: 1fr; } }

  /* Tables */
  .table-wrap { overflow-x: auto; }
  table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
  th {
    text-align: left; font-size: 11.5px; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.04em; color: var(--subtle);
    padding: 10px 10px; border-bottom: 2px solid var(--border);
    cursor: pointer; user-select: none; white-space: nowrap;
  }
  th:hover { color: var(--text); }
  td { padding: 9px 10px; border-bottom: 1px solid var(--border); }
  tr:hover td { background: #f8fafc; }
  tr.selected td { background: #f0fdfa; }

  .tag {
    display: inline-block; padding: 2px 8px; border-radius: 999px;
    font-size: 11.5px; font-weight: 600; text-transform: capitalize;
  }
  .tag-teal { background: var(--teal-soft); color: var(--teal-dark); }
  .tag-blue { background: var(--blue-soft); color: #1e40af; }
  .tag-amber { background: var(--amber-soft); color: #92400e; }
  .tag-rose { background: var(--rose-soft); color: #9f1239; }
  .tag-slate { background: #e2e8f0; color: #334155; }

  .callout {
    background: #f0fdfa; border-left: 4px solid var(--teal);
    padding: 12px 14px; border-radius: 0 8px 8px 0;
    font-size: 13.5px; color: #134e4a; margin-top: 12px;
  }

  /* SVG Chart container */
  .chart-box { width: 100%; overflow-x: auto; position: relative; }
  svg { display: block; max-width: 100%; height: auto; }
  .tooltip {
    position: fixed; pointer-events: none; z-index: 100;
    background: #0f172a; color: #f8fafc; padding: 8px 11px;
    border-radius: 8px; font-size: 12.5px; line-height: 1.45;
    box-shadow: 0 8px 20px rgba(0,0,0,0.22);
    opacity: 0; transition: opacity 0.1s; max-width: 280px;
  }

  /* Code / BibTeX */
  pre {
    background: #0f172a; color: #e2e8f0; padding: 14px 16px; border-radius: 10px;
    overflow-x: auto; font-size: 12.5px; line-height: 1.5; margin: 10px 0 0;
  }
  footer {
    border-top: 1px solid var(--border); padding: 20px 24px;
    color: var(--subtle); font-size: 12.5px; text-align: center;
  }
</style>
</head>
<body>

<header>
  <div class="container">
    <div class="eyebrow">Healthcare Decision Intelligence (HDI) · Module 04 · Public Federal Data</div>
    <h1>Oncology Early-Adopter Benchmark Explorer</h1>
    <p class="subtitle">
      Interactive empirical benchmark of <strong>33 FDA-approved oral cancer drug launches (2015–2023)</strong> across
      <strong>15,480 U.S. Medicare Part D oncologists</strong> (2013–2024) and <strong>CMS Open Payments</strong> (2014–2022).
      Tests whether complex multi-dimension composite scores or machine-learning models outperform a simple prior same-cancer prescribing count.
    </p>
    <div class="badge-row">
      <a class="pill-link" href="https://github.com/SabyasachiMS/healthcare-decision-intelligence" target="_blank" rel="noopener">GitHub Repository (hdi v0.7.0)</a>
      <a class="pill-link" href="https://doi.org/10.5281/zenodo.25849325" target="_blank" rel="noopener">Software DOI: 10.5281/zenodo.25849325</a>
      <a class="pill-link" href="https://doi.org/10.5281/zenodo.25780251" target="_blank" rel="noopener">White Paper DOI: 10.5281/zenodo.25780251</a>
      <a class="pill-link" href="https://orcid.org/0009-0005-8971-8469" target="_blank" rel="noopener">ORCID: 0009-0005-8971-8469</a>
    </div>
  </div>
</header>

<section class="kpi-grid" id="kpiGrid"></section>

<main class="container">
  <nav class="tabs" role="tablist">
    <button class="tab-btn active" data-tab="benchmark">1. Model Benchmark &amp; 95% CIs</button>
    <button class="tab-btn" data-tab="launches">2. Launch-by-Launch Explorer (33 Drugs)</button>
    <button class="tab-btn" data-tab="simulator">3. Outreach Capacity Simulator</button>
    <button class="tab-btn" data-tab="diagnostics">4. Within-Volume &amp; FDA Funnel (68 NMEs)</button>
    <button class="tab-btn" data-tab="reproduce">5. Cite &amp; Reproduce</button>
  </nav>

  <!-- TAB 1 -->
  <section id="tab-benchmark" class="tab-panel active">
    <div class="card">
      <h2>Simple Same-Cancer Prescribing vs. Composite Scores &amp; Machine Learning</h2>
      <p class="desc">
        Two-way physician + launch cluster-bootstrap estimates across unselected Stage 2 oncology launches (primary) or all eligible launches.
        Hover any bar or interval to inspect exact 95% confidence bounds.
      </p>
      <div class="controls">
        <div class="ctrl-group">
          <label>Launch Set</label>
          <div class="seg-group" id="setToggle">
            <button class="seg-btn active" data-val="new launches (main)">29 Unselected Stage 2 (Primary)</button>
            <button class="seg-btn" data-val="all launches">All Eligible Launches (33)</button>
          </div>
        </div>
        <div class="ctrl-group">
          <label>Metric</label>
          <div class="seg-group" id="metricToggle">
            <button class="seg-btn active" data-val="capture">Top-5% Adopter Capture (%)</button>
            <button class="seg-btn" data-val="diff_capture">Paired Diff vs. Simple Rule (pp)</button>
            <button class="seg-btn" data-val="precision">Top-5% Precision (%)</button>
          </div>
        </div>
      </div>
      <div class="chart-box" id="forestChart"></div>
      <div class="callout" id="benchmarkCallout"></div>
    </div>
  </section>

  <!-- TAB 2 -->
  <section id="tab-launches" class="tab-panel">
    <div class="card">
      <h2>Launch-by-Launch Head-to-Head Comparison (33 Eligible FDA Oral Oncology Launches)</h2>
      <p class="desc">
        Compare any two ranking rules across all 33 eligible launches. Click any dot in the scatter plot or row in the table to inspect that drug's complete performance profile.
      </p>
      <div class="controls">
        <div class="ctrl-group">
          <label>Cancer Type</label>
          <select id="cancerFilter"></select>
        </div>
        <div class="ctrl-group">
          <label>Compare Rule (Y-Axis)</label>
          <select id="ruleY"></select>
        </div>
        <div class="ctrl-group">
          <label>Baseline Rule (X-Axis)</label>
          <select id="ruleX"></select>
        </div>
        <div class="ctrl-group">
          <label>Metric</label>
          <select id="launchMetric">
            <option value="capture">Top-5% Capture (%)</option>
            <option value="precision">Top-5% Precision (%)</option>
            <option value="auc">ROC-AUC</option>
            <option value="average_precision">PR-AUC / Avg Precision (%)</option>
          </select>
        </div>
        <div class="ctrl-group">
          <label>Search Drug</label>
          <input type="text" id="drugSearch" placeholder="e.g. palbociclib, sotorasib..." />
        </div>
        <div class="ctrl-group">
          <label>&nbsp;</label>
          <button class="btn-primary" id="exportCsvBtn">Download Filtered CSV</button>
        </div>
      </div>

      <div class="two-col">
        <div>
          <div class="chart-box" id="scatterChart"></div>
          <div class="callout" id="scatterSummary"></div>
        </div>
        <div id="drugDetailCard" class="card" style="margin-bottom:0; background:#f8fafc;"></div>
      </div>
    </div>

    <div class="card">
      <h2>Filtered Launch Table</h2>
      <div class="table-wrap">
        <table id="launchTable">
          <thead>
            <tr>
              <th data-sort="drug">Drug</th>
              <th data-sort="approval_year">Year</th>
              <th data-sort="cancer">Cancer</th>
              <th data-sort="adopters" class="num">Early Adopters</th>
              <th data-sort="valY" class="num" id="thRuleY">Rule Y</th>
              <th data-sort="valX" class="num" id="thRuleX">Rule X</th>
              <th data-sort="diff" class="num">Diff (Y − X)</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 3 -->
  <section id="tab-simulator" class="tab-panel">
    <div class="card">
      <h2>Interactive Outreach Capacity &amp; List-Size Simulator</h2>
      <p class="desc">
        Explore how much of the early-adopter population is captured when an oncology medical-education or safety-monitoring team can reach only the top 1%, 2%, 5%, 10%, or 20% of U.S. oncologists (Stage 2 primary benchmark, 29 launches).
      </p>
      <div class="controls">
        <div class="ctrl-group">
          <label>Outreach Capacity (% of Oncologists)</label>
          <div class="seg-group" id="listShareToggle">
            <button class="seg-btn" data-val="1">Top 1%</button>
            <button class="seg-btn" data-val="2">Top 2%</button>
            <button class="seg-btn active" data-val="5">Top 5%</button>
            <button class="seg-btn" data-val="10">Top 10%</button>
            <button class="seg-btn" data-val="20">Top 20%</button>
          </div>
        </div>
        <div class="ctrl-group">
          <label>Target Oncologist Pool</label>
          <input type="number" id="simPool" value="15480" min="500" max="50000" step="100" />
        </div>
        <div class="ctrl-group">
          <label>Expected Early Adopters</label>
          <input type="number" id="simAdopters" value="250" min="10" max="5000" step="10" />
        </div>
      </div>
      <div class="two-col">
        <div class="chart-box" id="listSizeChart"></div>
        <div id="simBreakdown"></div>
      </div>
    </div>
  </section>

  <!-- TAB 4 -->
  <section id="tab-diagnostics" class="tab-panel">
    <div class="card">
      <h2>Within-Volume Quintile Diagnostic (Does Complexity Add Signal Inside Fixed Volume Tiers?)</h2>
      <p class="desc">
        Within each quintile of prior prescribing volume across the 5 Stage 1 launches, mean ROC-AUC stays close to 0.50–0.60, showing why weighting extra payment/breadth features dilutes rather than sharpens same-cancer prescribing signal.
      </p>
      <div class="controls">
        <div class="ctrl-group">
          <label>Select Stage 1 Launch</label>
          <select id="wvDrugSelect"></select>
        </div>
      </div>
      <div class="chart-box" id="wvChart"></div>
    </div>

    <div class="card">
      <h2>Complete FDA CDER 2015–2023 Oral Oncology Screening Ledger (68 NMEs)</h2>
      <p class="desc">
        Every public FDA novel oral cancer drug approved 2015–2023 evaluated under the pre-locked Stage 2 protocol, with transparent inclusion/exclusion status.
      </p>
      <div class="controls">
        <div class="ctrl-group">
          <label>Filter by Status</label>
          <div class="seg-group" id="statusToggle">
            <button class="seg-btn active" data-val="all">All (68)</button>
            <button class="seg-btn" data-val="eligible">Eligible (33)</button>
            <button class="seg-btn" data-val="too few adopters">Too Few Adopters (18)</button>
            <button class="seg-btn" data-val="no older oral drug in use">No Prior Oral Drug (17)</button>
          </div>
        </div>
      </div>
      <div class="table-wrap">
        <table id="fdaTable">
          <thead>
            <tr>
              <th>Drug</th>
              <th>Year</th>
              <th>Cancer Type</th>
              <th class="num">Eligible Physicians</th>
              <th class="num">Same-Cancer Prescribers</th>
              <th class="num">Early Adopters</th>
              <th>Protocol Status</th>
            </tr>
          </thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- TAB 5 -->
  <section id="tab-reproduce" class="tab-panel">
    <div class="card">
      <h2>Reproduce in Python (`hdi.adoption`)</h2>
      <p class="desc">
        All results displayed in this explorer are generated directly from public U.S. federal datasets (CMS Medicare Part D Prescribers 2013–2024, CMS Open Payments 2014–2022, FDA CDER Novel Drug Approvals 2015–2023) with zero proprietary or patient-level (PHI) data.
      </p>
      <pre><code>git clone https://github.com/SabyasachiMS/healthcare-decision-intelligence.git
cd healthcare-decision-intelligence
pip install -e ".[dev]"
pytest -v tests/test_hdi_adoption.py</code></pre>
      <h2 style="margin-top:20px;">Citation (BibTeX)</h2>
      <pre id="bibtexBlock"><code>@software{das_choudhury_2026_hdi_v070,
  author       = {Das Choudhury, Sabyasachi},
  title        = {Healthcare Decision Intelligence (HDI): Open-Source Python Framework for Healthcare Decision Science (v0.7.0)},
  year         = 2026,
  version      = {0.7.0},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25849325},
  url          = {https://doi.org/10.5281/zenodo.25849325}
}

@techreport{das_choudhury_2026_oncology_adoption_wp,
  author       = {Das Choudhury, Sabyasachi},
  title        = {When Simple Beats Complex in Oncology Launch Analytics: Evidence From 33 FDA Oral Cancer Drug Launches in U.S. Medicare Part D},
  year         = 2026,
  institution  = {Georgia Institute of Technology},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25780251},
  url          = {https://doi.org/10.5281/zenodo.25780251}
}</code></pre>
      <div style="margin-top:12px;">
        <button class="btn-primary" id="copyBibBtn">Copy BibTeX</button>
      </div>
    </div>
  </section>
</main>

<footer>
  <div class="container">
    <strong>Author:</strong> Sabyasachi Das Choudhury · Georgia Institute of Technology, Atlanta, GA, USA ·
    <a href="https://orcid.org/0009-0005-8971-8469" target="_blank" rel="noopener">ORCID 0009-0005-8971-8469</a> ·
    MIT License · 100% Public Federal CMS Medicare Part D, Open Payments &amp; FDA CDER Data (Zero PHI / Zero Proprietary Data).
  </div>
</footer>

<div class="tooltip" id="tooltip"></div>

<script>
const DATA = __DATA_JSON__;

const RULE_LABELS = {
  same_cancer_volume: "Same-Cancer Prescribing (Simple Rule)",
  same_cancer_specialty: "Same-Cancer + Oncology Specialty",
  trained_model: "Trained Ridge-Logistic ML (Prior Launches)",
  framework: "3-Dimension Composite Score (EAP)",
  framework_planned_weights: "Composite (Planned Weights)",
  equal_weights: "Composite (Equal Weights)",
  framework_no_payments: "Composite (No Open Payments)",
  total_volume: "Total Oncology Prescribing Volume",
  new_drug_count: "Prior New-Drug Count Only",
};

const RULE_COLORS = {
  same_cancer_volume: "#0f766e",
  same_cancer_specialty: "#0d9488",
  trained_model: "#1d4ed8",
  framework: "#b45309",
  framework_planned_weights: "#d97706",
  equal_weights: "#64748b",
  framework_no_payments: "#7c3aed",
  total_volume: "#be123c",
  new_drug_count: "#94a3b8",
};

const tip = document.getElementById("tooltip");
function showTip(evt, html) {
  tip.innerHTML = html;
  tip.style.opacity = "1";
  const x = Math.min(window.innerWidth - 300, evt.clientX + 14);
  const y = Math.min(window.innerHeight - 120, evt.clientY + 14);
  tip.style.left = Math.max(10, x) + "px";
  tip.style.top = Math.max(10, y) + "px";
}
function hideTip() { tip.style.opacity = "0"; }

// Populate KPI Strip dynamically from s2_summary.csv & s2_launches.csv
function renderKPIs() {
  const mainCap = DATA.summary.find(d => d.set === "new launches (main)" && d.rule === "same_cancer_volume" && d.measure === "capture");
  const compDiff = DATA.summary.find(d => d.set === "new launches (main)" && d.rule === "framework" && d.measure === "diff_capture");
  const mlDiff = DATA.summary.find(d => d.set === "new launches (main)" && d.rule === "trained_model" && d.measure === "diff_capture");
  const eligible = DATA.launches.filter(d => d.status === "eligible");
  const cancers = new Set(eligible.map(d => d.cancer)).size;

  // Count how many launches same_cancer_volume beats framework on capture
  const perfByDrug = {};
  DATA.performance.forEach(p => {
    (perfByDrug[p.drug] ||= {})[p.rule] = p;
  });
  let winsVsComp = 0, totalComp = 0;
  Object.values(perfByDrug).forEach(m => {
    if (m.same_cancer_volume && m.framework) {
      totalComp++;
      if (m.same_cancer_volume.capture > m.framework.capture) winsVsComp++;
    }
  });

  const kpis = [
    { label: "Top-5% Capture (Simple Rule)", value: mainCap.value.toFixed(1) + "%", sub: `95% CI: ${mainCap.low.toFixed(1)}%–${mainCap.high.toFixed(1)}% (~${(mainCap.value/5).toFixed(1)}× chance)`, cls: "teal" },
    { label: "Advantage vs. 3-Dim Composite", value: "+" + Math.abs(compDiff.value).toFixed(1) + " pp", sub: `Wins ${winsVsComp}/${totalComp} eligible launches (p < 0.001)`, cls: "" },
    { label: "Advantage vs. Ridge-Logistic ML", value: "+" + Math.abs(mlDiff.value).toFixed(1) + " pp", sub: `95% CI: +${Math.abs(mlDiff.high).toFixed(1)} to +${Math.abs(mlDiff.low).toFixed(1)} pp`, cls: "" },
    { label: "Federal Evidence Scope", value: mainCap.physicians.toLocaleString(), sub: `U.S. oncologists · ${eligible.length} launches · ${cancers} cancer types`, cls: "" },
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(k => `
    <div class="kpi-card">
      <div class="kpi-label">${k.label}</div>
      <div class="kpi-value num ${k.cls}">${k.value}</div>
      <div class="kpi-sub">${k.sub}</div>
    </div>
  `).join("");
}

// Tabs
document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach(p => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

// ================= TAB 1: FOREST CHART =================
let activeSet = "new launches (main)";
let activeMetric = "capture";

function renderForest() {
  const rows = DATA.summary
    .filter(d => d.set === activeSet && d.measure === activeMetric)
    .sort((a, b) => b.value - a.value);

  const W = 860, rowH = 38, padL = 290, padR = 95, padT = 24, padB = 38;
  const H = padT + rows.length * rowH + padB;

  const vals = rows.flatMap(r => [r.low, r.high, r.value, 0]);
  const minV = activeMetric === "diff_capture" ? Math.min(-30, Math.floor(Math.min(...vals) - 2)) : 0;
  const maxV = activeMetric === "diff_capture" ? Math.max(4, Math.ceil(Math.max(...vals) + 2)) : Math.ceil(Math.max(...vals) * 1.12);
  const scaleX = v => padL + ((v - minV) / (maxV - minV)) * (W - padL - padR);

  let ticks = [];
  const step = activeMetric === "precision" ? 2 : (activeMetric === "diff_capture" ? 5 : 10);
  for (let t = Math.ceil(minV / step) * step; t <= maxV; t += step) ticks.push(t);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  // Grid lines
  ticks.forEach(t => {
    const x = scaleX(t);
    const isZero = t === 0;
    svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H - padB}" stroke="${isZero ? '#64748b' : '#e2e8f0'}" stroke-width="${isZero ? 1.5 : 1}" ${isZero ? 'stroke-dasharray="4,3"' : ''}/>`;
    svg += `<text x="${x}" y="${H - 12}" text-anchor="middle" font-size="11.5" fill="#64748b">${t}${activeMetric === 'diff_capture' ? ' pp' : '%'}</text>`;
  });

  rows.forEach((r, i) => {
    const y = padT + i * rowH + rowH / 2;
    const xVal = scaleX(r.value);
    const xLo = scaleX(r.low);
    const xHi = scaleX(r.high);
    const col = RULE_COLORS[r.rule] || "#475569";
    const label = RULE_LABELS[r.rule] || r.rule;

    svg += `<text x="${padL - 12}" y="${y + 4}" text-anchor="end" font-size="12.5" font-weight="${r.rule === 'same_cancer_volume' ? 700 : 500}" fill="#0f172a">${label}</text>`;

    if (activeMetric !== "diff_capture") {
      svg += `<rect x="${scaleX(0)}" y="${y - 9}" width="${Math.max(1, xVal - scaleX(0))}" height="18" rx="4" fill="${col}" fill-opacity="0.18"/>`;
    }
    svg += `<line x1="${xLo}" y1="${y}" x2="${xHi}" y2="${y}" stroke="${col}" stroke-width="2.5"/>`;
    svg += `<line x1="${xLo}" y1="${y - 5}" x2="${xLo}" y2="${y + 5}" stroke="${col}" stroke-width="2"/>`;
    svg += `<line x1="${xHi}" y1="${y - 5}" x2="${xHi}" y2="${y + 5}" stroke="${col}" stroke-width="2"/>`;
    svg += `<circle class="f-dot" data-idx="${i}" cx="${xVal}" cy="${y}" r="5.5" fill="${col}" stroke="#fff" stroke-width="1.5" style="cursor:pointer"/>`;
    const suffix = activeMetric === "diff_capture" ? " pp" : "%";
    const sign = activeMetric === "diff_capture" && r.value > 0 ? "+" : "";
    svg += `<text x="${W - padR + 10}" y="${y + 4}" font-size="12.5" font-weight="700" fill="${col}">${sign}${r.value.toFixed(1)}${suffix}</text>`;
  });
  svg += `</svg>`;
  const box = document.getElementById("forestChart");
  box.innerHTML = svg;

  box.querySelectorAll(".f-dot").forEach(el => {
    const r = rows[+el.dataset.idx];
    el.addEventListener("mousemove", e => {
      const unit = activeMetric === "diff_capture" ? " pp" : "%";
      showTip(e, `<strong>${RULE_LABELS[r.rule] || r.rule}</strong><br/>Estimate: <b>${r.value.toFixed(2)}${unit}</b><br/>95% Bootstrap CI: [${r.low.toFixed(2)}, ${r.high.toFixed(2)}]${unit}<br/>Launches: ${r.launches} · Physicians: ${r.physicians.toLocaleString()}`);
    });
    el.addEventListener("mouseleave", hideTip);
  });

  const leader = rows[0];
  document.getElementById("benchmarkCallout").innerHTML =
    activeMetric === "diff_capture"
      ? `<strong>Takeaway:</strong> Negative values indicate fewer early adopters captured than the simple <em>Same-Cancer Prescribing</em> rule. Every composite score, total-volume rule, and the historically trained Ridge-Logistic ML model has a 95% CI strictly below zero.`
      : `<strong>Takeaway:</strong> Across <strong>${leader.launches} launches</strong> (${leader.physicians.toLocaleString()} U.S. oncologists), <strong>${RULE_LABELS[leader.rule]}</strong> leads at <strong>${leader.value.toFixed(1)}%</strong> (95% CI: ${leader.low.toFixed(1)}%–${leader.high.toFixed(1)}%). Adding Open Payments or multi-dimension composite weights consistently degrades top-5% capture.`;
}

document.querySelectorAll("#setToggle .seg-btn").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#setToggle .seg-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  activeSet = b.dataset.val;
  renderForest();
}));
document.querySelectorAll("#metricToggle .seg-btn").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#metricToggle .seg-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  activeMetric = b.dataset.val;
  renderForest();
}));

// ================= TAB 2: LAUNCH EXPLORER =================
let sortCol = "diff", sortAsc = false;
let selectedDrug = "palbociclib";

function initLaunchControls() {
  const eligible = DATA.launches.filter(d => d.status === "eligible");
  const cancers = ["all", ...Array.from(new Set(eligible.map(d => d.cancer))).sort()];
  document.getElementById("cancerFilter").innerHTML = cancers.map(c => `<option value="${c}">${c === "all" ? "All 13 Cancer Types" : c.charAt(0).toUpperCase() + c.slice(1)}</option>`).join("");

  const rules = Object.keys(RULE_LABELS);
  const opts = rules.map(r => `<option value="${r}">${RULE_LABELS[r]}</option>`).join("");
  document.getElementById("ruleY").innerHTML = opts;
  document.getElementById("ruleX").innerHTML = opts;
  document.getElementById("ruleY").value = "same_cancer_volume";
  document.getElementById("ruleX").value = "framework";

  ["cancerFilter", "ruleY", "ruleX", "launchMetric"].forEach(id => document.getElementById(id).addEventListener("change", renderLaunchExplorer));
  document.getElementById("drugSearch").addEventListener("input", renderLaunchExplorer);

  document.querySelectorAll("#launchTable th[data-sort]").forEach(th => {
    th.addEventListener("click", () => {
      const col = th.dataset.sort;
      if (sortCol === col) sortAsc = !sortAsc; else { sortCol = col; sortAsc = false; }
      renderLaunchExplorer();
    });
  });

  document.getElementById("exportCsvBtn").addEventListener("click", () => {
    const rows = getFilteredLaunches();
    const header = ["drug", "approval_year", "cancer", "physicians", "adopters", "ruleY_value", "ruleX_value", "diff"];
    const csv = [header.join(","), ...rows.map(r => [r.drug, r.approval_year, r.cancer, r.physicians, r.adopters, r.valY.toFixed(4), r.valX.toFixed(4), r.diff.toFixed(4)].join(","))].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = "paper02_oncology_launches_filtered.csv";
    a.click();
  });
}

function getFilteredLaunches() {
  const cancer = document.getElementById("cancerFilter").value;
  const rY = document.getElementById("ruleY").value;
  const rX = document.getElementById("ruleX").value;
  const metric = document.getElementById("launchMetric").value;
  const q = document.getElementById("drugSearch").value.trim().toLowerCase();

  const perfMap = {};
  DATA.performance.forEach(p => { (perfMap[p.drug] ||= {})[p.rule] = p; });

  return DATA.launches
    .filter(d => d.status === "eligible")
    .filter(d => cancer === "all" || d.cancer === cancer)
    .filter(d => !q || d.drug.toLowerCase().includes(q) || d.cancer.toLowerCase().includes(q))
    .map(d => {
      const mY = perfMap[d.drug]?.[rY];
      const mX = perfMap[d.drug]?.[rX];
      if (!mY || !mX) return null;
      const valY = mY[metric], valX = mX[metric];
      return { ...d, valY, valX, diff: valY - valX, allRules: perfMap[d.drug] };
    })
    .filter(Boolean);
}

function renderLaunchExplorer() {
  const rY = document.getElementById("ruleY").value;
  const rX = document.getElementById("ruleX").value;
  const metric = document.getElementById("launchMetric").value;
  const isAuc = metric === "auc";
  const fmt = v => isAuc ? v.toFixed(3) : v.toFixed(1) + "%";

  document.getElementById("thRuleY").textContent = RULE_LABELS[rY].split("(")[0].trim();
  document.getElementById("thRuleX").textContent = RULE_LABELS[rX].split("(")[0].trim();

  let rows = getFilteredLaunches();
  rows.sort((a, b) => {
    const va = a[sortCol], vb = b[sortCol];
    if (typeof va === "string") return sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return sortAsc ? va - vb : vb - va;
  });

  if (rows.length && !rows.some(r => r.drug === selectedDrug)) selectedDrug = rows[0].drug;

  // Scatter plot
  const W = 540, H = 370, pL = 56, pR = 24, pT = 22, pB = 48;
  const allVals = rows.flatMap(r => [r.valX, r.valY]);
  const lo = isAuc ? Math.max(0.4, Math.min(...allVals, 0.5) - 0.04) : 0;
  const hi = isAuc ? Math.min(1.0, Math.max(...allVals, 0.9) + 0.03) : Math.max(10, Math.ceil(Math.max(...allVals, 10) * 1.08));
  const sx = v => pL + ((v - lo) / (hi - lo)) * (W - pL - pR);
  const sy = v => H - pB - ((v - lo) / (hi - lo)) * (H - pT - pB);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  // Shaded upper-left triangle (Rule Y wins)
  svg += `<polygon points="${sx(lo)},${sy(lo)} ${sx(lo)},${sy(hi)} ${sx(hi)},${sy(hi)}" fill="#0f766e" fill-opacity="0.06"/>`;
  svg += `<line x1="${sx(lo)}" y1="${sy(lo)}" x2="${sx(hi)}" y2="${sy(hi)}" stroke="#94a3b8" stroke-dasharray="5,4" stroke-width="1.5"/>`;
  svg += `<line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="#cbd5e1"/>`;
  svg += `<line x1="${pL}" y1="${pT}" x2="${pL}" y2="${H - pB}" stroke="#cbd5e1"/>`;

  for (let i = 0; i <= 4; i++) {
    const v = lo + (hi - lo) * (i / 4);
    const lbl = isAuc ? v.toFixed(2) : Math.round(v) + "%";
    svg += `<text x="${sx(v)}" y="${H - pB + 18}" text-anchor="middle" font-size="11" fill="#64748b">${lbl}</text>`;
    svg += `<text x="${pL - 8}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#64748b">${lbl}</text>`;
  }
  svg += `<text x="${(pL + W - pR)/2}" y="${H - 8}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">${RULE_LABELS[rX]}</text>`;
  svg += `<text x="15" y="${(pT + H - pB)/2}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 15 ${(pT + H - pB)/2})">${RULE_LABELS[rY]}</text>`;

  rows.forEach((r, idx) => {
    const cx = sx(r.valX), cy = sy(r.valY);
    const win = r.diff > 0;
    const isSel = r.drug === selectedDrug;
    svg += `<circle class="s-dot" data-drug="${r.drug}" cx="${cx}" cy="${cy}" r="${isSel ? 7.5 : 5.5}" fill="${win ? '#0f766e' : '#be123c'}" fill-opacity="${isSel ? 1 : 0.82}" stroke="${isSel ? '#0f172a' : '#fff'}" stroke-width="${isSel ? 2.2 : 1.2}" style="cursor:pointer"/>`;
  });
  svg += `</svg>`;
  const sBox = document.getElementById("scatterChart");
  sBox.innerHTML = svg;

  const wins = rows.filter(r => r.diff > 0).length;
  const ties = rows.filter(r => Math.abs(r.diff) < 1e-9).length;
  document.getElementById("scatterSummary").innerHTML =
    `<strong>Head-to-Head Record:</strong> <em>${RULE_LABELS[rY]}</em> beats <em>${RULE_LABELS[rX]}</em> on <strong>${wins} of ${rows.length}</strong> filtered launches${ties ? ` (${ties} tie)` : ''}. Click any point or table row to inspect drug details.`;

  sBox.querySelectorAll(".s-dot").forEach(dot => {
    const r = rows.find(x => x.drug === dot.dataset.drug);
    dot.addEventListener("mousemove", e => showTip(e, `<strong>${r.drug}</strong> (${r.approval_year}, ${r.cancer})<br/>${RULE_LABELS[rY].split("(")[0]}: <b>${fmt(r.valY)}</b><br/>${RULE_LABELS[rX].split("(")[0]}: <b>${fmt(r.valX)}</b><br/>Diff: <b>${r.diff >= 0 ? '+' : ''}${isAuc ? r.diff.toFixed(3) : r.diff.toFixed(1) + ' pp'}</b>`));
    dot.addEventListener("mouseleave", hideTip);
    dot.addEventListener("click", () => { selectedDrug = r.drug; renderLaunchExplorer(); });
  });

  // Table
  document.querySelector("#launchTable tbody").innerHTML = rows.map(r => `
    <tr class="${r.drug === selectedDrug ? 'selected' : ''}" data-drug="${r.drug}" style="cursor:pointer">
      <td><strong>${r.drug}</strong></td>
      <td class="num">${r.approval_year}</td>
      <td><span class="tag tag-slate">${r.cancer}</span></td>
      <td class="num">${r.adopters.toLocaleString()}</td>
      <td class="num"><strong>${fmt(r.valY)}</strong></td>
      <td class="num">${fmt(r.valX)}</td>
      <td class="num" style="color:${r.diff >= 0 ? '#0f766e' : '#be123c'}; font-weight:700">${r.diff >= 0 ? '+' : ''}${isAuc ? r.diff.toFixed(3) : r.diff.toFixed(1) + ' pp'}</td>
    </tr>
  `).join("");

  document.querySelectorAll("#launchTable tbody tr").forEach(tr => {
    tr.addEventListener("click", () => { selectedDrug = tr.dataset.drug; renderLaunchExplorer(); });
  });

  // Detail Card
  const sel = rows.find(r => r.drug === selectedDrug);
  const dc = document.getElementById("drugDetailCard");
  if (!sel) {
    dc.innerHTML = "<p class='desc'>No launches match the current filter.</p>";
  } else {
    const ruleRows = Object.entries(sel.allRules).sort((a, b) => b[1].capture - a[1].capture);
    dc.innerHTML = `
      <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:8px;">
        <h2 style="margin:0; text-transform:capitalize;">${sel.drug}</h2>
        <span class="tag tag-teal">${sel.cancer} · ${sel.approval_year}</span>
      </div>
      <div style="font-size:13px; color:#475569; margin-bottom:12px;">
        Eligible U.S. Oncologists: <strong>${sel.physicians.toLocaleString()}</strong> ·
        Prior Same-Cancer Prescribers: <strong>${sel.same_cancer_users.toLocaleString()}</strong> ·
        Early Adopters: <strong>${sel.adopters.toLocaleString()}</strong>
      </div>
      <table style="font-size:12.5px;">
        <thead><tr><th>Ranking Rule</th><th class="num">Top-5% Cap</th><th class="num">AUC</th><th class="num">PR-AUC</th></tr></thead>
        <tbody>
          ${ruleRows.map(([k, v]) => `
            <tr>
              <td style="font-weight:${k === 'same_cancer_volume' ? 700 : 500}; color:${k === 'same_cancer_volume' ? '#0f766e' : '#0f172a'}">${(RULE_LABELS[k] || k).split('(')[0]}</td>
              <td class="num"><strong>${v.capture.toFixed(1)}%</strong></td>
              <td class="num">${v.auc.toFixed(3)}</td>
              <td class="num">${v.average_precision.toFixed(1)}%</td>
            </tr>
          `).join("")}
        </tbody>
      </table>
    `;
  }
}

// ================= TAB 3: OUTREACH CAPACITY SIMULATOR =================
let activeListShare = 5;

function renderSimulator() {
  const pool = Math.max(100, +document.getElementById("simPool").value || 15480);
  const adopters = Math.max(10, +document.getElementById("simAdopters").value || 250);
  const reached = Math.round(pool * (activeListShare / 100));

  const rules = ["same_cancer_volume", "framework", "total_volume"];
  const W = 560, H = 340, pL = 54, pR = 26, pT = 22, pB = 46;
  const sx = x => pL + (x / 20) * (W - pL - pR);
  const sy = y => H - pB - (y / 70) * (H - pT - pB);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  [0, 10, 20, 30, 40, 50, 60, 70].forEach(y => {
    svg += `<line x1="${pL}" y1="${sy(y)}" x2="${W - pR}" y2="${sy(y)}" stroke="#e2e8f0"/>`;
    svg += `<text x="${pL - 8}" y="${sy(y) + 4}" text-anchor="end" font-size="11" fill="#64748b">${y}%</text>`;
  });
  [1, 2, 5, 10, 20].forEach(x => {
    svg += `<line x1="${sx(x)}" y1="${pT}" x2="${sx(x)}" y2="${H - pB}" stroke="${x === activeListShare ? '#0f766e' : '#f1f5f9'}" stroke-width="${x === activeListShare ? 1.8 : 1}" ${x === activeListShare ? 'stroke-dasharray="4,3"' : ''}/>`;
    svg += `<text x="${sx(x)}" y="${H - pB + 18}" text-anchor="middle" font-size="11.5" font-weight="${x === activeListShare ? 700 : 400}" fill="${x === activeListShare ? '#0f766e' : '#64748b'}">${x}%</text>`;
  });
  // Random diagonal
  svg += `<line x1="${sx(0)}" y1="${sy(0)}" x2="${sx(20)}" y2="${sy(20)}" stroke="#94a3b8" stroke-dasharray="4,4" stroke-width="1.5"/>`;
  svg += `<text x="${sx(17.5)}" y="${sy(14)}" font-size="11" fill="#64748b">Random (1×)</text>`;

  rules.forEach(rule => {
    const pts = DATA.list_size.filter(d => d.rule === rule).sort((a, b) => a.list_share - b.list_share);
    const col = RULE_COLORS[rule];
    // Shaded CI band
    const upper = pts.map(p => `${sx(p.list_share)},${sy(p.high)}`).join(" ");
    const lower = [...pts].reverse().map(p => `${sx(p.list_share)},${sy(p.low)}`).join(" ");
    svg += `<polygon points="${upper} ${lower}" fill="${col}" fill-opacity="0.13"/>`;
    // Line
    const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.list_share)},${sy(p.capture)}`).join(" ");
    svg += `<path d="${path}" fill="none" stroke="${col}" stroke-width="2.6"/>`;
    pts.forEach(p => {
      svg += `<circle class="ls-dot" data-rule="${rule}" data-share="${p.list_share}" cx="${sx(p.list_share)}" cy="${sy(p.capture)}" r="${p.list_share === activeListShare ? 6 : 4}" fill="${col}" stroke="#fff" stroke-width="1.5" style="cursor:pointer"/>`;
    });
  });

  svg += `<text x="${(pL + W - pR)/2}" y="${H - 8}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Share of U.S. Oncologists Reached (%)</text>`;
  svg += `<text x="15" y="${(pT + H - pB)/2}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155" transform="rotate(-90 15 ${(pT + H - pB)/2})">Early Adopters Captured (%)</text>`;
  svg += `</svg>`;

  const box = document.getElementById("listSizeChart");
  box.innerHTML = svg;
  box.querySelectorAll(".ls-dot").forEach(el => {
    const p = DATA.list_size.find(d => d.rule === el.dataset.rule && d.list_share === +el.dataset.share);
    el.addEventListener("mousemove", e => showTip(e, `<strong>${RULE_LABELS[p.rule]}</strong><br/>Top ${p.list_share}% list → <b>${p.capture.toFixed(1)}%</b> capture (95% CI: ${p.low.toFixed(1)}%–${p.high.toFixed(1)}%)<br/>Lift vs. Random: <b>${p.times_random.toFixed(1)}×</b><br/>Launches above random: ${p.launches_above_random}/29`));
    el.addEventListener("mouseleave", hideTip);
  });

  // Breakdown cards
  const atShare = rules.map(r => DATA.list_size.find(d => d.rule === r && d.list_share === activeListShare));
  const randReached = Math.round(adopters * (activeListShare / 100));
  document.getElementById("simBreakdown").innerHTML = `
    <div class="card" style="background:#f8fafc; margin-bottom:0;">
      <h2 style="font-size:16px;">Projected Reach at Top ${activeListShare}% (${reached.toLocaleString()} Oncologists)</h2>
      <p class="desc" style="margin-bottom:12px;">Assuming <strong>${adopters.toLocaleString()}</strong> total early adopters in a pool of ${pool.toLocaleString()} oncologists:</p>
      ${atShare.map(p => {
        const est = Math.round(adopters * p.capture / 100);
        const loN = Math.round(adopters * p.low / 100);
        const hiN = Math.round(adopters * p.high / 100);
        return `
          <div style="padding:10px 12px; background:#fff; border:1px solid #e2e8f0; border-left:4px solid ${RULE_COLORS[p.rule]}; border-radius:8px; margin-bottom:10px;">
            <div style="display:flex; justify-content:space-between; align-items:center;">
              <strong style="font-size:13.5px;">${RULE_LABELS[p.rule]}</strong>
              <span class="tag" style="background:${RULE_COLORS[p.rule]}20; color:${RULE_COLORS[p.rule]};">${p.times_random.toFixed(1)}× random</span>
            </div>
            <div class="num" style="font-size:20px; font-weight:800; margin:4px 0 2px;">${est} adopters <span style="font-size:13px; font-weight:600; color:#475569;">(${p.capture.toFixed(1)}%)</span></div>
            <div style="font-size:12px; color:#64748b;">95% CI: ${loN}–${hiN} adopters (${p.low.toFixed(1)}%–${p.high.toFixed(1)}%) · Above random in ${p.launches_above_random}/29 launches</div>
          </div>
        `;
      }).join("")}
      <div style="font-size:12.5px; color:#64748b; padding:4px 2px;">Random outreach baseline: <strong>${randReached} adopters (${activeListShare}.0%)</strong>.</div>
    </div>
  `;
}

document.querySelectorAll("#listShareToggle .seg-btn").forEach(b => b.addEventListener("click", () => {
  document.querySelectorAll("#listShareToggle .seg-btn").forEach(x => x.classList.remove("active"));
  b.classList.add("active");
  activeListShare = +b.dataset.val;
  renderSimulator();
}));
document.getElementById("simPool").addEventListener("input", renderSimulator);
document.getElementById("simAdopters").addEventListener("input", renderSimulator);

// ================= TAB 4: DIAGNOSTICS & FDA LEDGER =================
function initDiagnostics() {
  const wvDrugs = Array.from(new Set(DATA.within_volume.map(d => d.drug)));
  document.getElementById("wvDrugSelect").innerHTML = wvDrugs.map(d => `<option value="${d}">${d.charAt(0).toUpperCase() + d.slice(1)}</option>`).join("");
  document.getElementById("wvDrugSelect").addEventListener("change", renderWithinVolume);
  renderWithinVolume();
  renderFdaTable("all");
  document.querySelectorAll("#statusToggle .seg-btn").forEach(b => b.addEventListener("click", () => {
    document.querySelectorAll("#statusToggle .seg-btn").forEach(x => x.classList.remove("active"));
    b.classList.add("active");
    renderFdaTable(b.dataset.val);
  }));
}

function renderWithinVolume() {
  const drug = document.getElementById("wvDrugSelect").value;
  const sub = DATA.within_volume.filter(d => d.drug === drug);
  const rules = Array.from(new Set(sub.map(d => d.rule))).slice(0, 4);
  const W = 760, H = 290, pL = 54, pR = 200, pT = 20, pB = 42;
  const sx = q => pL + ((q - 1) / 4) * (W - pL - pR);
  const sy = v => H - pB - ((v - 0.35) / 0.45) * (H - pT - pB);

  let svg = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}">`;
  [0.4, 0.5, 0.6, 0.7, 0.8].forEach(v => {
    svg += `<line x1="${pL}" y1="${sy(v)}" x2="${W - pR}" y2="${sy(v)}" stroke="${v === 0.5 ? '#64748b' : '#e2e8f0'}" ${v === 0.5 ? 'stroke-dasharray="4,3"' : ''}/>`;
    svg += `<text x="${pL - 8}" y="${sy(v) + 4}" text-anchor="end" font-size="11" fill="#64748b">${v.toFixed(2)}</text>`;
  });
  [1, 2, 3, 4, 5].forEach(q => {
    svg += `<text x="${sx(q)}" y="${H - pB + 18}" text-anchor="middle" font-size="11.5" fill="#475569">Volume Q${q}</text>`;
  });
  rules.forEach((rule, idx) => {
    const pts = sub.filter(d => d.rule === rule && d.auc != null).sort((a, b) => a.volume_fifth - b.volume_fifth);
    const col = RULE_COLORS[rule] || ["#0f766e", "#1d4ed8", "#b45309", "#be123c"][idx % 4];
    const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${sx(p.volume_fifth)},${sy(p.auc)}`).join(" ");
    svg += `<path d="${path}" fill="none" stroke="${col}" stroke-width="2.4"/>`;
    pts.forEach(p => {
      svg += `<circle cx="${sx(p.volume_fifth)}" cy="${sy(p.auc)}" r="4.5" fill="${col}" stroke="#fff" stroke-width="1.2"/>`;
    });
    svg += `<rect x="${W - pR + 18}" y="${pT + 10 + idx * 24}" width="12" height="12" rx="3" fill="${col}"/>`;
    svg += `<text x="${W - pR + 36}" y="${pT + 20 + idx * 24}" font-size="12" fill="#334155">${(RULE_LABELS[rule] || rule).split('(')[0]}</text>`;
  });
  svg += `</svg>`;
  document.getElementById("wvChart").innerHTML = svg;
}

function renderFdaTable(status) {
  const rows = DATA.launches.filter(d => status === "all" || d.status === status);
  const tagCls = s => s === "eligible" ? "tag-teal" : (s === "too few adopters" ? "tag-amber" : "tag-slate");
  document.querySelector("#fdaTable tbody").innerHTML = rows.map(r => `
    <tr>
      <td><strong>${r.drug}</strong></td>
      <td class="num">${r.approval_year}</td>
      <td>${r.cancer}</td>
      <td class="num">${r.physicians.toLocaleString()}</td>
      <td class="num">${r.same_cancer_users.toLocaleString()}</td>
      <td class="num">${r.adopters.toLocaleString()}</td>
      <td><span class="tag ${tagCls(r.status)}">${r.status}</span></td>
    </tr>
  `).join("");
}

// Copy BibTeX
document.getElementById("copyBibBtn").addEventListener("click", () => {
  navigator.clipboard.writeText(document.getElementById("bibtexBlock").textContent).then(() => {
    const btn = document.getElementById("copyBibBtn");
    btn.textContent = "Copied!";
    setTimeout(() => btn.textContent = "Copy BibTeX", 1800);
  });
});

// Boot
renderKPIs();
renderForest();
initLaunchControls();
renderLaunchExplorer();
renderSimulator();
initDiagnostics();
</script>
</body>
</html>
"""


def main() -> None:
    payload = load_payload()
    os.makedirs(os.path.dirname(OUT_HTML), exist_ok=True)
    html = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload, separators=(",", ":")))
    with open(OUT_HTML, "w", encoding="utf-8") as fh:
        fh.write(html)
    print(f"Built {OUT_HTML} ({len(html):,} bytes)")


if __name__ == "__main__":
    main()
