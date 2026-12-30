"""Stage 2: test every eligible new oral cancer drug, 2015 to 2023, by the locked plan. Usage: python stage2_analysis.py DATA_DIR OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from . import analysis as a
from .checks import corrected, score
from .config import SPECIALTY_COST
from .stage2_config import *
RULES = ["framework", "framework_planned_weights", "framework_no_payments", "equal_weights", "total_volume", "same_cancer_volume", "same_cancer_specialty", "new_drug_count", "trained_model"]
ALIAS = {"decitabine": "decitabine/cedazuridine", "trifluridine": "trifluridine/tipiracil"}   # older products share the first word
def tidy(d):
    """Keep only the oral product in the adopter files of drugs that share a name with an older product."""
    for g, n in ALIAS.items():
        for t in (ALL[g][0], ALL[g][0] + 1):
            p = Path(d) / f"adopters_{g}_{t}.csv"; x = pd.read_csv(p, dtype=str); x[x.Gnrc_Name.str.lower().str.startswith(n)].to_csv(p, index=False)
def setup():
    a.ALIAS.update(ALIAS)
    a.LAUNCHES.clear(); a.LAUNCHES.update({d: (y, [x for x in GROUPS[g] if x != d]) for d, (y, g) in ALL.items()})
def screen(d):
    """Apply the eligibility rules in order. Uses counts of physicians only, never a score."""
    rows, keep = [], {}
    for g, (y, same) in a.LAUNCHES.items():
        b = a.load(d, y - 1); users = b[a.starts(b.drug, same)].npi.nunique() if same else 0
        r = dict(drug=g, approval_year=y, cancer=ALL[g][1], physicians=b.npi.nunique(), same_cancer_users=users)
        ad = set().union(*[set(pd.read_csv(Path(d) / f"adopters_{g}_{t}.csv", dtype={"Prscrbr_NPI": str}).Prscrbr_NPI) for t in (y, y + 1)])
        r["prescribers_any_specialty"] = len(ad); r["adopters"] = len(ad & set(b.npi))
        r["status"] = "no older oral drug in use" if users < MIN_SAME else "too few adopters" if r["adopters"] < MIN_ADOPTERS else "eligible"
        rows.append(r)
    return pd.DataFrame(rows)
def build(d, drugs, rng):
    Z = {}
    for g in drugs:
        y, same = a.LAUNCHES[g]; f, _ = a.features(d, g); P = pd.DataFrame({c: a.pct(f[c]) for c in a.FEATS}); S = pd.DataFrame(index=f.index)
        b = a.load(d, y - 1); b = b[a.starts(b.drug, same) & (b.cost / b.claims >= SPECIALTY_COST)]
        S["framework"] = score(P, corrected(P, f)); S["framework_planned_weights"] = a.eap(P, f); w = corrected(P, f); S["framework_no_payments"] = score(P, {k: w[k] for k in "BC"}); S["equal_weights"] = P.mean(axis=1)
        S["total_volume"] = f.total_volume; S["same_cancer_volume"] = f.same_cancer_volume; S["same_cancer_specialty"] = b.groupby("npi").claims.sum().reindex(f.index).fillna(0); S["new_drug_count"] = f.new_drug_count
        prior = [e for e in Z if a.LAUNCHES[e][0] + 1 < y]
        if prior:
            c = a.logit_fit(np.vstack([Z[e]["P"].to_numpy() for e in prior]), np.concatenate([Z[e]["y"] for e in prior])); S["trained_model"] = P.to_numpy() @ c[1:]
        tie = rng.permutation(len(f)); Z[g] = dict(P=P, y=f.adopt.to_numpy(), S=S, ids=f.index, O={m: a.order(S[m], tie) for m in S})
    return Z
def measures(y, o, s):
    k = max(1, int(round(SHARE * len(y)))); return dict(capture=100 * y[o[:k]].sum() / y.sum(), precision=100 * y[o[:k]].mean(), auc=a.auc(y, s), average_precision=a.average_precision(y, o))
def run(d, out):
    setup(); tidy(d); out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    T = screen(d); gone = set(withheld()); order_ = lambda x: sorted(x, key=lambda g: a.LAUNCHES[g][0])
    ok = order_(T[T.status == "eligible"].drug); Z = build(d, ok, rng)
    if any(e in gone for e in ok): Zm = build(d, [g for g in ok if g not in gone], np.random.default_rng(SEED))   # trained model without withheld drugs
    else: Zm = Z
    R = pd.DataFrame([dict(drug=g, rule=m, **measures(z["y"], z["O"][m], z["S"][m])) for g, z in Zm.items() for m in RULES if m in z["S"]])
    main_new = [g for g in Zm if g not in STAGE1]; sets = {"new launches (main)": (Zm, main_new), "all launches": (Zm, list(Zm)), "new launches, withheld added": (Z, [g for g in Z if g not in STAGE1])}
    res = []
    for name, (X, L) in sets.items():
        ids = pd.Index(sorted(set().union(*[X[g]["ids"] for g in L]))); where = {g: ids.get_indexer(X[g]["ids"]) for g in L}; B = {(m, q): [] for m in RULES for q in ("capture", "precision", "diff_capture", "diff_precision")}
        def stats(g, c=None):
            z = X[g]; y = z["y"]; c = np.ones(len(y), int) if c is None else c; k = max(1, int(round(SHARE * c.sum()))); tot = (c * y).sum(); o_ = {}
            for m, o in z["O"].items():
                w = c[o]; cum = np.cumsum(w); take = np.where(cum <= k, w, np.maximum(0, w - (cum - k))); h = (take * y[o]).sum(); o_[m] = (100 * h / tot if tot else np.nan, 100 * h / k)
            return o_
        def summary(E, G):
            r = {}
            for m in RULES:
                use = [e for e in G if m in E[e]]
                if not use: continue
                for i, q in enumerate(("capture", "precision")):
                    v = np.array([E[e][m][i] for e in use]); s = np.array([E[e]["same_cancer_volume"][i] for e in use]); r[m, q] = np.nanmean(v); r[m, "diff_" + q] = np.nanmean(v - s)
            return r
        point = summary({g: stats(g) for g in L}, L)
        for _ in range(BOOT):
            c = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)); G = [L[i] for i in rng.integers(0, len(L), len(L))]; E = {g: stats(g, c[where[g]]) for g in set(G)}
            for key, v in summary(E, G).items(): B[key].append(v)
        for (m, q), v in point.items():
            lo, hi = np.nanpercentile(B[m, q], [2.5, 97.5]); n = sum(m in X[g]["S"] for g in L); res.append(dict(set=name, launches=n, physicians=len(ids), rule=m, measure=q, value=v, low=lo, high=hi))
    pub = T[~T.drug.isin(gone)]; pub.to_csv(out / "s2_launches.csv", index=False); R.to_csv(out / "s2_performance.csv", index=False); pd.DataFrame(res).to_csv(out / "s2_summary.csv", index=False)
    print(pd.crosstab(T.status, T.drug.isin(gone).map({True: "withheld", False: "open"})))
if __name__ == "__main__": run(sys.argv[1], sys.argv[2])
