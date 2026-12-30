"""Score physicians before each launch, then check who adopted. Usage: python analysis.py DATA_DIR OUT_DIR
DATA_DIR holds partd_oncology_YYYY.csv, adopters_DRUG_YYYY.csv and influence_YYYY.csv (npi, is_pi, n_companies)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from .config import *
DIMS = {"A": ["is_pi", "n_companies"], "B": ["total_volume", "same_cancer_volume"], "C": ["new_drug_count", "new_drug_claims", "specialty_drugs"]}
FEATS = sum(DIMS.values(), [])
ALIAS = {}   # full name where a drug shares its first word with an older product
def load(d, y):
    t = pd.read_csv(Path(d) / f"partd_oncology_{y}.csv", dtype={"Prscrbr_NPI": str})
    t = t.rename(columns={"Prscrbr_NPI": "npi", "Gnrc_Name": "drug", "Tot_Clms": "claims", "Tot_Drug_Cst": "cost"})
    t["drug"] = t.drug.str.lower().str.strip()
    return t.groupby(["npi", "drug"], as_index=False)[["claims", "cost"]].sum()
def starts(s, names): return s.str.startswith(tuple(names))
def features(d, drug):
    y, same = LAUNCHES[drug]; b, p = load(d, y - 1), load(d, y - 2)
    if starts(b.drug, [ALIAS.get(drug, drug)]).any(): raise SystemExit(f"{drug} appears before its approval year")
    now, old = b.groupby("drug").claims.sum(), p.groupby("drug").claims.sum()
    enough = b.groupby("drug").npi.nunique() >= MIN_PRESCRIBERS
    new = [g for g in now.index if enough[g] and (g not in old.index or now[g] >= 2 * old[g])]
    f = pd.DataFrame(index=pd.Index(sorted(b.npi.unique()), name="npi"))
    f["total_volume"] = b.groupby("npi").claims.sum()
    f["same_cancer_volume"] = b[starts(b.drug, same)].groupby("npi").claims.sum()
    n = b[b.drug.isin(new)].groupby("npi").claims
    f["new_drug_count"], f["new_drug_claims"] = n.size(), n.sum()
    f["specialty_drugs"] = b[b.cost / b.claims >= SPECIALTY_COST].groupby("npi").size()
    inf = pd.read_csv(Path(d) / f"influence_{y-1}.csv", dtype={"npi": str}).set_index("npi")
    f = f.join(inf[["is_pi", "n_companies"]]).fillna(0)
    ad = lambda yr: set(pd.read_csv(Path(d) / f"adopters_{drug}_{yr}.csv", dtype={"Prscrbr_NPI": str}).Prscrbr_NPI)   # under any specialty label
    first, second = ad(y), ad(y + 1)
    f["adopt"] = f.index.isin(first | second).astype(int); f["adopt_first_year"] = f.index.isin(first).astype(int)
    return f, new
def pct(x):
    """Percentile among all physicians; zero stays zero."""
    r = x.rank(method="average", pct=True); return r.where(x > 0, 0.0)
def mm(x):
    x = np.asarray(x, float); s = x.max() - x.min(); return (x - x.min()) / s if s > 0 else np.full_like(x, .5)
def weights(P, X):
    """Average of five scaled parts: spread, rarity of high values, low VIF, low within-dimension and high between-dimension correlation."""
    R = P[FEATS].corr().fillna(0).to_numpy().copy(); np.fill_diagonal(R, 1)
    vif = np.diag(np.linalg.pinv(R)); spread = P[FEATS].var().to_numpy()
    top = np.array([max(((X[c] > 0) & (P[c] >= .9)).mean(), 1 / len(X)) for c in FEATS])
    dim = np.array([k for k, v in DIMS.items() for _ in v]); A = np.abs(R)
    intra = np.array([A[i][(dim == dim[i]) & (np.arange(len(dim)) != i)].mean() for i in range(len(dim))])
    cross = np.array([A[i][dim != dim[i]].mean() for i in range(len(dim))])
    w = (mm(spread) + mm(-np.log(top)) + (1 - mm(vif)) + (1 - mm(intra)) + mm(cross)) / 5
    return {k: w[dim == k] / w[dim == k].sum() for k in DIMS}
def eap(P, X, dims="ABC"):
    w = weights(P, X); S = [P[DIMS[k]].to_numpy() @ w[k] for k in dims]
    return 1 - np.sqrt(sum((1 - s) ** 2 for s in S)) / np.sqrt(len(dims))
def logit_fit(X, y, l2=1.0):
    X = np.c_[np.ones(len(X)), X]; b = np.zeros(X.shape[1]); L = np.eye(len(b)) * l2; L[0, 0] = 0
    for _ in range(50):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30))); H = (X * (p * (1 - p))[:, None]).T @ X + L
        s = np.linalg.solve(H, X.T @ (y - p) - L @ b); b += s
        if np.abs(s).max() < 1e-8: break
    return b
def order(score, tie): return np.lexsort((tie, -np.asarray(score, float)))
def precision(y, o, share): k = max(1, int(round(share * len(y)))); return 100 * y[o[:k]].mean()
def average_precision(y, o): h = y[o]; return 100 * (np.cumsum(h) / np.arange(1, len(h) + 1))[h == 1].mean() if h.any() else np.nan
def auc(y, s):
    r = pd.Series(s).rank().to_numpy(); a = y.sum(); b = len(y) - a
    return np.nan if a == 0 or b == 0 else (r[y == 1].sum() - a * (a + 1) / 2) / (a * b)
def run(d, out):
    out = Path(out); out.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(SEED)
    data, info, rows, strata = {}, [], [], []
    for drug in LAUNCHES:
        f, new = features(d, drug); P = pd.DataFrame({c: pct(f[c]) for c in FEATS}); S = pd.DataFrame(index=f.index)
        S["framework"] = eap(P, f); S["framework_no_payments"] = eap(P, f, "BC"); S["equal_weights"] = P.mean(axis=1)
        for c in ("total_volume", "same_cancer_volume", "new_drug_count"): S[c] = f[c]
        prior = [e for e in data if LAUNCHES[e][0] + 1 < LAUNCHES[drug][0]]
        if prior:
            b = logit_fit(np.vstack([data[e]["P"].to_numpy() for e in prior]), np.concatenate([data[e]["f"].adopt.to_numpy() for e in prior]))
            S["trained_model"] = P.to_numpy() @ b[1:]
        data[drug] = dict(f=f, P=P, S=S, tie=rng.permutation(len(f)))
        info.append(dict(drug=drug, approval_year=LAUNCHES[drug][0], physicians=len(f), adopters=int(f.adopt.sum()), adopters_first_year=int(f.adopt_first_year.sum()), new_or_growing_drugs=len(new)))
        w = weights(P, f); info[-1].update({f"w_{c}": x for k in DIMS for c, x in zip(DIMS[k], w[k])})
    for drug, z in data.items():
        for outcome in ("adopt", "adopt_first_year"):
            y = z["f"][outcome].to_numpy()
            for m in z["S"]:
                o = order(z["S"][m], z["tie"]); r = dict(drug=drug, outcome=outcome, rule=m, average_precision=average_precision(y, o), auc=auc(y, z["S"][m]))
                r.update({f"precision_{s:g}": precision(y, o, s) for s in TOP_SHARES}); rows.append(r)
        q = pd.qcut(z["f"].total_volume.rank(method="first"), 5, labels=False).to_numpy(); y = z["f"].adopt.to_numpy()
        for m in z["S"]:
            for g in range(5): strata.append(dict(drug=drug, rule=m, volume_fifth=g + 1, adopters=int(y[q == g].sum()), auc=auc(y[q == g], z["S"][m].to_numpy()[q == g])))
    rules = ["framework_no_payments", "equal_weights", "total_volume", "same_cancer_volume", "new_drug_count", "trained_model"]
    boot = {(drug, r): [] for drug in data for r in rules if r in data[drug]["S"]}
    # Whole physicians are resampled: one drawn twice counts twice in every launch he or she appears in.
    ids = pd.Index(sorted(set().union(*[z["f"].index for z in data.values()]))); N = len(ids); prep = {}
    for drug, z in data.items():
        prep[drug] = (z["f"].adopt.to_numpy(), ids.get_indexer(z["f"].index), {m: order(z["S"][m], z["tie"]) for m in z["S"]})
    for _ in range(BOOT):
        draw = np.bincount(rng.integers(0, N, N), minlength=N)
        for drug, (y, where, O) in prep.items():
            c = draw[where]; k = max(1, int(round(PRIMARY_SHARE * c.sum()))); pr = {}
            for m, o in O.items():
                w = c[o]; cum = np.cumsum(w); take = np.where(cum <= k, w, np.maximum(0, w - (cum - k))); pr[m] = 100 * (take * y[o]).sum() / k
            for r in rules:
                if r in pr: boot[(drug, r)].append(pr["framework"] - pr[r])
    R = pd.DataFrame(rows); base = R[R.outcome == "adopt"].set_index(["drug", "rule"])[f"precision_{PRIMARY_SHARE:g}"]; res = []
    for r in rules:
        ds = [x for x in data if (x, r) in boot]; est = [base[x, "framework"] - base[x, r] for x in ds]
        for x, e in zip(ds, est): res.append((x, r, e, *np.percentile(boot[(x, r)], [2.5, 97.5])))
        avg = np.mean([boot[(x, r)] for x in ds], axis=0); res.append(("average", r, np.mean(est), *np.percentile(avg, [2.5, 97.5])))
    pd.DataFrame(info).to_csv(out / "launches.csv", index=False); R.to_csv(out / "performance.csv", index=False)
    pd.DataFrame(strata).to_csv(out / "within_volume.csv", index=False)
    pd.DataFrame(res, columns=["drug", "comparator", "difference", "low", "high"]).to_csv(out / "differences.csv", index=False)
if __name__ == "__main__": run(sys.argv[1], sys.argv[2])
