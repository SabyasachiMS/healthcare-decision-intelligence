"""Checks added after the first results were seen: corrected rarity weight, 1,000 random weightings, single dimensions, and averages without zanubrutinib.
Usage: python checks.py DATA_DIR OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from . import analysis as a
from .config import *
def corrected(P, X):
    """Same weights, but rarity counts physicians at or above the 90th percentile value of the raw feature."""
    R = P[a.FEATS].corr().to_numpy(); A = np.abs(R); vif = np.diag(np.linalg.pinv(R)); n = len(a.FEATS)
    dim = np.array([k for k, v in a.DIMS.items() for _ in v])
    top = np.array([((X[c] > 0) & (X[c] >= X[c].quantile(.9))).mean() for c in a.FEATS])
    intra = np.array([A[i][(dim == dim[i]) & (np.arange(n) != i)].mean() for i in range(n)]); cross = np.array([A[i][dim != dim[i]].mean() for i in range(n)])
    w = (a.mm(P[a.FEATS].var()) + a.mm(-np.log(top)) + 1 - a.mm(vif) + 1 - a.mm(intra) + a.mm(cross)) / 5
    return {k: w[dim == k] / w[dim == k].sum() for k in a.DIMS}
def score(P, w): return 1 - np.sqrt(sum((1 - P[a.DIMS[k]].to_numpy() @ w[k]) ** 2 for k in w) / len(w))
def main(d, out):
    rng = np.random.default_rng(11); rows, Z = [], {}
    for g in LAUNCHES:
        f, _ = a.features(d, g); P = pd.DataFrame({c: a.pct(f[c]) for c in a.FEATS}); y = f.adopt.to_numpy(); tie = rng.permutation(len(y)); w = a.weights(P, f)
        s = {"planned": a.eap(P, f), "corrected": score(P, corrected(P, f)), "same_cancer_volume": f.same_cancer_volume}
        s.update({f"dimension_{k}": P[a.DIMS[k]].to_numpy() @ w[k] for k in w})
        p = lambda x: a.precision(y, a.order(x, tie), PRIMARY_SHARE)
        rows.append({"drug": g, "all_physicians": 100 * y.mean(), **{k: p(v) for k, v in s.items()}, **{f"random_{i}": p(score(P, {k: rng.dirichlet(np.ones(len(v))) for k, v in a.DIMS.items()})) for i in range(1000)}})
        Z[g] = (f.index, y, {k: a.order(s[k], tie) for k in ("planned", "corrected", "same_cancer_volume")})
    T = pd.DataFrame(rows).set_index("drug"); r = T.filter(like="random_").mean(); T = T.drop(columns=r.index); T.loc["average"] = T.mean(); T["best_random_weighting"] = np.nan; T.loc["average", "best_random_weighting"] = r.max()
    ids = pd.Index(sorted(set().union(*[z[0] for z in Z.values()]))); B = []
    for _ in range(BOOT):
        c0 = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)); q = []
        for ix, y, O in Z.values():
            c = c0[ids.get_indexer(ix)]; k = round(PRIMARY_SHARE * c.sum()); q.append({m: 100 * y[np.repeat(o, c[o])[:k]].mean() for m, o in O.items()})
        q = pd.DataFrame(q, index=list(Z)); B.append({f"{m}, {n}": (t[m] - t.same_cancer_volume).mean() for m in ("planned", "corrected") for n, t in (("all launches", q), ("without zanubrutinib", q.drop("zanubrutinib")))})
    I = pd.DataFrame(B).quantile([.025, .975]).T; I.columns = ["low", "high"]
    T.to_csv(Path(out) / "checks.csv"); I.to_csv(Path(out) / "checks_intervals.csv"); print(T.round(2).to_string()); print(I.round(2).to_string()); print("different physicians:", len(ids))
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
