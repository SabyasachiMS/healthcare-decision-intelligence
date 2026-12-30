"""Added after the stage 2 results: how many early adopters each rule finds at other list sizes (20 new launches).
Usage: python list_size.py DATA_DIR OUT_DIR"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from . import stage2_analysis as s
from .stage2_config import *
SIZES = [0.01, 0.02, 0.05, 0.10, 0.20]
def main(d, out):
    s.setup(); s.tidy(d); T = s.screen(d); gone = set(withheld()); rng = np.random.default_rng(SEED)
    L = [g for g in T[T.status == "eligible"].sort_values("approval_year", kind="stable").drug if g not in gone and g not in STAGE1]
    Z = s.build(d, L, rng); R = ["same_cancer_volume", "framework", "total_volume"]
    ids = pd.Index(sorted(set().union(*[Z[g]["ids"] for g in L]))); W = {g: ids.get_indexer(Z[g]["ids"]) for g in L}
    def cap(g, m, c):
        y, o = Z[g]["y"], Z[g]["O"][m]; w = c[o]; cum = np.cumsum(w); h = np.cumsum(w * y[o]); t = h[-1]
        return [100 * h[max(0, np.searchsorted(cum, max(1, round(x * cum[-1]))))] / t if t else np.nan for x in SIZES]
    one = {g: np.ones(len(Z[g]["y"]), int) for g in L}
    P = {m: np.array([cap(g, m, one[g]) for g in L]) for m in R}; B = {m: [] for m in R}
    for _ in range(BOOT):
        c = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids)); G = rng.integers(0, len(L), len(L)); E = {i: {m: cap(L[i], m, c[W[L[i]]]) for m in R} for i in set(G)}
        for m in R: B[m].append(np.nanmean([E[i][m] for i in G], axis=0))
    rows = []
    for m in R:
        lo, hi = np.percentile(B[m], [2.5, 97.5], axis=0)
        for j, x in enumerate(SIZES): rows.append(dict(rule=m, list_share=100 * x, capture=P[m].mean(0)[j], low=lo[j], high=hi[j], times_random=P[m].mean(0)[j] / (100 * x), times_low=lo[j] / (100 * x), times_high=hi[j] / (100 * x), launches_above_random=int((P[m][:, j] > 100 * x).sum()), lowest_launch=P[m][:, j].min()))
    r = pd.DataFrame(rows); r.to_csv(Path(out) / "s2_list_size.csv", index=False); print(r.round(2).to_string())
if __name__ == "__main__": main(sys.argv[1], sys.argv[2])
