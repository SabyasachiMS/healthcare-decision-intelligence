"""Research-only count ranking comparison, not an audit-sensitivity analysis.
Four scores, top indices, raw-list agreement, and explicit fit diagnostics.
No clinical decision support or guarantee of best method.
"""
import warnings
import numbers
import numpy as np
from .study import shrink_total, stable_top
from .tail_benchmark import gamma_fit, discrete_fit

def rank_counts(counts, groups, audit_success, audit_trials, k, seed=42):
    """Rank using group-constant estimated exposures; counts are 1D or equal-capture features.
    Pooled group audit posterior mean is Beta(1,1); not the paper's featurewise smoother.
    """
    try:
        x=np.asarray(counts,dtype=float)
    except (TypeError,ValueError) as exc:
        raise ValueError("Counts must be finite nonnegative integers") from exc
    g=np.asarray(groups)
    if x.ndim not in (1,2) or g.ndim!=1 or not np.all(np.isfinite(x)) or np.any(x<0) or np.any(x!=np.floor(x)):
        raise ValueError("Counts must be finite nonnegative integers and groups must be one-dimensional")
    if x.ndim==2:
        if x.shape[1]==0: raise ValueError("At least one count feature is required")
        x=x.sum(axis=1)
    if len(g)!=len(x) or not len(x): raise ValueError("Counts and groups must have the same nonzero length")
    if isinstance(k,(bool,np.bool_)) or not isinstance(k,numbers.Integral) or not 1<=k<=len(x):
        raise ValueError("k must be an integer from 1 to the number of profiles")
    if np.any([a is None or (isinstance(a,(float,np.floating)) and not np.isfinite(a)) for a in g]):
        raise ValueError("Group labels must be nonmissing")
    rates={}
    for a in np.unique(g):
        if a not in audit_success or a not in audit_trials:
            raise ValueError(f"Missing audit success or trial count for group {a!r}")
        b,m=audit_success[a],audit_trials[a]
        if (isinstance(b,(bool,np.bool_)) or isinstance(m,(bool,np.bool_)) or
            not isinstance(b,numbers.Real) or not isinstance(m,numbers.Real) or not np.isfinite(b) or not np.isfinite(m)
            or int(b)!=b or int(m)!=m or not 0<=b<=m or m<=0):
            raise ValueError(f"Audit for group {a!r} requires integers 0 <= successes <= trials, trials > 0")
        rates[a]=(b+1)/(m+2)
    c=np.array([rates[a] for a in g])
    tie=np.random.default_rng(seed).permutation(len(x))
    gamma,mg=gamma_fit(x,c,g);em,eg=discrete_fit(x,c,g)
    for method,info in (("gamma_ml",mg),("grid_em",eg)):
        if not info["ok"]:
            warnings.warn(f"{method}: fit did not pass checks; returned scores are diagnostic only; gamma may use fallback starting values",RuntimeWarning,stacklevel=2)
        if info["boundary"]:
            warnings.warn(f"{method}: fit boundary/grid-edge diagnostic; inspect before using scores",RuntimeWarning,stacklevel=2)
    score={"raw":x,"total_mom":shrink_total(x[:,None],c[:,None]),"gamma_ml":gamma,"grid_em":em}
    rank={m:stable_top(v,k,tie) for m,v in score.items()}
    agree={m:float(np.isin(ids,rank["raw"]).mean()) for m,ids in rank.items()}
    ties={m:int(np.count_nonzero(np.round(v,12)==np.round(v[rank[m][-1]],12))) for m,v in score.items()}
    return dict(estimated_rates=rates,scores=score,top_indices=rank,overlap_with_raw=agree,
                fit_ok={"gamma_ml":mg["ok"],"grid_em":eg["ok"]},
                fit_boundary={"gamma_ml":mg["boundary"],"grid_em":eg["boundary"]},
                cutoff_tie_count=ties)
