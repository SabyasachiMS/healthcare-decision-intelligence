"""Exploratory, reproducible benchmark. No external or confidential data."""
import numpy as np
from scipy.stats import rankdata, nbinom
from scipy.special import expit
from scipy.optimize import brentq
import csv,gzip,io
from pathlib import Path

# label, rho, scale, lower group's log-rate shift, capture type
SCENARIOS=[
 ("uniform",.6,1,0,"uniform"),
 ("moderate",.6,1,0,"moderate"),
 ("severe",.6,1,0,"severe"),
 ("independent",0,1,0,"severe"),
 ("more_counts",.6,4,0,"severe"),
 ("positive_shift",.6,1,.45,"severe"),
 ("negative_shift",.6,1,-.45,"severe"),
 ("dimension_specific",.6,1,0,"dimension"),
 ("informative",.6,1,0,"informative"),
]
MECH=("average","volume","weakest","null")
METRICS=("expected", "realized", "low_share", "retention", "jaccard", "regret")
METHODS=("random","raw","volume","mean_rank","distance","group_rank",
         "ipw_exact","ipw_20","ipw_100","ipw_miss",
         "shrink_exact","shrink_20","shrink_100","shrink_miss","shrink_group_100",
         "full_raw","latent_oracle")

def risk(t):
    return expit(brentq(lambda b:expit(b+1.3*t).mean()-.05,-60,60)+1.3*t)

def rankpos(x):
    a=np.zeros_like(x,float)
    for j in range(x.shape[1]):
        m=x[:,j]>0
        if m.any(): a[m,j]=rankdata(x[m,j])/m.sum()
    return a

def capture(z,g,kind):
    pair=dict(uniform=(.4,.4),moderate=(.3,.5),severe=(.1,.7))
    if kind in pair:
        pp=np.array(pair[kind])
        return np.broadcast_to(pp[g,None],z.shape).copy()
    if kind=="dimension":
        return np.array([[.08,.3,.5],[.72,.5,.3]])[g]
    if kind=="informative":
        base=np.where(g==0,-2.197224577,.84729786)
        return np.broadcast_to(expit(base-.9*z.mean(1))[:,None],z.shape).copy()
    raise ValueError(kind)

def audit_estimate(p,g,m,rng):
    est=np.zeros((2,p.shape[1]))
    for a in range(2):
        block=p[g==a]
        # Randomly sampled person-level capture opportunity, independent of observed counts.
        for j in range(p.shape[1]):
            sample=block[rng.integers(0,len(block),m),j]
            est[a,j]=(rng.binomial(1,sample).sum()+1)/(m+2)
    return est[g]

def shrink(x,p,g=None):
    # Working gamma prior for rate per feature, method of factorial moments.
    if np.any(p<=0) or np.any(p>1): raise ValueError("Invalid coverage")
    if g is not None:
        out=np.empty_like(x,float)
        for a in np.unique(g):
            idx=g==a
            out[idx]=shrink(x[idx],p[idx])
        return out
    mu=np.maximum((x/p).mean(0),.001)
    second=(x*(x-1)/p**2).mean(0)
    var=np.maximum(second-mu**2,.05*mu**2)
    alpha=mu**2/var
    beta=mu/var
    return (alpha+x)/(beta+p)

def top(v,k,tie):
    return np.lexsort((tie,-v))[:k]

def trial(seed,spec,n=2000):
    name,rho,scale,shift,kind=spec
    rng=np.random.default_rng(seed)
    g=(rng.permutation(n)>=n//2).astype(int)
    z=np.sqrt(rho)*rng.normal(size=(n,1))+np.sqrt(1-rho)*rng.normal(size=(n,3))
    z+=shift*(g==0)[:,None]
    mu=np.exp(z-.7)*scale
    full=rng.poisson(mu)
    p=capture(z,g,kind)
    obs=rng.binomial(full,p)
    p20=audit_estimate(p,g,20,rng)
    p100=audit_estimate(p,g,100,rng)
    av=np.stack([p[g==a].mean(0) for a in range(2)])
    miss=(.5*av+.2)[g]
    u=rng.random(n)
    risks=[risk(t) for t in (z.mean(1),z[:,1],z.min(1),np.zeros(n))]
    labels=[u<q for q in risks]
    raw=obs.sum(1)
    rank=rankpos(obs)
    group_rank=np.empty(n)
    for a in (0,1):
        idx=g==a
        group_rank[idx]=rankdata(raw[idx])/idx.sum()
    scores=dict(random=np.zeros(n),raw=raw,volume=obs[:,1],mean_rank=rank.mean(1),
        distance=1-np.sqrt(((1-rank)**2).mean(1)),group_rank=group_rank,
        full_raw=full.sum(1))
    for suffix,est in (("exact",p),("20",p20),("100",p100),("miss",miss)):
        scores["ipw_"+suffix]=(obs/est).sum(1)
        scores["shrink_"+suffix]=shrink(obs,est).sum(1)
    scores["shrink_group_100"]=shrink(obs,p100,g).sum(1)
    tie=rng.permutation(n)
    diagnostics=[p[g==0].mean(),p[g==1].mean(),p20[g==0].mean(),p20[g==1].mean(),p100[g==0].mean(),p100[g==1].mean()]
    for k in (40,100):
        ref=top(scores["full_raw"],k,tie)
        for mech,q,y in zip(MECH,risks,labels):
            oracle=top(q,k,tie)
            upper=q[oracle].mean()
            for m in METHODS:
                ids=oracle if m=="latent_oracle" else top(scores[m],k,tie)
                same=np.intersect1d(ids,ref).size
                precision=q[ids].mean()
                yield [seed,name,k,mech,m,precision,y[ids].mean(),(g[ids]==0).mean(),
                       same/k,same/(2*k-same),upper-precision,*diagnostics]

def write_gzip(path,rows,header):
    # Deterministic bytes (mtime=0, no embedded filename).
    with open(path,"wb") as f:
        with gzip.GzipFile(fileobj=f,mode="wb",mtime=0,filename="") as z:
            with io.TextIOWrapper(z,encoding="utf-8",newline="") as t:
                w=csv.writer(t);w.writerow(header);w.writerows(rows)

def main():
    write_gzip("replicates.csv.gz",
        (r for spec in SCENARIOS for seed in range(71000,71400) for r in trial(seed,spec)),
        ["seed","scenario","k","mechanism","method",*METRICS,"pL","pH","audit20L","audit20H","audit100L","audit100H"])
if __name__=="__main__":main()
