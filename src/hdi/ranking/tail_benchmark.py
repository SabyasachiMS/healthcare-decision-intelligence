"""Post-review exploratory tail stress test; independent seeds, paired scores.
The reviewer suggested the design; no generating risk or true rates enter candidate fitting.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, digamma, logsumexp
from scipy.stats import rankdata
from .study import shrink_total, shrink, fitted_lognormal, stable_top
from .legacy import risk, write_gzip

D = Path(__file__).resolve().parent
N, K, REPS = 2000, 40, 300
CAPTURE = np.array([.1,.7])
SCENARIOS = (("normal",86000,1,None),("wide_normal",86300,1.5,None),
             ("t5",86600,1,5),("t3",86900,1,3))
RATE_CAP=1e6
METHODS=("raw","group_rank","feature_mom","total_mom","gamma_ml","lognormal","grid_em")
HEADER=["scenario","seed","method","precision","gain","low_share","fit_ok",
        "fit_boundary","fit_iterations","fit_loglik","capped_feature_fraction","max_total",
        "audit_L","audit_H"]

def validate(s,c,g):
    s=np.asarray(s);c=np.asarray(c,float);g=np.asarray(g)
    if s.ndim!=1 or c.shape!=s.shape or g.shape!=s.shape or not len(s):raise ValueError("Input sizes")
    if np.any(~np.isfinite(s)) or np.any(s<0) or np.any(s!=np.floor(s)) or np.any(~np.isfinite(c)) or np.any((c<=0)|(c>1)):raise ValueError("Counts/rates")
    parts=[]
    for a in np.unique(g):
        i=np.flatnonzero(g==a);cc=c[i[0]]
        if not np.allclose(c[i],cc,rtol=0,atol=1e-12):raise ValueError("Group-constant coverage required")
        u,inv,ct=np.unique(s[i],return_inverse=True,return_counts=True)
        parts.append((i,u.astype(float),inv,ct.astype(float),cc))
    return s,c,parts

def gamma_fit(s,c,g):
    s,c,parts=validate(s,c,g);n=len(s)
    # Negative binomial marginal likelihood up to count-only constants.
    def objective(t):
        a,b=np.exp(t); val=0.;grad=np.zeros(2)
        for _,u,_,ct,cc in parts:
            log_ratio=-np.log1p(cc/b)
            ll=gammaln(a+u)-gammaln(a)+a*log_ratio+u*(np.log(cc)-np.log(b+cc))
            val+=ct@ll
            grad[0]+=a*(ct@(digamma(a+u)-digamma(a)+log_ratio))
            grad[1]+=ct@((a*cc-u*b)/(b+cc))
        return -val/n,-grad/n
    m=max((s/c).mean(),.01)
    bounds=[(-5,6),(-14,8)]
    start=np.clip([0.,-np.log(m)],[-5,-14],[6,8])
    result=minimize(objective,start,jac=True,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":200,"ftol":1e-12,"gtol":1e-7})
    ok=bool(result.success and np.isfinite(result.fun) and np.all(np.isfinite(result.x)))
    # Explicit, reproducible fallback; never use a failed fit silently.
    boundary=bool(np.any(np.isclose(result.x,[-5,-14],atol=1e-5)) or np.any(np.isclose(result.x,[6,8],atol=1e-5)))
    a,b=np.exp(result.x if ok else start)
    return (a+s)/(b+c),dict(ok=ok,boundary=boundary,iterations=result.nit,loglik=-objective(np.log([a,b]))[0],shape=a,rate=b)

def discrete_fit(s,c,g,steps=300,points=80,return_history=False):
    s,c,parts=validate(s,c,g);n=len(s)
    # Finite-grid approximation, not a proof of convergence to unrestricted NPMLE.
    if steps<1 or points<2:raise ValueError("EM settings")
    lam=np.geomspace(.02,max((s/c).max(),1),points)
    w=np.full(points,1/points); history=[]
    # Rowwise rescaling leaves posterior probabilities unchanged.
    mats=[]
    for _,u,_,_,cc in parts:
        logmass=u[:,None]*np.log(cc*lam)-cc*lam
        shift=logmass.max(axis=1)
        mats.append((np.exp(logmass-shift[:,None]),shift))
    def step(w,need_scores=False):
        new=np.zeros(points);ll=0.;out=np.empty(n)
        for (i,u,inv,ct,cc),(mat,shift) in zip(parts,mats):
            weight=mat*w;den=weight.sum(axis=1)
            if np.any(den<=0):raise FloatingPointError("Zero finite-grid marginal probability")
            prob=weight/den[:,None];ll+=ct@(np.log(den)+shift)
            if need_scores:out[i]=(prob@lam)[inv]
            else:new+=ct@prob
        return (out if need_scores else new/n),ll/n
    for it in range(steps):
        w,ll=step(w);history.append(ll)
    scores,ll=step(w,True);history.append(ll)
    monotone=bool(np.min(np.diff(history))>=-1e-8)
    return scores,dict(ok=monotone and np.all(np.isfinite(scores)),boundary=bool(w[-1]>.01),
                       iterations=steps,loglik=ll,last_gain=history[-1]-history[-2],
                       weights=w,grid=lam,history=history if return_history else None)

def run_rows():
    for name,seed0,spread,df in SCENARIOS:
        print("tail",name,flush=True)
        for seed in range(seed0,seed0+REPS):
            r=np.random.default_rng(seed)
            g=(r.permutation(N)>=N//2).astype(int)
            shared=r.standard_t(df,(N,1))*np.sqrt((df-2)/df) if df else r.normal(size=(N,1))
            z=np.sqrt(.6)*shared+np.sqrt(.4)*r.normal(size=(N,3))
            lograte=spread*z-.7
            full=r.poisson(np.exp(np.minimum(lograte,np.log(RATE_CAP))))
            x=r.binomial(full,CAPTURE[g,None])
            q=risk(z.mean(1));tie=r.permutation(N)
            b=r.binomial(100,CAPTURE,size=(3,2));e=((b+1)/102).mean(0)[g]
            est=np.repeat(e[:,None],3,axis=1);total=x.sum(1)
            rank=np.zeros(N)
            for a in (0,1):
                i=g==a;rank[i]=rankdata(total[i])/i.sum()
            ml,mg=gamma_fit(total,e,g)
            eb,eg=discrete_fit(total,e,g)
            ln,lok=fitted_lognormal(x,est,g)
            blank=dict(ok=True,boundary=False,iterations=0,loglik=np.nan)
            candidates=(("raw",total,blank),("group_rank",rank,blank),
                ("feature_mom",shrink(x,est).sum(1),blank),("total_mom",shrink_total(x,est),blank),
                ("gamma_ml",ml,mg),("lognormal",ln,{**blank,"ok":lok}),("grid_em",eb,eg))
            base=q[stable_top(total,K,tie)].mean()
            for method,score,info in candidates:
                ids=stable_top(score,K,tie);precision=q[ids].mean()
                yield [name,seed,method,precision,precision-base,(g[ids]==0).mean(),int(info["ok"]),
                       int(info["boundary"]),info["iterations"],info["loglik"],
                       (lograte>np.log(RATE_CAP)).mean(),int(total.max()),e[g==0][0],e[g==1][0]]

def summarize(d):
    keys=["scenario","seed"]; ref=d[d.method=="total_mom"][keys+["gain"]].rename(columns={"gain":"ref"})
    x=d.merge(ref,on=keys,validate="many_to_one");rows=[]
    for (sc,method),a in x.groupby(["scenario","method"]):
        gain=a.gain*100;delta=(a.gain-a.ref)*100;n=len(a)
        rows.append(dict(scenario=sc,method=method,n=n,precision_pct=100*a.precision.mean(),
            gain_pp=gain.mean(),mcse_pp=gain.std(ddof=1)/np.sqrt(n),delta_total_pp=delta.mean(),
            delta_mcse_pp=delta.std(ddof=1)/np.sqrt(n),worse_than_raw_pct=100*(gain < -1e-7).mean(),
            low_share_pct=100*a.low_share.mean(),fit_failure_pct=100*(a.fit_ok==0).mean(),
            boundary_pct=100*a.fit_boundary.mean(),capped_feature_pct=100*a.capped_feature_fraction.mean(),
            any_cap_pct=100*(a.capped_feature_fraction>0).mean(),median_max_total=a.max_total.median()))
    return pd.DataFrame(rows)

if __name__=="__main__":
    write_gzip(D/"tail_v42.csv.gz",run_rows(),HEADER)
    summarize(pd.read_csv(D/"tail_v42.csv.gz")).to_csv(D/"tail_summary_v42.csv",index=False,float_format="%.8f")
