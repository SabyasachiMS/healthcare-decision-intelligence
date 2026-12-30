"""Version 4: audit sensitivity and total-count ranking. Synthetic data only."""
import csv, json, gzip, math
from pathlib import Path
import numpy as np
from scipy.special import logsumexp, expit
from scipy.optimize import minimize, brentq
from scipy.stats import rankdata
from numpy.polynomial.hermite import hermgauss
from .legacy import capture, audit_estimate, shrink, risk, rankpos, top, write_gzip

SETTINGS=json.loads(Path(__file__).with_name("settings.json").read_text())
N=SETTINGS["n"]
METRICS=("trait_precision","realized_precision","low_share","full_overlap","true_overlap",
         "recall_L","recall_H","risk_recall_L","risk_recall_H")
HEADER=["scenario","seed","k","mechanism","method",*METRICS,"pL","pH","fit_ok"]
HERM=hermgauss(32)
LNODES=HERM[0]*np.sqrt(2)
LW=np.log(HERM[1]/np.sqrt(np.pi))

def generate(seed,spec,n=N):
    name,rho,scale,shift,kind=spec
    rng=np.random.default_rng(seed)
    g=(rng.permutation(n)>=n//2).astype(int)
    z=np.sqrt(rho)*rng.normal(size=(n,1))+np.sqrt(1-rho)*rng.normal(size=(n,3))
    z+=shift*(g==0)[:,None]
    mu=np.exp(z-.7)*scale
    full=rng.poisson(mu)
    risks={m:risk(t) for m,t in zip(("average","volume","weakest","null"),(z.mean(1),z[:,1],z.min(1),np.zeros(n)))}
    if kind=="outcome":
        # Retrospective recording depends on realized event given traits. Not a prospective causal model.
        u=rng.random(n)
        y=u<risks["average"]
        base=np.where(g==0,-2.197224577,.84729786)
        p=np.broadcast_to(expit(base-1.5*y)[:,None],z.shape).copy()
        obs=rng.binomial(full,p)
    else:
        p=capture(z,g,kind)
        obs=rng.binomial(full,p)
    p20=audit_estimate(p,g,20,rng); p100=audit_estimate(p,g,100,rng)
    if kind!="outcome": u=rng.random(n)
    labels={m:u<q for m,q in risks.items()}
    tie=rng.permutation(n)
    return g,full,p,obs,p20,p100,risks,labels,tie

def shrink_total(obs,p):
    return shrink(obs.sum(1,keepdims=True),p.mean(1,keepdims=True)).ravel()

def fitted_lognormal(obs,est,g):
    """Fit a common working lognormal total-rate prior from observed total counts and audits.
    The average feature capture is a working exposure for feature-specific capture.
    No labels, true rate, or generating parameters enter the fit.
    """
    x=obs.sum(1); c=est.mean(1)
    hist=[]
    for a in np.unique(g):
        mask=g==a
        if not np.allclose(c[mask],c[mask][0]): raise ValueError("Group-constant audit required")
        ct,nct=np.unique(x[mask],return_counts=True)
        hist.append((a,c[mask][0],ct,nct))
    mean=max((x/c).mean(),.01)
    second=(x*(x-1)/c**2).mean()
    s0=np.clip(np.sqrt(np.log(max(1.05,second/mean**2))),.15,1.5)
    start=np.array([np.log(mean)-s0*s0/2,np.log(s0)])
    bounds=[(-6,6),(np.log(.08),np.log(2.0))]
    start=np.clip(start,[-6,np.log(.08)],[6,np.log(2.)])
    def eval_fit(theta,return_scores=False):
        s=np.exp(theta[1]); loglam=theta[0]+s*LNODES; lam=np.exp(loglam)
        loss=0.; grad=np.zeros(2); out=np.empty(len(x))
        for a,cc,ct,nct in hist:
            logp=ct[:,None]*(loglam+np.log(cc))-cc*lam+LW
            norm=logsumexp(logp,axis=1)
            prob=np.exp(logp-norm[:,None])
            if return_scores:
                expected=prob@lam; idx=g==a;out[idx]=expected[np.searchsorted(ct,x[idx])]
            else:
                # Terms -log(x!) are constant in parameters.
                loss-=nct@norm
                d=ct[:,None]-cc*lam
                grad[0]-=nct@(prob*d).sum(1)
                grad[1]-=nct@(prob*d*(s*LNODES)).sum(1)
        return out if return_scores else (loss/len(x),grad/len(x))
    result=minimize(eval_fit,start,jac=True,method="L-BFGS-B",bounds=bounds,
                    options={"maxiter":100,"ftol":1e-10,"gtol":1e-7})
    ok=bool(result.success and np.all(np.isfinite(result.x)))
    return eval_fit(result.x if ok else start,True),ok

def systematic(p,g,m):
    means=np.stack([p[g==a].mean(0) for a in (0,1)])
    return np.clip(.4+m*(means-.4),.02,.98)[g]

def scores_for(g,full,p,obs,p20,p100):
    raw=obs.sum(1); ranks=rankpos(obs); gr=np.zeros(len(g))
    for a in (0,1):
        i=g==a;gr[i]=rankdata(raw[i])/i.sum()
    scores=dict(random=np.zeros(len(g)),raw=raw,volume=obs[:,1],mean_rank=ranks.mean(1),
        distance=1-np.sqrt(((1-ranks)**2).mean(1)),group_rank=gr,full_raw=full.sum(1))
    for suf,est in [("exact",p),("20",p20),("100",p100),("attenuated",systematic(p,g,.5)),("exaggerated",systematic(p,g,7/6))]:
        scores["divide_"+suf]=(obs/est).sum(1)
        scores["feature_"+suf]=shrink(obs,est).sum(1)
        scores["total_"+suf]=shrink_total(obs,est)
    scores["feature_group100"]=shrink(obs,p100,g).sum(1)
    scores["lognormal100"],ok=fitted_lognormal(obs,p100,g)
    return scores,ok

def metric(ids,ref,oracle,g,q,y):
    mask=np.zeros(len(g),bool);mask[ids]=True
    rec=[];rr=[]
    for a in (0,1):
        target=oracle[g[oracle]==a]
        rec.append(mask[target].mean() if len(target) else np.nan)
        k=g==a
        rr.append(q[k&mask].sum()/q[k].sum())
    return [q[ids].mean(),y[ids].mean(),(g[ids]==0).mean(),
            mask[ref].mean(),mask[oracle].mean(),*rec,*rr]

class KnownPosterior:
    """Oracle distribution and exact group capture, not individual risk.
    Mean trait event mechanism only. Same group population prior for full and observed."""
    def __init__(self,c,order):
        nodes,weights=hermgauss(order)
        pts=np.stack(np.meshgrid(*(3*[nodes]),indexing="ij"),axis=-1).reshape(-1,3)*np.sqrt(2)
        w=np.prod(np.stack(np.meshgrid(*(3*[weights/np.sqrt(np.pi)]),indexing="ij"),axis=-1),axis=-1).ravel()
        cov=np.full((3,3),.6);np.fill_diagonal(cov,1.)
        z=pts@np.linalg.cholesky(cov).T
        b=brentq(lambda b:w@expit(b+1.3*z.mean(1))-.05,-60,60)
        self.q=expit(b+1.3*z.mean(1)); self.lam=[np.exp(z-.7)*a for a in c]
        self.lw=[np.log(w)-lam.sum(1) for lam in self.lam]
        self.cache=[{},{}]
    def predict(self,x,g):
        out=np.zeros(len(g))
        for a in (0,1):
            idx=g==a;un,inv=np.unique(x[idx],axis=0,return_inverse=True)
            keys=list(map(tuple,un));new=[k for k in keys if k not in self.cache[a]]
            for i in range(0,len(new),64):
                ks=new[i:i+64]
                logp=np.asarray(ks)@np.log(self.lam[a]).T+self.lw[a]
                val=np.exp(logp-logsumexp(logp,axis=1,keepdims=True))@self.q
                self.cache[a].update(zip(ks,val))
            out[idx]=np.array([self.cache[a][k] for k in keys])[inv]
        return out

def stable_top(v,k,tie):
    """Suppress arithmetic round-off in mathematical ties; shared tie order."""
    return top(np.round(v,12),k,tie)

def rows(seed,spec,posterior=None,alloc_writer=None,legacy_ties=False):
    g,full,p,obs,p20,p100,qs,ys,tie=generate(seed,spec)
    scores,ok=scores_for(g,full,p,obs,p20,p100)
    if posterior:
        for name,model in posterior.items():scores[name]=model.predict(full if name.startswith("known_full") else obs,g)
    diagnostics=[p[g==0].mean(),p[g==1].mean(),int(ok)]
    for k in SETTINGS["capacities"]:
        ref=top(scores["full_raw"],k,tie)
        ranker=top if legacy_ties else stable_top
        rankings={m:ranker(s,k,tie) for m,s in scores.items()}
        for mech,q in qs.items():
            if spec[4]=="outcome" and mech!="average":continue
            oracle=top(q,k,tie); y=ys[mech]
            for name,ids in [*rankings.items(),("latent_oracle",oracle)]:
                if name.startswith("known_") and mech!="average":continue
                yield [spec[0],seed,k,mech,name,*metric(ids,ref,oracle,g,q,y),*diagnostics]
        if alloc_writer is not None and k==40:
            q=qs["average"]; x=obs.sum(1); ids=[np.flatnonzero(g==a) for a in (0,1)]
            within=[i[top(x[i],k,tie[i])] for i in ids]
            for j in range(k+1):
                selected=np.concatenate((within[0][:j],within[1][:k-j]))
                alloc_writer.writerow([seed,j,q[selected].mean()])

def main():
    post={"known_obs20":KnownPosterior([.1,.7],20),"known_obs26":KnownPosterior([.1,.7],26),
          "known_full26":KnownPosterior([1.,1.],26)}
    with open("allocation.csv","w",newline="") as f:
        writer=csv.writer(f);writer.writerow(["seed","slots_L","precision"])
        def all_rows():
            for spec in SETTINGS["scenarios"]:
                print("main",spec[0],flush=True)
                for seed in range(*SETTINGS["seeds"]):
                    yield from rows(seed,spec,post if spec[0]=="severe" else None,writer if spec[0]=="severe" else None)
        write_gzip("main.csv.gz",all_rows(),HEADER)
    print("v3 replay",flush=True)
    spec=SETTINGS["scenarios"][2]
    def replay():
        for seed in range(*SETTINGS["replay_seeds"]):
            for r in rows(seed,spec,legacy_ties=True):
                if r[2]==40 and r[3]=="average":yield r
    write_gzip("replay.csv.gz",replay(),HEADER)
if __name__=="__main__":main()
