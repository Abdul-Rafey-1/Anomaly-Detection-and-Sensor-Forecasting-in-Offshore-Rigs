"""Whole-well weighted resampling of frozen predictions, including score ties."""
import numpy as np
import pandas as pd

METRICS=["ap","ap_lift","event_recall","coverage_adjusted_recall","false_per_hour",
         "normal_flag_fraction","median_lead_s"]
def draws(wells,replicates=2000,seed=42):
    return np.random.default_rng(seed).multinomial(len(wells),np.full(len(wells),1/len(wells)),size=replicates)

def divide(a,b):
    return np.divide(a,b,out=np.full(np.broadcast_shapes(np.shape(a),np.shape(b)),np.nan),where=b!=0)

def evaluate(frame,events,wells,eligible,counts,chunk=32):
    """A multiplicity weights complete well histories. Starts are never regenerated."""
    lookup={w:i for i,w in enumerate(wells)}
    wi=frame.well.map(lookup).to_numpy()
    score=frame.score.to_numpy();y=frame.target.to_numpy()==1
    unique,group=np.unique(-score,return_inverse=True)
    pos=np.zeros((len(unique),len(wells)));total=pos.copy()
    np.add.at(pos,(group,wi),y.astype(int));np.add.at(total,(group,wi),1)
    normal=~y
    def sums(value):
        return np.bincount(wi,weights=np.asarray(value,dtype=float),minlength=len(wells))
    hours=sums(frame.normal_seconds)/3600
    false=sums(frame.start.to_numpy()&normal)
    normals=sums(normal);flagged=sums(frame.flag.to_numpy()&normal)
    eventcounts=np.zeros(len(wells));hits=eventcounts.copy()
    for w,g in events.groupby("well"):
        eventcounts[lookup[w]]=len(g);hits[lookup[w]]=g.hit.sum()
    ans={k:np.full(len(counts),np.nan) for k in METRICS}
    for start in range(0,len(counts),chunk):
        c=counts[start:start+chunk]
        p=c@pos.T;t=c@total.T
        cumulative_p=np.cumsum(p,axis=1);cumulative_t=np.cumsum(t,axis=1)
        precision=divide(cumulative_p,cumulative_t)
        denominator=p.sum(axis=1)
        ap=divide(np.nansum(precision*p,axis=1),denominator)
        prevalence=divide(denominator,t.sum(axis=1))
        sl=slice(start,start+len(c))
        ans["ap"][sl]=ap;ans["ap_lift"][sl]=divide(ap,prevalence)
    ans["event_recall"]=divide(counts@hits,counts@eventcounts)
    ans["coverage_adjusted_recall"]=divide(counts@hits,counts@eligible)
    ans["false_per_hour"]=divide(counts@false,counts@hours)
    ans["normal_flag_fraction"]=divide(counts@flagged,counts@normals)
    success=events[events.hit].dropna(subset=["lead_s"])
    if len(success):
        ids=success.well.map(lookup).to_numpy();leads=success.lead_s.to_numpy()
        for i,c in enumerate(counts):
            values=np.repeat(leads,c[ids])
            if len(values):ans["median_lead_s"][i]=np.median(values)
    return pd.DataFrame(ans)

def interval(values):
    v=np.asarray(values);finite=v[np.isfinite(v)]
    return dict(lower95=np.quantile(finite,.025) if len(finite) else np.nan,
                upper95=np.quantile(finite,.975) if len(finite) else np.nan,
                defined_replicates=len(finite),undefined_replicates=len(v)-len(finite))

