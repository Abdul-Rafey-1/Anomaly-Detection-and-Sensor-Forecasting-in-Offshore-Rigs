"""Prepare one chronological commissioning block per recording, with no inference labels."""
import numpy as np
import pandas as pd
from .eligibility import TABLES,population,save,consecutive
from .preprocessing import OUT,S5,CONTEXTS,LOCAL,recording,initialization,spans,adaptive_center
from .temporal_features import STRIDE

def commissioning_offset(stage,last_contiguous):
    """Archived supervision stands in for external certification of this earlier interval."""
    ends=np.flatnonzero(consecutive(stage[:last_contiguous]==0)>=LOCAL)
    return int(ends[0]+1-LOCAL) if len(ends) else None

def local_masks(values,clock,w,reference_end_offset,scale):
    """Pure inference rule. The registry supplies the commissioned offset and scales."""
    masks=np.zeros(values.shape,dtype=bool)
    a,b=next(iter(spans(clock)))
    if reference_end_offset is None:return masks
    for j,s in enumerate(scale):
        if np.isfinite(s):
            masks[:b,j]=(consecutive(np.isfinite(values[:b,j]))>=w+1)&(np.arange(b)>reference_end_offset+w)
    return masks

def run():
    population_frame=population().query("split!='test'")
    initial=pd.read_csv(TABLES/"anomaly_preprocessing_instances.csv")
    old_delay=pd.read_csv(TABLES/"detection_delay_eligibility.csv")
    counts=[];delays=[];refs=[];adaptive=[]
    for r in population_frame.itertuples():
        t,x,y,_=recording(r)
        if not len(t):continue
        events=np.flatnonzero(np.isin(y,[1,2]))
        onset=int(events[0]) if len(events) else None
        status="no labelled anomaly" if onset is None else (
            "observable" if onset>0 and y[onset-1]==0 else "interval censored by unknown"
            if (y[:onset]==0).any() else "left censored")
        _,end=next(iter(spans(t)))
        start=commissioning_offset(y,end)
        end_ref=start+LOCAL-1 if start is not None else None
        mu,sd=initialization(x[start:start+LOCAL] if start is not None else x[:0],LOCAL if start is not None else 0)
        for j,s in enumerate(S5):
            refs.append(dict(instance=r.instance,well=r.well,split=r.split,folder=r.folder_class,sensor=s,
                certified_prefix=LOCAL if start is not None else 0,usable=np.isfinite(sd[j]),mean=mu[j],sd=sd[j],
                reference_start=t[start] if start is not None else pd.NaT,
                reference_end=t[end_ref] if end_ref is not None else pd.NaT,
                reference_end_offset=end_ref,first_run_end=t[end-1]))
        for w in CONTEXTS:
            m=local_masks(x,t,w,end_ref,sd)
            masks={"S5":m.sum(axis=1)>=2,"S2":m[:,:2].all(axis=1),**dict(zip(S5,m.T))}
            normal_fit=(consecutive(y==0)>=w+1)&(r.split=="train")
            for name,ok in masks.items():
                h=dict(instance=r.instance,well=r.well,split=r.split,folder=r.folder_class,
                       window=w,configuration=name,reference="local")
                counts.append(dict(**h,rows=len(y),eligible_normal=int((ok&(y==0)).sum()),
                    eligible_transient=int((ok&(y==1)).sum()),eligible_developed=int((ok&(y==2)).sum()),
                    unknown=int((y==3).sum()),missing_or_warmup=int((~ok&(y!=3)).sum()),
                    event=bool((ok&np.isin(y,[1,2])).any()),fit_normal=int((ok&normal_fit).sum())))
                if onset is not None:
                    post=np.flatnonzero(ok&np.isin(y,[1,2])&(np.arange(len(t))>=onset))
                    delays.append(dict(**h,onset_status=status,onset=t[onset],
                        delay_eligible=bool(status=="observable" and ok[onset]),
                        first_available=t[post[0]] if status=="observable" and len(post) else pd.NaT))
            if w==60 and end_ref is not None and r.split=="train" and onset is not None:
                for j,s in enumerate(S5):
                    if not np.isfinite(sd[j]):continue
                    past=adaptive_center(x[:,j]).to_numpy()
                    keep=m[:,j]&np.isfinite(past)&np.isin(y,[1,2])&(np.arange(len(t))%STRIDE==0)
                    if keep.any():
                        adaptive.append(dict(instance=r.instance,well=r.well,folder=r.folder_class,sensor=s,
                            fixed=np.median(abs(x[keep,j]-mu[j])/sd[j]),
                            adaptive=np.median(abs(x[keep,j]-past[keep])/sd[j])))
    if not (TABLES/"strict_first_reference_instances.csv").exists():
        save("strict_first_reference_instances",pd.read_csv(TABLES/"normal_reference_instances.csv"))
    if not (TABLES/"strict_first_local_coverage.csv").exists():
        save("strict_first_local_coverage",initial[initial.reference=="local"])
    save("normal_reference_instances",refs)
    save("anomaly_preprocessing_instances",pd.concat([initial[initial.reference=="global"],pd.DataFrame(counts)],ignore_index=True))
    save("detection_delay_eligibility",pd.concat([old_delay[old_delay.reference=="global"],pd.DataFrame(delays)],ignore_index=True))
    pd.DataFrame(adaptive,columns=["instance","well","folder","sensor","fixed","adaptive"]).to_csv(OUT/"adaptive_instances.csv",index=False)
    print("Prepared chronological commissioning registry",flush=True)

def apply_registry(frame,window,registry):
    """Replace strict first-row controls with the operational commissioning masks."""
    d=frame.copy()
    for sensor in S5:
        r=registry[registry.sensor.eq(sensor)].set_index("instance")
        end=d.instance.map(pd.to_datetime(r.reference_end))
        first_run_end=d.instance.map(pd.to_datetime(r.first_run_end))
        d[sensor+"_local"]=(
            d[sensor+"_complete"] & d.instance.map(r.usable).eq(True)
            & d.timestamp.gt(end+pd.Timedelta(seconds=window))
            & d.timestamp.le(first_run_end))
    ready=d[[s+"_local" for s in S5]]
    d["S5_local"]=ready.sum(axis=1)>=2
    d["S2_local"]=ready.iloc[:,:2].all(axis=1)
    return d

if __name__=="__main__":run()

