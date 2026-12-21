"""Compact causal features. Full-resolution matrices are written in bounded batches."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from .eligibility import population,save,consecutive
from .preprocessing import S5,OUT,CONTEXTS,LOCAL,OPTIONS,recording,metadata,initialization,spans,adaptive_center

BASE=["latest","sd","slope","recent","max_rate"]
CROSS=["pressure_difference","pressure_corr","temperature_pressure_corr"]
CORE=[s+"_"+k for s in S5 for k in BASE]+CROSS
CANDIDATES=["mean","net","diff_sd"]
STRIDE=OPTIONS["fit_sample_stride_seconds"]
PER_FILE=OPTIONS["fit_sample_cap_per_recording"]
NORMAL_CAP=OPTIONS["fit_sample_cap_per_well"]

def window_features(x,w,diagnostic=False):
    """Single contiguous segment. Only sensor measurements enter this calculation."""
    n=w+1; result={};mask={}; series={}
    for j,s in enumerate(S5):
        v=pd.Series(x[:,j])
        r=v.rolling(n,min_periods=n)
        finite=v.notna()
        good=consecutive(finite.to_numpy())>=n
        mask[s]=good
        count=finite.rolling(n,min_periods=1).sum()
        result[s+"_missing_fraction"]=1-count/np.minimum(np.arange(len(v))+1,n)
        mean=r.mean();sd=r.std()
        # Window covariance with absolute sample index gives slope per second.
        idx=pd.Series(np.arange(len(v),dtype=float))
        slope=r.cov(idx,ddof=0)/((n*n-1)/12)
        difference=v.diff()
        finite_window=r.max().eq(r.min())
        values=dict(latest=v,sd=sd.mask(finite_window,0),slope=slope.mask(finite_window,0),
            recent=v.rolling(11,min_periods=11).mean()-mean,
            max_rate=difference.abs().rolling(w,min_periods=w).max())
        if diagnostic:
            values.update(mean=mean,net=v-v.shift(w),diff_sd=difference.rolling(w,min_periods=w).std())
        for key,value in values.items():
            result[s+"_"+key]=value.where(good)
        series[s]=(v,sd,mean)
    p,ps,pm=series["P-TPT"]
    c,cs,cm=series["P-MON-CKP"]
    t,ts,tm=series["T-TPT"]
    result["pressure_difference"]=(p-c).where(mask["P-TPT"]&mask["P-MON-CKP"])
    for name,v,sd,mu in [("pressure_corr",c,cs,cm),("temperature_pressure_corr",t,ts,tm)]:
        good=(ps>1e-8*np.maximum(1,abs(pm)))&(sd>1e-8*np.maximum(1,abs(mu)))
        result[name]=p.rolling(n,min_periods=n).corr(v).where(good).clip(-1,1)
    return pd.DataFrame(result,dtype="float32"),pd.DataFrame(mask)

def balanced_sample(d):
    """Take deterministic equal spacing within each well after capping each recording."""
    blocks=[]
    for _,g in d.groupby("well",sort=False):
        if len(g)>NORMAL_CAP:g=g.iloc[np.linspace(0,len(g)-1,NORMAL_CAP,dtype=int)]
        blocks.append(g)
    return pd.concat(blocks,ignore_index=True)

def evaluation_masks(frame,configuration="S5",reference="global"):
    """Apply label masks only after inference. Delay uses the separate event ledger."""
    if reference not in {"global","local"}:raise ValueError(reference)
    column = (configuration+"_"+reference if configuration in {"S5","S2"} else
              configuration+("_complete" if reference=="global" else "_local"))
    eligible=frame[column]
    abnormal=eligible&frame.target.eq(1)
    return pd.DataFrame({"inference":eligible,"normal":eligible&frame.target.eq(0),
        "anomaly":abnormal,"event":abnormal,"transient":abnormal&frame.stage.eq(1),
        "developed":abnormal&frame.stage.eq(2),"normal_fit":eligible&frame.normal_fit})

def write():
    OUT.mkdir(parents=True,exist_ok=True)
    inventory=population()
    users=inventory[inventory.split.ne("test")]
    assert users.groupby("split").well.nunique().to_dict()=={"train":29,"validation":5}
    writers={};coverage=[];samples={w:[] for w in CONTEXTS};descriptive=[];references=[];delays=[]
    try:
        for row_number,r in enumerate(users.itertuples(),1):
            clock,x,y,original=recording(r)
            if not len(x):continue
            meta=metadata(clock,y,original)
            i=np.flatnonzero(np.isin(y,[1,2]))
            onset_i=int(i[0]) if len(i) else None
            eligible_normal=consecutive(y==0)
            # Fixed chronological policy: certify first 300 owned seconds or withhold local reference.
            first_end=next(iter(spans(clock)))[1]
            certified=LOCAL if len(y)>=LOCAL and first_end>=LOCAL and (y[:LOCAL]==0).all() else 0
            mu,sd=initialization(x,certified)
            for j,s in enumerate(S5):
                references.append(dict(instance=r.instance,well=r.well,split=r.split,folder=r.folder_class,
                    sensor=s,certified_prefix=certified,usable=bool(np.isfinite(sd[j])),mean=mu[j],sd=sd[j],
                    reference_start=clock[0] if certified else pd.NaT,
                    reference_end=clock[LOCAL-1] if certified else pd.NaT))
            for w in CONTEXTS:
                pieces=[];candidates=[];deltas=[]
                for a,b in spans(clock):
                    for start in range(a,b,50000):
                        left=max(a,start-max(w,LOCAL)-1);end=min(b,start+50000)
                        f,m=window_features(x[left:end],w,diagnostic=r.split=="train")
                        drop=start-left
                        f=f.iloc[drop:].reset_index(drop=True);m=m.iloc[drop:].reset_index(drop=True)
                        ids=np.arange(start,end)
                        mm=meta.iloc[start:end].reset_index(drop=True).copy()
                        mm["instance"]=r.instance;mm["well"]=r.well;mm["folder"]=np.int8(r.folder_class)
                        mm["split"]=r.split;mm["offset"]=ids.astype("int32")
                        mm["normal_fit"]=((eligible_normal[ids]>=w+1)&(ids-a>=w)&(r.split=="train"))
                        local=m.to_numpy()&np.isfinite(sd)&(ids[:,None]>=LOCAL+w)&(a==0)
                        for j,s in enumerate(S5):
                            mm[s+"_complete"]=m[s].to_numpy()
                            mm[s+"_local"]=local[:,j]
                        masks={"S5":m.sum(axis=1).to_numpy()>=2,"S2":m[S5[:2]].all(axis=1).to_numpy()}
                        for name,mask in masks.items():
                            local_ok=local.sum(1)>=2 if name=="S5" else local[:,:2].all(1)
                            mm[name+"_global"]=mask
                            mm[name+"_local"]=local_ok
                        combined=pd.concat([mm,f],axis=1)
                        fields=list(mm)+CORE+[s+"_missing_fraction" for s in S5]
                        batch=pa.Table.from_pandas(combined[fields],preserve_index=False)
                        key=r.split,w
                        if key not in writers:
                            writers[key]=pq.ParquetWriter(OUT/f"{r.split}_{w}s.parquet",batch.schema,compression="zstd")
                        writers[key].write_table(batch)
                        pieces.append(combined.iloc[:,:len(mm.columns)])
                        if r.split=="train":
                            keep=(ids%STRIDE==0)&((mm.target==1)|mm.normal_fit)
                            if keep.any():candidates.append(combined[keep.to_numpy()].copy())
                            if w==60 and certified:
                                for j,s in enumerate(S5):
                                    if not np.isfinite(sd[j]):continue
                                    past=adaptive_center(x[left:end,j]).iloc[drop:].to_numpy()
                                    valid=local[:,j]&np.isfinite(past)&(ids%STRIDE==0)&mm.target.eq(1).to_numpy()
                                    for k in np.flatnonzero(valid):
                                        v=x[ids[k],j]
                                        deltas.append((s,abs((v-mu[j])/sd[j]),abs((v-past[k])/sd[j])))
                m=pd.concat(pieces,ignore_index=True)
                policies={name:(m[name+"_global"],m[name+"_local"]) for name in ["S5","S2"]}
                policies.update({s:(m[s+"_complete"],m[s+"_local"]) for s in S5})
                for name,(glob,loc) in policies.items():
                    for scope,eligible in [("global",glob),("local",loc)]:
                        ok=eligible.to_numpy()
                        row=dict(instance=r.instance,well=r.well,split=r.split,folder=r.folder_class,
                            window=w,configuration=name,reference=scope,rows=len(m),eligible_normal=int((ok&(y==0)).sum()),
                            eligible_transient=int((ok&(y==1)).sum()),eligible_developed=int((ok&(y==2)).sum()),
                            unknown=int((y==3).sum()),missing_or_warmup=int((~ok&(y!=3)).sum()),
                            event=bool((ok&np.isin(y,[1,2])).any()),
                            fit_normal=int((ok&m.normal_fit.to_numpy()).sum()))
                        coverage.append(row)
                        if onset_i is not None:
                            obs=bool(m.onset_observable.iloc[0])
                            supported=np.flatnonzero(ok&(y!=3)&(np.arange(len(y))>=onset_i))
                            delays.append(dict(instance=r.instance,well=r.well,split=r.split,folder=r.folder_class,
                                window=w,configuration=name,reference=scope,onset_status=m.onset_status.iloc[0],
                                onset=clock[onset_i],delay_eligible=bool(obs and ok[onset_i]),
                                first_available=clock[supported[0]] if obs and len(supported) else pd.NaT))
                if candidates:
                    c=pd.concat(candidates,ignore_index=True)
                    normal=c[c.normal_fit]
                    anomaly=c[c.target==1]
                    def cap(d,n):return d.iloc[np.linspace(0,len(d)-1,min(n,len(d)),dtype=int)] if len(d) else d
                    samples[w].append(cap(normal,PER_FILE))
                    descriptive.append(pd.concat([cap(normal,128),cap(anomaly[anomaly.stage==1],128),
                                                  cap(anomaly[anomaly.stage==2],128)]).assign(window=w))
                if deltas:
                    z=pd.DataFrame(deltas,columns=["sensor","fixed","adaptive"]).groupby("sensor").median().reset_index()
                    z.assign(instance=r.instance,well=r.well,folder=r.folder_class).to_csv(
                        OUT/"adaptive_instances.csv",mode="a",header=not (OUT/"adaptive_instances.csv").exists(),index=False)
            if row_number%100==0:print("Feature recordings",row_number,flush=True)
    finally:
        for writer in writers.values():writer.close()
    for w,blocks in samples.items():
        candidate=pd.concat(blocks,ignore_index=True)
        balanced_sample(candidate).to_parquet(OUT/f"normal_candidates_{w}s.parquet",index=False)
    pd.concat(descriptive,ignore_index=True).to_parquet(OUT/"descriptive.parquet",index=False)
    save("anomaly_preprocessing_instances",coverage)
    save("detection_delay_eligibility",delays)
    save("normal_reference_instances",references)

if __name__=="__main__":
    p=OUT/"adaptive_instances.csv"
    if p.exists():p.unlink()
    write()

