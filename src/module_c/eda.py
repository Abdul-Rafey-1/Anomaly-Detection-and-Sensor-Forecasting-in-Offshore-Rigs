"""Bounded Stage 9A audit. Sensors are read only for proposed training wells."""
import numpy as np
import pandas as pd
from .eligibility import *
from src.audit import sensor_quality

def count(a):
    return np.bincount(a,minlength=4)

def views(finite):
    for config,sensors in CFG["configs"].items():
        x=finite[:,[SENSORS.index(s) for s in sensors]]
        yield config,"complete",x.all(1)
        yield config,"any_two",x.sum(1)>=2
    for sensor,x in zip(SENSORS,finite.T):
        yield sensor,"single",x

def scope_rows(meta,clock,y,x,config_rows,res,init,base):
    for step in CFG["resolutions_seconds"]:
        t,z,v=(clock,y,x) if step==1 else aggregate(clock,y,x,step)
        finite=np.isfinite(v)
        for config,policy,mask in views(finite):
            a=(z==1)|(z==2)
            if step==1:
                config_rows.append(dict(**meta,configuration=config,policy=policy,
                    normal=int((mask&(z==0)).sum()),transient=int((mask&(z==1)).sum()),
                    developed=int((mask&(z==2)).sum()),point_event=bool((mask&a).any())))
            if policy=="single" and config not in CFG["configs"]["S6"]:continue
            j=[SENSORS.index(s) for s in CFG["configs"].get(config,[config])]
            required=1 if policy=="single" else 2 if policy=="any_two" else len(j)
            lengths=np.column_stack([consecutive(finite[:,k]) for k in j])
            for w in CFG["contexts_seconds"]:
                ok=(lengths>=int(np.ceil(w/step))).sum(1)>=required
                res.append(dict(**meta,step_s=step,window_s=w,configuration=config,policy=policy,
                    bins=len(z),mixed=int((z==4).sum()),normal=int((ok&(z==0)).sum()),
                    abnormal=int((ok&a).sum()),point_event=bool((ok&a).any())))
            if step!=1:continue
            i=base
            prior=np.column_stack([consecutive(finite[:,k]&(z==0)) for k in j])
            at=prior[i-1]*finite[i,j] if i is not None and i>0 else np.zeros(len(j))
            for w in CFG["reference_seconds"]:
                init.append(dict(**meta,configuration=config,policy=policy,reference_s=w,
                    delay_eligible=bool((at>=w).sum()>=required),
                    normal_reference_origins=int(((prior>=w).sum(1)>=required).sum())))

def describe(meta,y,x,stats,changes,pairs,records):
    for j,s in enumerate(SENSORS):
        v=x[:,j];finite=np.isfinite(v)
        streak=consecutive(np.r_[False,finite[1:] & (v[1:]==v[:-1])])
        groups={}
        for k,name in enumerate(STAGES[:3]):
            ix=np.flatnonzero((y==k)&finite)
            if not len(ix):continue
            q=v[ix];sample=q[np.linspace(0,len(q)-1,min(1200,len(q)),dtype=int)]
            sd=q.std(ddof=1) if len(q)>1 else np.nan
            # Slope spans native sample time, with gaps left visible in the denominator.
            ts=ix-ix.mean();slope=(ts@(q-q.mean()))/(ts@ts) if len(q)>1 else np.nan
            adjacent=(y[1:]==k)&(y[:-1]==k)&finite[1:]&finite[:-1]
            left=v[:-1][adjacent];right=v[1:][adjacent]
            lag=np.corrcoef(left,right)[0,1] if len(left)>2 and np.ptp(left)>0 and np.ptp(right)>0 else np.nan
            groups[name]=(q.mean(),np.median(q),sd,slope,sample,lag,len(q))
        stats.append(dict(**meta,sensor=s,rows=len(v),finite=int(finite.sum()),absent=not finite.any(),
            constant=finite.any() and np.ptp(v[finite])==0,frozen=bool((streak>=CFG["frozen_seconds"]-1).any()),
            frozen_seconds=int((streak>=CFG["frozen_seconds"]-1).sum()),
            normal_sd=groups.get("normal",[0,0,np.nan])[2],
            abnormal_sd=v[finite&np.isin(y,[1,2])].std(ddof=1) if (finite&np.isin(y,[1,2])).sum()>1 else np.nan,
            **{f"{name}_{key}":value for k,name in enumerate(STAGES) for key,value in
               [("rows",int((y==k).sum())),("finite",int((finite&(y==k)).sum()))]}))
        # Actual trailing mean versus an earlier disjoint 60-s mean, on finite normal ownership.
        q=pd.Series(v)
        rolling=q.rolling(60,min_periods=60)
        shift=rolling.mean()-rolling.mean().shift(60)
        rolling_sd=rolling.std()
        for name,g in groups.items():
            k=STAGES.index(name);use=y==k
            records.append(dict(**meta,sensor=s,stage=name,mean=g[0],median=g[1],sd=g[2],slope_per_s=g[3],acf1=g[5],
                observations=g[6],rolling_sd_median=rolling_sd[use].median(),rolling_mean_shift_median=shift[use].median()))
        for a,b in [("normal","transient"),("normal","developed"),("transient","developed")]:
            if a not in groups or b not in groups:continue
            g,h=groups[a],groups[b]
            samples=np.r_[g[4],h[4]]
            cuts=np.unique(np.quantile(samples,np.linspace(0,1,21)))
            overlap=1. if len(cuts)==1 else np.minimum(np.histogram(g[4],cuts)[0]/len(g[4]),
                                                    np.histogram(h[4],cuts)[0]/len(h[4])).sum()
            diff=h[1]-g[1]
            changes.append(dict(**meta,sensor=s,contrast=a+"_to_"+b,mean_change=h[0]-g[0],median_change=diff,
                absolute_change=abs(diff),relative_change=diff/abs(g[1]) if g[1]!=0 else np.nan,sd_change=h[2]-g[2],
                slope_change=h[3]-g[3],acf1_change=h[5]-g[5],histogram_overlap=overlap))
    for s1,s2 in [("P-TPT","T-TPT"),("P-TPT","P-MON-CKP"),("P-ANULAR","P-JUS-CKGL"),("QGL","P-JUS-CKGL")]:
        a,b=x[:,SENSORS.index(s1)],x[:,SENSORS.index(s2)]
        for k,name in enumerate(STAGES[:3]):
            ok=(y==k)&np.isfinite(a)&np.isfinite(b)
            if ok.sum()>=3 and np.ptp(a[ok])>0 and np.ptp(b[ok])>0:
                pairs.append(dict(**meta,sensor_a=s1,sensor_b=s2,stage=name,pearson=np.corrcoef(a[ok],b[ok])[0,1],
                                  paired_rows=int(ok.sum())))

def scan():
    d=population();inventory=[];stats=[];changes=[];pairs=[];stages=[];config=[];res=[];init=[]
    for n,r in enumerate(d.itertuples(),1):
        meta=dict(instance=r.instance,well=r.well,folder=r.folder_class)
        if r.split=="test":
            raw_counts=np.array([r.rows-r.unknown-r.transient_rows-r.developed_rows,r.transient_rows,r.developed_rows,r.unknown])
            removed=r.rows-r.owned_seconds
            inventory.append(dict(**meta,provenance="sealed metadata",rows=r.rows,owned=r.owned_seconds,
                observed_onset=r.onset_time,onset_status="metadata only",normal_history_s=r.owned_history_s,
                **dict(zip(STAGES,raw_counts)),
                **{f"owned_{s}_lower":max(0,int(v)-removed) for s,v in zip(STAGES,raw_counts)},
                **{f"owned_{s}_upper":min(int(v),r.owned_seconds) for s,v in zip(STAGES,raw_counts)}))
            continue
        train=r.split=="train"
        raw=load(r,SENSORS if train else [])
        t=pd.DatetimeIndex(raw.timestamp)
        assert len(t)==r.rows and t[0]==r.start and t[-1]==r.end
        assert (np.diff(t.to_numpy())==np.timedelta64(1,"s")).all()
        stage=labels(raw,r.folder_class)
        raw_counts=count(stage)
        assert tuple(raw_counts[1:])==(r.transient_rows,r.developed_rows,r.unknown)
        i,_,_=onset(stage)
        assert (pd.isna(r.onset_time) if i is None else t[i]==r.onset_time)
        start=t.searchsorted(r.owner_start)
        y=stage[start:];clock=t[start:]
        assert len(y)==r.owned_seconds
        i,status,h=onset(y)
        owned_counts=count(y)
        inventory.append(dict(**meta,provenance="native training" if train else "native labels only",rows=r.rows,
            owned=len(y),observed_onset=clock[i] if i is not None else pd.NaT,onset_status=status,normal_history_s=h,
            **dict(zip(STAGES,raw_counts)),**{f"owned_{s}":int(v) for s,v in zip(STAGES,owned_counts)},
            **{f"owned_{s}_{bound}":int(v) for s,v in zip(STAGES,owned_counts) for bound in ["lower","upper"]}))
        if train and len(y):
            x=raw[SENSORS].iloc[start:].to_numpy(dtype=float,copy=True);x[~np.isfinite(x)]=np.nan
            describe(meta,y,x,stats,changes,pairs,stages)
            scope_rows(meta,clock,y,x,config,res,init,i if status=="observable" else None)
        if n%100==0:print("Audited",n,"recordings",flush=True)
    inv=pd.DataFrame(inventory).merge(d[["instance","split","existing_split","assignment","start","end","owner_start","duration_s"]],on="instance")
    for name,data in [("anomaly_dataset_inventory",inv),("sensor_instance_coverage",stats),("stage_sensor_statistics",stages),
        ("paired_sensor_statistics",changes),("cross_sensor_correlations",pairs),("configuration_instances",config),
        ("resolution_instances",res),("initialization_instances",init)]:save(name,data)
if __name__=="__main__":scan()

