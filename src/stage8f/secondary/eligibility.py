"""Recheck secondary native eligibility and joint initialization/calibration feasibility."""
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import DATA,TABLES,FILES,HERE,ROOT,CFG
from experiments.stage_8f.eligibility import inspect
from src.stage8f.normalization import inputs,usable,MIN
T=TABLES/"secondary";OUT=DATA/"8fg"
def save(name,data):
    T.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(data).to_csv(T/(name+".csv"),index=False,float_format="%.12g")

def run():
    OUT.mkdir(parents=True,exist_ok=True)
    rows=[];quality=[];grid=[]
    for r in FILES.itertuples():
        a,b,c=inspect(r,[("main",60,30)])
        rows.extend(v for v in a if v["stride_min"]==1)
        quality.extend(v for v in b if v["stride_min"]==1)
        grid.extend(v[v.stride_min==1] for v in c)
    audit=pd.DataFrame(rows)
    audit["configuration"]="secondary"
    g=pd.concat(grid,ignore_index=True)
    g.to_parquet(OUT/"eligibility.parquet",index=False,compression="zstd")
    save("event_eligibility",audit)
    quality=pd.DataFrame(quality)
    quality["configuration"]="secondary"
    save("sensor_completeness",quality)
    summary=[]
    for c,f in [("all",audit),*audit.groupby("folder")]:
        p=f[f.eligible & f.onset.notna()]
        summary.append(dict(folder=c,events90=f.full_duration.sum(),exact_native=f.exact_native.sum(),
             exact_grid=f.exact_grid.sum(),events=len(p),event_wells=p.well.nunique(),positives=f.positives.sum(),
             negatives=f.negatives.sum(),normal_hours=f.normal_seconds.sum()/3600,
             imbalance=f.negatives.sum()/f.positives.sum() if f.positives.sum() else np.nan))
    save("eligibility",summary)
    # Availability screen with 30 fit + 30 error-reference + 60 input minutes.
    bins,_=inputs();screen=[]
    for name,f in bins.groupby("instance",sort=False):
        q=g[g.instance==name].copy()
        if q.empty:continue
        ix=pd.DatetimeIndex(f.origin).get_indexer(q.origin)
        x=f[CFG["sensors"]].to_numpy()
        good=np.zeros((len(q),5),bool)
        for i,k in enumerate(ix):
            if k<119 or f.origin.iloc[k]-f.origin.iloc[k-119]!=119*MIN:continue
            block=x[k-119:k+1]
            complete=np.isfinite(block).all(0)
            ref=block[30:60]
            # A missing or quiet early naive error scale is unusable.
            errors=np.diff(block[29:60],axis=0)
            good[i]=complete&usable(ref.mean(0),ref.std(0,ddof=1))&usable(block[:30].mean(0),errors.std(0,ddof=1))
        q=q[good.sum(1)>=2]
        screen.append(q)
    available=pd.concat(screen,ignore_index=True)
    available.to_parquet(OUT/"initialization_screen.parquet",index=False)
    periods=[];retained=[]
    for well in pd.read_csv(TABLES/"stage8f_outer_folds.csv").well:
        q=available[available.well==well].sort_values("origin")
        length=int(np.searchsorted(q.normal_seconds.cumsum(),14400))+1
        cal=q.iloc[:length]
        if cal.normal_seconds.sum()<14400 or not cal.target.eq(0).all():
            periods.append(dict(well=well,status="insufficient or uncertified first four monitoring hours"));continue
        restart=cal.origin.max()+31*MIN
        ev=q[q.origin>=restart+120*MIN]
        retained.append(ev)
        periods.append(dict(well=well,status="duration screen passes",calibration_hours=cal.normal_seconds.sum()/3600,
                            restart=restart,events=ev[ev.target==1].instance.nunique(),origins=len(ev)))
    save("feasibility_checkpoint",periods)
    p=pd.concat(retained,ignore_index=True)
    save("feasibility_events",p[p.target==1][["instance","well","folder"]].drop_duplicates())
    print(pd.DataFrame(summary).to_string(index=False))
    print("Screened post-calibration opportunities",p[p.target==1].instance.nunique(),"events",
          p[p.target==1].well.nunique(),"event wells",flush=True)
if __name__=="__main__":run()

