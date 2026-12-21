"""Separate causal feature cache, with fresh post-calibration references."""
import warnings
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import DATA,TABLES,SENSORS,save
from ..normalization import inputs,usable,MIN
from ..minute_diagnostics import runs
from ..temporal_features import read,KEY
from .core import features,block
from ..forecasters import timeline,select

OUT=DATA/"8fg"
METHODS=["Naive","SES","Holt","AR100","AR110"]
TEMP=[s+"_"+k for s in SENSORS for k in ["mean","sd","slope","recent"]]+["pressure_drop","pressure_corr","pt_corr"]
RES=[s+"_"+k for s in SENSORS for k in ["bias","sd","positive","negative"]]
FLAGS=[s+"_"+k for s in SENSORS for k in ["missing_fraction","incomplete"]]+["available_temporal","available_residual"]

def compute(b,g):
    n=len(g);raw=np.full((n,60,5),np.nan);mu=np.full((n,5),np.nan);sd=mu.copy()
    residual={m:np.full((n,20),np.nan) for m in METHODS}
    optional=np.full((n,10),np.nan)
    candidates={m:np.full((n,15),np.nan) for m in METHODS}
    for name,f in b.groupby("instance",sort=False):
        dest=np.flatnonzero(g.instance.eq(name))
        if not len(dest):continue
        for j,s in enumerate(SENSORS):
            for run in runs(f,s):
                if len(run)<90:continue
                clock=pd.DatetimeIndex(run.origin);x=run[s].to_numpy()
                idx=clock.get_indexer(g.origin.iloc[dest]);ok=idx>=89;where=dest[ok];ix=idx[ok,None]+np.arange(-59,1)
                ref=x[idx[ok,None]+np.arange(-89,-59)];mean=ref.mean(1);scale=ref.std(1,ddof=1)
                raw[where,:,j]=x[ix];mu[where,j]=mean;sd[where,j]=scale
                for method in METHODS:
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            _,_,_,z,_,_=timeline(x,method)
                        safe=idx[ok]>=119;wi=where[safe]
                        stats=block(z[ix[safe]-30])
                        residual[method][wi,j*4:(j+1)*4]=stats[:,:4]
                        candidates[method][wi,j*3:(j+1)*3]=stats[:,4:]
                    except (ValueError,RuntimeError,FloatingPointError,np.linalg.LinAlgError):pass
            clock=pd.DatetimeIndex(f.origin);idx=clock.get_indexer(g.origin.iloc[dest])
            ok=idx>=59;where=dest[ok];ix=idx[ok,None]+np.arange(-59,1)
            contiguous=(clock[idx[ok]]-clock[idx[ok]-59])==59*MIN
            where=where[contiguous];ix=ix[contiguous]
            missing=f[s+"_missing_fraction"].to_numpy()[ix].mean(1)
            optional[where,j*2]=missing;optional[where,j*2+1]=missing>0
    z=(raw-mu[:,None,:])/np.where(usable(mu,sd),sd,np.nan)[:,None,:]
    temporal,_=features(z,raw,[mu,sd,None])
    temporal.columns=TEMP
    d=pd.concat([g.reset_index(drop=True),temporal],axis=1)
    d["available_temporal"]=np.isfinite(z).all(1).sum(1)
    for j,col in enumerate(FLAGS[:10]):d[col]=optional[:,j]
    extra={}
    for method,a in residual.items():
        valid=usable(mu,sd)
        for j in range(5):a[~valid[:,j],j*4:(j+1)*4]=np.nan
        for j,key in enumerate(RES):extra[method+"__"+key]=a[:,j]
        for j,sensor in enumerate(SENSORS):
            candidates[method][~valid[:,j],j*3:(j+1)*3]=np.nan
            for k,name in enumerate(["absolute","slope","sum"]):
                extra[method+"__"+sensor+"_"+name]=candidates[method][:,j*3+k]
    return pd.concat([d,pd.DataFrame(extra)],axis=1)

def build():
    OUT.mkdir(parents=True,exist_ok=True)
    b,_=inputs()
    g=pd.read_parquet(OUT/"eligibility.parquet")
    from experiments.stage_8f.inputs import FILES
    g["onset"]=g.instance.map(FILES.set_index("instance").onset_time)
    original=compute(b,g);original["phase"]="training"
    original.to_parquet(OUT/"training_features.parquet",index=False,compression="zstd")
    periods=pd.read_csv(TABLES/"secondary/calibration_periods.csv",parse_dates=["restart"])
    meta=pd.read_parquet(OUT/"detector_scores.parquet")
    blocks=[]
    for well,q in meta.groupby("well",sort=False):
        bg=b[b.well==well];cal=q[q.phase=="calibration"];ev=q[q.phase=="evaluation"]
        c=compute(bg,cal[g.columns]);c["phase"]="calibration"
        cutoff=periods.set_index("well").loc[well,"restart"]
        e=compute(bg[bg.origin>cutoff],ev[g.columns]);e["phase"]="evaluation"
        blocks.extend([c,e])
    pd.concat(blocks,ignore_index=True).to_parquet(OUT/"monitoring_features.parquet",index=False,compression="zstd")
    print("Created secondary feature caches",flush=True)

def assemble(d,excluded,variant):
    recipe=select(pd.read_csv(TABLES/"forecast_by_well.csv"),excluded).set_index("sensor").method
    x=d[TEMP].copy()
    if variant!="RF-A":
        for s in SENSORS:
            for k in ["bias","sd","positive","negative"]:
                x["res_"+s+"_"+k]=d[recipe[s]+"__"+s+"_"+k]
    count=sum(d[recipe[s]+"__"+s+"_bias"].notna() for s in SENSORS)
    if variant=="RF-C":
        for key in FLAGS[:10]:x[key]=d[key]
        x["available_temporal"]=d.available_temporal
        x["available_residual"]=count
    eligible=d.available_temporal.ge(2)
    if variant!="RF-A":eligible &= count.ge(2)
    return x.astype("float32"),eligible,recipe
if __name__=="__main__":build()

