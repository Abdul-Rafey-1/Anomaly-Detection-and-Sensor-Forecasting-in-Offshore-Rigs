"""Stage 9E well-grouped Isolation Forest screening and native scoring."""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from sklearn.ensemble import IsolationForest

from .eligibility import ROOT, TABLES as PHASE9, digest, population
from .refinement_09f import bank, well_ids
from .temporal_features import CORE, OUT as FEATURES, S5

DATA = ROOT/"data/interim/phase_09/9e"
TABLES = PHASE9/"9e"
FIGURES = ROOT/"outputs/figures/phase_09/9e"
SEED = 42
META = ["well","instance","timestamp","stage","target","offset","normal_fit"]
SUPPORT = [s+"_complete" for s in S5]
COLS = META+CORE+SUPPORT
# Change one factor at a time around the baseline.
DESIGNS = {
    "base": (60,100,256,"S5","all","global",False),
    "trees200": (60,200,256,"S5","all","global",False),
    "trees300": (60,300,256,"S5","all","global",False),
    "samples512": (60,100,512,"S5","all","global",False),
    "samples1024": (60,100,1024,"S5","all","global",False),
    "context120": (120,100,256,"S5","all","global",False),
    "context300": (300,100,256,"S5","all","global",False),
    "s2": (60,100,256,"S2","all","global",False),
    "dynamics": (60,100,256,"S5","dynamics","global",False),
    "levels": (60,100,256,"S5","levels","global",False),
    "indicators": (60,100,256,"S5","all","global",True),
    "local": (60,100,256,"S5","all","local",False),
}
QUANTILES = [.99,.999,.9999,.99999,1.]
PERSISTENCE = [(1,1),(3,5)]
BUDGET = (.25,.01)


def write_json(name, payload):
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES/(name+".json")).write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


def read_json(name):
    return json.loads((TABLES/(name+".json")).read_text())


def table(name, data):
    TABLES.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(data).to_csv(TABLES/(name+".csv"),index=False,float_format="%.17g")


def registry():
    d=pd.read_csv(PHASE9/"normal_reference_instances.csv",
                  parse_dates=["reference_end","first_run_end"])
    return {s:d[d.sensor.eq(s)].set_index("instance") for s in S5}


def design_inputs(frame, design, refs=None):
    width,_,_,sensors,group,reference,indicators=design
    channels=S5 if sensors=="S5" else S5[:2]
    ready=frame[[s+"_complete" for s in channels]].to_numpy(dtype=bool).copy()
    values=frame[CORE].replace([np.inf,-np.inf],np.nan).copy()
    if reference=="local":
        means,scales={},{}
        for j,s in enumerate(channels):
            r=refs[s]
            ends=frame.instance.map(r.reference_end)
            ready[:,j] &= (frame.instance.map(r.usable).eq(True) &
                           frame.timestamp.gt(ends+pd.Timedelta(seconds=width)) &
                           frame.timestamp.le(frame.instance.map(r.first_run_end))).to_numpy()
            means[s]=frame.instance.map(r["mean"])
            scales[s]=frame.instance.map(r.sd).where(ready[:,j])
            for suffix in ["latest","sd","slope","recent","max_rate"]:
                c=s+"_"+suffix
                values[c]=(values[c]-means[s] if suffix=="latest" else values[c])/scales[s]
        for feature,a,b in [("pressure_difference","P-TPT","P-MON-CKP"),
                            ("pressure_corr","P-TPT","P-MON-CKP"),
                            ("temperature_pressure_corr","P-TPT","T-TPT")]:
            if a in scales and b in scales:
                good=scales[a].notna() & scales[b].notna()
                values[feature]=values[feature].where(good)
                if feature=="pressure_difference":
                    values[feature]=(values[feature]-means[a]+means[b])/np.hypot(scales[a],scales[b])
    columns=[name for name in CORE if any(name.startswith(s+"_") for s in channels)]
    joint=["temperature_pressure_corr"]
    if sensors=="S5":
        joint+=["pressure_difference","pressure_corr"]
    if group=="levels":
        columns=[c for c in columns if c.endswith("_latest")]+joint
    elif group=="dynamics":
        columns=[c for c in columns if not c.endswith("_latest")]+[c for c in joint if c.endswith("_corr")]
    else:
        columns+=joint
    x=values[columns].to_numpy(dtype=np.float64,copy=True)
    x[~np.isfinite(x)]=np.nan
    if indicators:
        x=np.column_stack((x,~ready))
        columns += [s+"_incomplete" for s in channels]
    return x,ready.sum(axis=1)>=2,columns


def train_model(x, design):
    median=np.zeros(x.shape[1])
    scale=np.ones(x.shape[1])
    for j, column in enumerate(x.T):
        finite=column[np.isfinite(column)]
        if len(finite):
            q1,median[j],q3=np.quantile(finite,[.25,.5,.75])
            scale[j]=q3-q1 if q3>q1 else 1.
    model=IsolationForest(n_estimators=design[1],max_samples=min(design[2],len(x)),random_state=SEED,n_jobs=1)
    model.fit(transform(x,median,scale))
    return model,median,scale


def transform(x, median, scale):
    z=(x-median)/scale
    return np.where(np.isfinite(z),z,0).astype(np.float32)


def model_path(name, fold):
    return DATA/"models"/f"{name}_{fold}.joblib"


def balanced_positions(frame, eligible):
    selected=[]
    for _, group in frame.loc[eligible].assign(position=np.flatnonzero(eligible)).groupby("well"):
        group=group.sort_values("timestamp")
        selected.extend(group.position.iloc[np.linspace(0,len(group)-1,min(480,len(group)),dtype=int)])
    return selected


def fit():
    (DATA/"models").mkdir(parents=True,exist_ok=True)
    folds=bank()
    refs=registry()
    audit=[]
    samples={w:pq.read_table(FEATURES/f"normal_candidates_{w}s.parquet").to_pandas() for w in (60,120,300)}
    for name,design in DESIGNS.items():
        d=samples[design[0]]
        assert d.normal_fit.all() and d.target.eq(0).all() and d.split.eq("train").all()
        for fold,fit_info in folds["models"].items():
            fit_wells=fit_info["fit_wells"]
            assert set(fit_wells)<=set(well_ids("train"))
            assert not any(folds["folds"][w]==fold for w in fit_wells)
            frame=d[d.well.isin(fit_wells)]
            x,eligible,columns=design_inputs(frame,design,refs)
            # Equal cap per contributing well and chronological coverage within each well.
            selected=balanced_positions(frame,eligible)
            tick=perf_counter()
            model,median,scale=train_model(x[selected],design)
            elapsed=perf_counter()-tick
            bundle=dict(model=model,median=median,scale=scale,columns=columns,design=design,fit_wells=fit_wells)
            joblib.dump(bundle,model_path(name,fold),compress=1)
            audit.append(dict(method=name,fold=fold,rows=len(selected),
                              contributing_wells=frame.iloc[selected].well.nunique(),
                              fit_seconds=elapsed,fit_wells="|".join(fit_wells)))
        print("Fitted",name,flush=True)
    table("fit_cost",audit)


def source(split,width):
    if split not in {"train","validation"}:
        raise ValueError("Reserved wells are sealed")
    allowed=set(well_ids(split))
    f=pq.ParquetFile(FEATURES/f"{split}_{width}s.parquet")
    for b in f.iter_batches(batch_size=65536,columns=COLS):
        d=b.to_pandas()
        assert set(d.well)<=allowed
        yield d


def predict(x, model, workers=None):
    values=transform(x,model["median"],model["scale"])
    scorer=model["model"].score_samples
    if workers is None or len(values)<8192:
        return -scorer(values)
    # Use bounded standard-library threads without Windows process pipes.
    return -np.concatenate(list(workers.map(scorer,np.array_split(values,4))))


def score_group(frame, names, split, loaded, refs, workers=None):
    result={}
    for name in names:
        design=DESIGNS[name]
        x,eligible,cols=design_inputs(frame,design,refs)
        score=np.full(len(frame),np.nan,np.float32)
        if eligible.any():
            model=loaded[name]
            assert frame.well.iloc[0] not in model["fit_wells"] and cols==model["columns"]
            score[eligible]=predict(x[eligible],model,workers)
        result[name]=score
    return result


def screen():
    """Compare ranking on a fixed every-61st-origin sample, never alarm rates."""
    from .anomaly_evaluation import ranking
    folds=bank()["folds"]
    refs=registry()
    timings={n:0. for n in DESIGNS}
    result={name:[] for name in DESIGNS}
    for width in (60,120,300):
        names=[n for n,v in DESIGNS.items() if v[0]==width]
        models={(n,f):joblib.load(model_path(n,f)) for n in names for f in set(folds.values())}
        for frame in source("train",width):
            frame=frame[frame.offset.mod(61).eq(0)&frame.target.ge(0)]
            for well,part in frame.groupby("well",sort=False):
                for name in names:
                    tick=perf_counter()
                    scores=score_group(part,[name],"train",{name:models[name,folds[well]]},refs)[name]
                    timings[name]+=perf_counter()-tick
                    good=np.isfinite(scores)
                    if good.any():
                        result[name].append(pd.DataFrame(dict(well=well,instance=part.instance.to_numpy()[good],
                            target=part.target.to_numpy()[good],score=scores[good])))
        print("Screened",width,flush=True)
    rows=[]
    for name,parts in result.items():
        d=pd.concat(parts)
        full=ranking(d.score.to_numpy(),d.target.to_numpy()==1)
        by_well=[]
        for _,g in d.groupby("well"):
            if g.target.nunique()==2:
                by_well.append(ranking(g.score.to_numpy(),g.target.to_numpy()==1)["ap"]-g.target.mean())
        rows.append(dict(method=name,**full,prevalence=d.target.mean(),rows=len(d),
                         event_recordings=d.loc[d.target.eq(1),"instance"].nunique(),
                         well_macro_ap_minus_prevalence=float(np.mean(by_well)),
                         inference_seconds=timings[name],width=DESIGNS[name][0]))
    table("screen",rows)
    ranked=pd.DataFrame(rows).sort_values(["well_macro_ap_minus_prevalence","event_recordings"],ascending=False)
    alternatives=ranked[ranked.method.ne("base")].method
    finalists=["base",alternatives.iloc[0]]
    write_json("screen_selection",dict(finalists=finalists,screen_stride=61,designs=DESIGNS,seed=SEED))
    print("Native finalists",finalists,flush=True)


def native(split):
    if split not in {"train","validation"}:
        raise ValueError("Reserved wells are sealed")
    if split=="validation":
        names=list(read_json("frozen")["settings"])
        write_json("validation_receipt",dict(frozen_sha256=digest(TABLES/"frozen.json")))
    else:
        names=read_json("screen_selection")["finalists"]
    names=[n for n in names if n in DESIGNS]
    refs=registry()
    folds=bank()["folds"]
    directory=DATA/split
    directory.mkdir(parents=True,exist_ok=True)
    costs={n:0. for n in names}
    # Store each context independently, preserving exact native keys.
    for width in sorted({60,*[DESIGNS[n][0] for n in names]}):
        active=[n for n in names if DESIGNS[n][0]==width]
        writers={}
        models={}
        tail={}
        workers=ThreadPoolExecutor(max_workers=4)
        try:
            for frame in source(split,width):
                for well,d in frame.groupby("well",sort=False):
                    fold=folds[well] if split=="train" else "final"
                    for name in active:
                        if (name,fold) not in models:
                            models[name,fold]=joblib.load(model_path(name,fold))
                    scored={}
                    for n in active:
                        tick=perf_counter()
                        scored.update(score_group(d,[n],split,{n:models[n,fold]},refs,workers))
                        costs[n]+=perf_counter()-tick
                    if width==60:
                        complete=d[SUPPORT].sum(axis=1)
                        scored["missingness"]=np.where(complete.ge(2),5-complete,np.nan).astype("float32")
                    time=d.timestamp.to_numpy(dtype="datetime64[ns]")
                    instance=d.instance.to_numpy()
                    reset=np.r_[True,(np.diff(time)!=np.timedelta64(1,"s"))|(instance[1:]!=instance[:-1])]
                    if well in tail:
                        old_id, old_time=tail[well]
                        reset[0]=(old_id!=instance[0] or time[0]-old_time!=np.timedelta64(1,"s"))
                    tail[well]=instance[-1],time[-1]
                    out=pa.Table.from_pandas(d[META].assign(reset=reset,**scored),preserve_index=False)
                    if well not in writers:
                        writers[well]=pq.ParquetWriter(directory/f"{well}_{width}.parquet",out.schema,compression="zstd")
                    writers[well].write_table(out)
        finally:
            workers.shutdown()
            for writer in writers.values():
                writer.close()
        print(split,width,"native seconds written",flush=True)
    table(f"{split}_inference_cost",[dict(method=n,seconds=v) for n,v in costs.items()])


if __name__=="__main__":
    {"fit":fit,"screen":screen,"train":lambda:native("train"),"validation":lambda:native("validation")}[sys.argv[1]]()
