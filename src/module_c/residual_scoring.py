"""Write native residual detections in well-partitioned Parquet files."""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from .eligibility import TABLES, consecutive, digest, onset, population, save
from .preprocessing import S5, recording, spans
from .forecast_residual_detectors import C, OUT, WARMUP, combine, finite_paths, robust, roll

FAMILIES = ("Naive","SES","Holt","ARIMA")
CORE = [f"{family}_{score}" for family in FAMILIES for score in ["instant","rmse"]]
PRIMARY = CORE
CONTROLS = ["Naive_mean","Naive_top2","Naive_mae","Naive_bias","Naive_raw_PTPT",
            "Naive_120","Naive_300","Naive_h5","Naive_h30","ARIMA_h5","ARIMA_h30",
            "Naive_S2",*["Naive_"+s for s in S5],
            "Naive_local","ARIMA_local","missingness","constant","no_alert"]
SCORE_NAMES = PRIMARY + CONTROLS


def commissioning(rows, clock):
    """Read reference times from the offline certification registry."""
    if rows is None or not rows.certified_prefix.iloc[0]:
        return None
    start = clock.get_loc(rows.reference_start.iloc[0])
    stop = clock.get_loc(rows.reference_end.iloc[0])+1
    end = clock.get_loc(rows.first_run_end.iloc[0])+1
    assert stop-start == C["local_state_seconds"]+C["local_scale_seconds"] and stop<=end
    return start,stop,end


def segment(values, kit, local=None):
    n=len(values)
    outputs={}
    traces={}
    mats={}
    local_scores={}
    finite=np.column_stack([consecutive(np.isfinite(v))>=61 for v in values.T])
    for family in FAMILIES:
        horizons = [1,5,30] if family in ["Naive","ARIMA"] else [1]
        instant=np.full((n,len(S5)),np.nan)
        sustained=np.full_like(instant,np.nan)
        auxiliary={}
        if family=="Naive":
            auxiliary={k:np.full_like(instant,np.nan) for k in ["mae","bias","120","300"]}
        for h in horizons[1:]:
            auxiliary[f"h{h}"]=np.full_like(instant,np.nan)
        loc=np.full_like(instant,np.nan)
        for j,s in enumerate(S5):
            v=values[:,j]
            selection=kit[s]
            method=selection["arima"] if family=="ARIMA" else family
            fit=selection["methods"][method]
            forecast=finite_paths(v,method,fit["params"],horizons,issued=True)
            history=consecutive(np.isfinite(v))
            for h,p in forecast.items():
                traces[f"{family}_{h}_{s}"]=p
                e=np.where(history>=WARMUP+h,v-p,np.nan)
                center,scale,*_=fit["reference"][str(h)]
                z=(e-center)/scale
                if h==1:
                    instant[:,j]=np.abs(z)
                    sustained[:,j]=roll(z,60,"rmse")
                    if family=="Naive":
                        auxiliary["mae"][:,j]=roll(z,60,"mae")
                        auxiliary["bias"][:,j]=roll(z,60,"bias")
                        for window in [120,300]:
                            auxiliary[str(window)][:,j]=roll(z,window,"rmse")
                        if j==0:
                            outputs["Naive_raw_PTPT"]=np.where(finite[:,j],abs(e),np.nan)
                else:
                    auxiliary[f"h{h}"][:,j]=roll(z,60,"rmse")
            if local is not None and family in ["Naive","ARIMA"]:
                a,b,end=local
                if np.isfinite(v[a:b]).all():
                    f=finite_paths(v[a:end],method,fit["params"],[1])[1]
                    e=v[a:end]-f
                    center,scale,*_=robust(e[C["local_state_seconds"]:b-a],fit["floor"])
                    z=(e-center)/scale
                    # The first evaluated forecast origin follows commissioning.
                    z[:b-a+1]=np.nan
                    loc[a:end,j]=roll(z,60,"rmse")
        instant[~finite]=np.nan
        outputs[family+"_instant"]=combine(instant)
        outputs[family+"_rmse"]=combine(sustained)
        mats[family+"_rmse"]=sustained
        for k,v in auxiliary.items():
            outputs[f"{family}_{k}"]=combine(v)
        if family in ["Naive","ARIMA"]:
            local_scores[family+"_local"]=loc
            outputs[family+"_local"]=combine(loc)
        if family=="Naive":
            outputs["Naive_mean"]=combine(instant,"mean")
            outputs["Naive_top2"]=combine(instant,"top2")
            outputs["Naive_S2"]=combine(sustained[:,:2])
            for j,s in enumerate(S5):
                outputs["Naive_"+s]=sustained[:,j]
    monitor=np.isfinite(outputs["Naive_instant"])
    outputs["constant"]=np.where(monitor,0.,np.nan)
    outputs["no_alert"]=outputs["constant"].copy()
    # Direction frozen a priori. More missing histories means greater score.
    outputs["missingness"]=np.where(monitor,5-finite.sum(1),np.nan)
    strongest={}
    for family,a in mats.items():
        strongest[family+"_sensor"]=np.where(np.isfinite(a).sum(1)>=2,
                             np.argmax(np.where(np.isfinite(a),a,-np.inf),axis=1),-1).astype("int8")
    return outputs,traces,strongest


def score(split):
    settings=json.loads((OUT/"forecasters.json").read_text())
    if split=="validation":
        assert (OUT/"selected_detector.json").exists(), "Freeze training selection before validation"
        freeze_receipt={name:digest(OUT/name) for name in ["forecasters.json","selected_detector.json"]}
        (OUT/"validation_inputs.json").write_text(json.dumps(freeze_receipt,indent=2))
    pop=population()
    ds=pop[pop.split==split]
    refs=pd.read_csv(TABLES/"normal_reference_instances.csv",
                     parse_dates=["reference_start","reference_end","first_run_end"])
    registry={i:g for i,g in refs.groupby("instance",sort=False)}
    dest=OUT/split
    dest.mkdir(parents=True,exist_ok=True)
    events=[]
    for well,g in ds.groupby("well"):
        fold=settings["folds"][well] if split=="train" else "final"
        model=settings["models"][fold]
        assert well not in model["fit_wells"] and len(g)>0
        writers={}
        try:
            for r in g.itertuples():
                clock,x,y,label=recording(r)
                if not len(clock):
                    continue
                first,status,_=onset(y)
                if first is not None and first and clock[first]-clock[first-1]!=pd.Timedelta(seconds=1):
                    status="interval censored by clock gap"
                events.append(dict(instance=r.instance,well=well,folder=r.folder_class,
                    onset=clock[first] if status=="observable" else pd.NaT,onset_status=status,
                    first_labelled_abnormal=clock[first] if first is not None else pd.NaT,
                    transient=int((y==1).sum()),developed=int((y==2).sum())))
                local=commissioning(registry.get(r.instance),clock)
                for a,b in spans(clock):
                    source=x[a:b]
                    scores,forecast,winner=segment(source,model["sensors"],local if a==0 else None)
                    indices=np.arange(b-a)
                    ids = pa.DictionaryArray.from_arrays(np.zeros(b-a,dtype=np.int8),[r.instance])
                    meta=dict(timestamp=clock[a:b],instance=ids,stage=y[a:b].astype("int8"),
                              label=label[a:b],normal_age=consecutive(y[a:b]==0).astype("int32"),
                              reset=indices==0)
                    wide={k:np.asarray(scores[k],dtype="float32") for k in SCORE_NAMES}
                    score_table=pa.table(dict(**meta,**wide,**winner))
                    trace_meta=dict(timestamp=clock[a:b],instance=ids)
                    for h in [1,5,30]:
                        trace_meta[f"origin_{h}s"] = clock[a:b]-pd.Timedelta(seconds=h)
                    actual={f"actual_{s}":source[:,j] for j,s in enumerate(S5)}
                    forecasts=pa.table(dict(**trace_meta,**actual,**forecast))
                    for key,table in [("scores",score_table),("forecasts",forecasts)]:
                        if key not in writers:
                            writers[key]=pq.ParquetWriter(dest/f"{well}_{key}.parquet",table.schema,compression="zstd")
                        writers[key].write_table(table,row_group_size=100000)
        finally:
            for w in writers.values():
                w.close()
        print("Scored",split,well,flush=True)
    save("residual_detector_"+split+"_inventory",events)


if __name__=="__main__":
    score(sys.argv[1])

