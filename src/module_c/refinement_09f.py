"""Stage 9F causal residual scales and scores, reusing archived native forecasts."""
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from .anomaly_evaluation import METADATA
from .eligibility import ROOT, TABLES as OLD_TABLES, consecutive, digest, population
from .forecast_residual_detectors import OUT as OLD, WARMUP, blocks, combine, errors, roll
from .preprocessing import S5
from .residual_scoring import FAMILIES

CONFIG = ROOT / "config/phase_09f.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
OUT, TABLES, FIGS = [ROOT / CFG[key] for key in ("data", "tables", "figures")]
W = CFG["rolling_seconds"]
PRIMARY = ["mad_max","iqr_max","floor_max","floor_mean","floor_rmse",
           "Holt_rmse","ARIMA_rmse"]
SINGLES = ["single_"+s for s in S5]
LOCAL = ["fixed_normal",*["local_"+f for f in FAMILIES]]
LEGACY = {"stage9d":"Naive_instant","stage9d_pjus":"Naive_P-JUS-CKGL"}
OTHER = ["SES_rmse","S2_rmse",*SINGLES,*LOCAL]
METHODS = PRIMARY+OTHER+list(LEGACY)


def table(name, data):
    TABLES.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(data).to_csv(TABLES/(name+".csv"),index=False,float_format="%.17g")


def save_json(name,data):
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/(name+".json")).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n")


def bank():
    return json.loads((OLD/"forecasters.json").read_text())


def well_ids(split):
    if split not in {"train","validation"}:
        raise ValueError("Stage 9F accepts only training or validation")
    return sorted(population().query("split==@split").well.unique())


def records(split, well, families):
    """Zip matched archive row groups and restore individual contiguous clock spans."""
    if split not in {"train","validation"} or not (OLD/split/f"{well}_scores.parquet").exists():
        raise ValueError("Recording outside Stage 9D development files")
    score=pq.ParquetFile(OLD/split/f"{well}_scores.parquet")
    forecasts=pq.ParquetFile(OLD/split/f"{well}_forecasts.parquet")
    forecast_cols=[f"actual_{s}" for s in S5]+[f"{f}_1_{s}" for f in families for s in S5]
    assert score.num_row_groups==forecasts.num_row_groups
    pieces=[]
    for i in range(score.num_row_groups):
        d=score.read_row_group(i,METADATA+list(LEGACY.values())).to_pandas()
        trace=forecasts.read_row_group(i,["timestamp","instance",*forecast_cols]).to_pandas()
        assert np.array_equal(d.timestamp.to_numpy(),trace.timestamp.to_numpy())
        assert d.instance.astype(str).equals(trace.instance.astype(str))
        if d.reset.iloc[0] and pieces:
            yield pd.concat(pieces,ignore_index=True)
            pieces.clear()
        # The Stage 9D writer starts a fresh row group per clock span.
        assert not d.reset.iloc[1:].any()
        pieces.append(pd.concat([d,trace[forecast_cols]],axis=1))
    if pieces:
        yield pd.concat(pieces,ignore_index=True)


def rolling_matrix(a, kind="rmse"):
    return np.column_stack([roll(v,W,kind) for v in a.T])


def row_values(d, family):
    actual=d[[f"actual_{s}" for s in S5]].to_numpy()
    predicted=d[[f"{family}_1_{s}" for s in S5]].to_numpy()
    return actual-predicted


def eligible_sensor(actual):
    return np.column_stack([consecutive(np.isfinite(v))>=WARMUP+1 for v in actual.T])


def learn_scales():
    """Reconstruct the original MAD, and fit both additions strictly inside each fold."""
    b=bank()
    normal={}
    floor_rows=[]
    for well in well_ids("train"):
        samples=[]
        for d in records("train",well,["Naive"]):
            keep=np.flatnonzero(d.normal_age.to_numpy()>=WARMUP+W+1)
            keep=keep[::CFG["floor_sample_stride"]]
            if len(keep)>CFG["floor_sample_cap_per_recording"]:
                keep=keep[np.linspace(0,len(keep)-1,CFG["floor_sample_cap_per_recording"],dtype=int)]
            actual=d[[f"actual_{s}" for s in S5]].to_numpy()
            e=row_values(d,"Naive")
            e[~eligible_sensor(actual)]=np.nan
            samples.append(e[keep])
        normal[well]=np.concatenate(samples)
        for j,s in enumerate(S5):
            x=normal[well][:,j]
            x=x[np.isfinite(x)]
            if len(x):
                floor_rows.append(dict(well=well,sensor=s,n=len(x),zero_fraction=np.mean(x==0),
                                       abs_q75=np.quantile(abs(x),CFG["floor_percentile"])))
        print("Normal scale sample",well,flush=True)
    q=pd.DataFrame(floor_rows)
    table("normal_floor_by_well",q)
    data=blocks(population())
    scales={}
    diag=[]
    for fold,model in b["models"].items():
        fit_wells=set(model["fit_wells"])
        scales[fold]={"fit_wells":sorted(fit_wells),"sensors":{}}
        for s in S5:
            broad=q[q.well.isin(fit_wells)&q.sensor.eq(s)]
            empirical=float(broad.abs_q75.median())
            source=[x for meta,x in data if meta.sensor==s and meta.well in fit_wells]
            sk=model["sensors"][s]
            scales[fold]["sensors"][s]={}
            for family in FAMILIES:
                name=sk["arima"] if family=="ARIMA" else family
                m=sk["methods"][name]
                residual=np.concatenate([errors(x,name,m["params"])[1] for x in source])
                center=float(np.median(residual))
                mad=float(1.4826*np.median(abs(residual-center)))
                iqr=float(np.subtract(*np.quantile(residual,[.75,.25]))/1.349)
                old=float(m["reference"]["1"][1])
                numerical=float(m["floor"])
                assert np.isclose(center,m["reference"]["1"][0]) and np.isclose(old,max(mad,numerical))
                effective=max(mad,empirical,numerical)
                info=dict(center=center,mad_scale=old,iqr_scale=max(iqr,numerical),floor_scale=effective,
                          empirical_floor=max(empirical,numerical))
                scales[fold]["sensors"][s][family]=info
                diag.append(dict(fold=fold,sensor=s,family=family,fit_wells=len(fit_wells),
                    floor_support_wells=len(broad),blocks=len(source),n=len(residual),
                    zero_fraction=np.mean(residual==0),uncapped_mad=mad,uncapped_iqr=iqr,
                    numerical_floor=numerical,typical_normal_step_floor=empirical,
                    normal_abs_q99=np.quantile(abs(residual),.99),normal_abs_max=np.max(abs(residual)),**info))
    table("scale_diagnostics",diag)
    save_json("scales",scales)


def certified_offsets(clock, record):
    """Certification metadata provides the closed normal interval and first-run end."""
    if record is None or pd.isna(record.reference_end):
        return None
    start=int(np.searchsorted(clock,np.datetime64(record.reference_start)))
    stop=int(np.searchsorted(clock,np.datetime64(record.reference_end)))+1
    if stop>len(clock) or stop-start!=300 or clock[start]!=np.datetime64(record.reference_start) or clock[stop-1]!=np.datetime64(record.reference_end):
        return None
    return start,stop


def local_scores(actual, residuals, ready, offsets, sensor_scales):
    """Keep a commissioning-level forecast fixed. All policies share the same sensors."""
    result={k:np.full(len(actual),np.nan) for k in LOCAL}
    if offsets is None:
        return result
    start,stop=offsets
    if stop>len(actual):
        return result
    prefix=actual[start:stop]
    good=np.isfinite(prefix).all(0)
    if good.sum()<2:
        return result
    window=slice(start+150,stop)
    floor=np.array([v["Naive"]["empirical_floor"] for v in sensor_scales.values()])
    level=np.median(prefix[:150,good],axis=0)
    policies={"fixed_normal":actual[:,good]-level,
              **{"local_"+f:v[:,good].copy() for f,v in residuals.items()}}
    for key,e in policies.items():
        ref=e[window]
        centers=np.median(ref,axis=0)
        scales=np.maximum(1.4826*np.median(abs(ref-centers),axis=0),floor[good])
        e[:stop+1]=np.nan
        e[~ready[:,good]]=np.nan
        result[key]=combine(rolling_matrix((e-centers)/scales))
    return result


def score_span(actual,predictions,sensor_scales,offsets):
    """Only archived forecasts, available sensor readings and a past reference enter scoring."""
    ready=eligible_sensor(actual)
    residuals={family:np.where(ready,actual-pred,np.nan) for family,pred in predictions.items()}
    n=residuals["Naive"]
    s=[sensor_scales[k]["Naive"] for k in S5]
    def scaled(a,kit,which):
        return (a-np.array([v["center"] for v in kit]))/np.array([v[which+"_scale"] for v in kit])
    inst={mode:abs(scaled(n,s,mode)) for mode in ("mad","iqr","floor")}
    out={mode+"_max":combine(z) for mode,z in inst.items()}
    out["floor_mean"]=combine(inst["floor"],"mean")
    rmse=rolling_matrix(inst["floor"])
    out["floor_rmse"]=combine(rmse)
    out["S2_rmse"]=combine(rmse[:,:2])
    out.update(dict(zip(SINGLES,rmse.T)))
    for f in ("SES","Holt","ARIMA"):
        kit=[sensor_scales[k][f] for k in S5]
        out[f+"_rmse"]=combine(rolling_matrix(scaled(residuals[f],kit,"floor")))
    out.update(local_scores(actual,residuals,ready,offsets,sensor_scales))
    return out,inst["mad"],n


def build(split):
    ids=well_ids(split)
    scales=json.loads((OUT/"scales.json").read_text())
    b=bank()
    legacy=json.loads((OLD/"selected_detector.json").read_text())["settings"]["Naive_instant"]["threshold"]
    if split=="validation":
        frozen=json.loads((OUT/"frozen.json").read_text())
        assert frozen["training_only"] and frozen["scales_sha256"]==digest(OUT/"scales.json")
        save_json("validation_receipt",{"frozen_sha256":digest(OUT/"frozen.json")})
    registry=pd.read_csv(OLD_TABLES/"normal_reference_instances.csv",parse_dates=["reference_start","reference_end"])
    refs={r.instance:r for r in registry.drop_duplicates("instance").itertuples() if r.split==split}
    path=OUT/split
    path.mkdir(parents=True,exist_ok=True)
    diagnostic=[]
    for well in ids:
        fold=b["folds"][well] if split=="train" else "final"
        assert well not in scales[fold]["fit_wells"]
        kit=scales[fold]["sensors"]
        tally={}
        hist={}
        with_writer=None
        try:
            for d in records(split,well,FAMILIES):
                instance=str(d.instance.iloc[0])
                clock=d.timestamp.to_numpy()
                actual=d[[f"actual_{s}" for s in S5]].to_numpy()
                pred={f:d[[f"{f}_1_{s}" for s in S5]].to_numpy() for f in FAMILIES}
                scores,z,e=score_span(actual,pred,kit,certified_offsets(clock,refs.get(instance)))
                scores={k:np.asarray(value,dtype=np.float32) for k,value in scores.items()}
                scores.update({k:d[v].to_numpy() for k,v in LEGACY.items()})
                if split=="train":
                    np.testing.assert_allclose(scores["mad_max"],scores["stage9d"],rtol=1e-6,equal_nan=True)
                    winner=np.argmax(np.where(np.isfinite(z),z,-np.inf),axis=1)
                    extreme=scores["stage9d"]>legacy
                    stage=d.stage.to_numpy()
                    for j,s in enumerate(S5):
                        for label in (0,1,2):
                            mask=(stage==label)&np.isfinite(z[:,j])
                            index=np.flatnonzero(mask)
                            if not len(index):
                                continue
                            sample=index[::max(1,int(np.ceil(len(index)/128)))]
                            tally.setdefault((s,label),[]).append((z[sample,j],abs(e[sample,j])))
                            key=(s,label)
                            x=hist.setdefault(key,[0,0,0.,0.])
                            x[0]+=len(index)
                            x[1]+=int((extreme&mask&(winner==j)).sum())
                            x[2]=max(x[2],float(np.max(z[index,j])))
                            x[3]=max(x[3],float(np.max(abs(e[index,j]))))
                frame=pa.Table.from_pydict({**{k:d[k] for k in METADATA},**scores})
                if with_writer is None:
                    with_writer=pq.ParquetWriter(path/f"{well}.parquet",frame.schema,compression="zstd")
                with_writer.write_table(frame,row_group_size=100000)
        finally:
            if with_writer is not None:
                with_writer.close()
        for (sensor,stage),(n,wins,zmax,emax) in hist.items():
            z,e=map(np.concatenate,zip(*tally[sensor,stage]))
            diagnostic.append(dict(well=well,fold=fold,sensor=sensor,stage=stage,n=n,
                max_score=zmax,max_raw_error=emax,legacy_extreme_winners=wins,
                sampled_n=len(z),score_q50=np.median(z),score_q99=np.quantile(z,.99),
                raw_abs_q50=np.median(e),raw_abs_q99=np.quantile(e,.99)))
        print("Scored",split,well,flush=True)
    if split=="train":
        table("legacy_extremes_by_well",diagnostic)


if __name__=="__main__":
    if sys.argv[1]=="scales":
        learn_scales()
    else:
        build(sys.argv[1])
