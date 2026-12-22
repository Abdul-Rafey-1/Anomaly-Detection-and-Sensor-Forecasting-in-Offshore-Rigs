"""Training-only operating points and frozen held-out well evaluation."""
import json
import sys

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .anomaly_calibration import alarm,history_age,quantile_grid
from .anomaly_evaluation import counts,events,event_summary,grouped_uncertainty,metrics,ranking,sum_counts
from .forecast_residual_detectors import OUT as D_DATA
from .refinement_09f import OUT as F_DATA
from .refinement_evaluation_09f import inventory
from .statistical_09c import DATA as C_DATA,TABLES as C_TABLES
from .isolation_forest_09e import (DATA,TABLES,DESIGNS,QUANTILES,PERSISTENCE,BUDGET,
                                     digest,read_json,table,write_json,well_ids,model_path)

KEY=["instance","timestamp"]
META=[*KEY,"stage","target","normal_fit","reset"]
LEGACY={"9D","9F"}


def passing(m):
    return bool(m["false_per_hour"]<=BUDGET[0] and m["normal_flag_fraction"]<=BUDGET[1])


def load_ledger(split,well,names):
    result=None
    for name in names:
        if name in DESIGNS or name=="missingness":
            width=DESIGNS[name][0] if name in DESIGNS else 60
            file=DATA/split/f"{well}_{width}.parquet"
            cols=META+[name] if result is None else KEY+[name]
            frame=pq.read_table(file,columns=cols).to_pandas()
        elif name=="9D":
            frame=pq.read_table(D_DATA/split/f"{well}_scores.parquet",
                                columns=KEY+["Naive_instant"]).to_pandas().rename(columns={"Naive_instant":name})
        elif name=="9F":
            frozen=json.loads((F_DATA/"frozen.json").read_text())
            score=frozen["primary"]
            frame=pq.read_table(F_DATA/split/f"{well}.parquet",columns=KEY+[score]).to_pandas().rename(columns={score:name})
        elif name.startswith("9C_"):
            score=name[3:]
            frame=pq.read_table(C_DATA/split/f"{well}.parquet",columns=KEY+[score]).to_pandas().rename(columns={score:name})
        else:
            raise ValueError(name)
        if result is None:
            result=frame
        elif not result[KEY].equals(frame[KEY]):
            # Stable temporal alignment when archives use a different file order.
            result=result.merge(frame,on=KEY,how="left",validate="one_to_one",indicator=True,sort=False)
            assert result.pop("_merge").eq("both").all()
            continue
        else:
            result[name]=frame[name].to_numpy()
    return result


def threshold(values,setting,reset):
    cutoff=setting["threshold"]
    return alarm(values,np.inf if cutoff is None else cutoff,(setting["k"],setting["n"]),reset)


def summary(values,labels,parts,ev):
    return dict(**metrics(sum_counts(parts)),**ranking(np.concatenate(values),np.concatenate(labels)),**event_summary(ev))


def training_grid(method):
    source=[]
    normal=[]
    inv=inventory("train")
    for w in well_ids("train"):
        d=load_ledger("train",w,[method])
        s=d[method].to_numpy()
        valid=np.isfinite(s)
        y=d.stage.to_numpy()
        reset=d.reset.to_numpy()
        normal.append(s[valid&d.normal_fit.to_numpy()])
        ids,codes=np.unique(d.instance,return_inverse=True)
        n_events=int(inv.loc[ids,["transient","developed"]].sum(axis=1).gt(0).sum())
        onset_candidates=inv.loc[ids].query("onset_status=='observable'").onset.dropna()
        observable={}
        clock=d.timestamp.to_numpy(dtype="datetime64[s]")
        edges=np.r_[0,np.flatnonzero(codes[1:]!=codes[:-1])+1,len(codes)]
        for a,b in zip(edges[:-1],edges[1:]):
            onset=onset_candidates.get(ids[codes[a]])
            if onset is not None:
                at=a+np.searchsorted(clock[a:b],np.datetime64(onset,"s"))
                if at<b and clock[at]==np.datetime64(onset,"s") and valid[at]:
                    observable[codes[a]]=at
        abnormal=valid&((y==1)|(y==2))
        source.append((s,valid,y,reset,codes.astype("int32"),n_events,observable,history_age(valid,reset),clock,abnormal))
    normal=np.concatenate(normal)
    cutoffs=quantile_grid(normal,QUANTILES)
    rows=[]
    for k,n in PERSISTENCE:
        for q,t in [*cutoffs.items(),(None,np.inf)]:
            parts,well_recall,delays=[],[],[]
            hits=0
            for s,valid,y,reset,codes,n_events,observable,age,clock,abnormal in source:
                active,start=alarm(s,t,(k,n),reset,age)
                parts.append(counts(y,valid,active,start))
                hit_count=np.unique(codes[active&abnormal]).size
                hits+=hit_count
                if n_events:
                    well_recall.append(hit_count/n_events)
                if observable:
                    positions=np.flatnonzero(start&abnormal)
                    code_at_start=codes[positions]
                    for code,at in observable.items():
                        match=positions[(code_at_start==code)&(positions>=at)]
                        if len(match):
                            delays.append(float((clock[match[0]]-clock[at])/np.timedelta64(1,"s")))
            m=metrics(sum_counts(parts))
            rows.append(dict(method=method,threshold=None if np.isinf(t) else float(t),quantile=q,k=k,n=n,
                normal_calibration_rows=len(normal),detected_events=int(hits),well_macro_event_recall=float(np.mean(well_recall)),
                median_delay_seconds=float(np.median(delays)) if delays else np.nan,budget_met=passing(m),**m))
    return rows


def freeze():
    contestants=read_json("screen_selection")["finalists"]
    rows=[]
    for method in [*contestants,"missingness"]:
        rows.extend(training_grid(method))
        table("threshold_grid",rows)
        print("Calibrated",method,flush=True)
    d=pd.DataFrame(rows)
    ranked=d[d.budget_met].sort_values(["well_macro_event_recall","recall","median_delay_seconds","false_per_hour","normal_flag_fraction"],
                                      ascending=[False,False,True,True,True],kind="stable")
    settings={}
    for r in ranked.drop_duplicates("method").itertuples():
        settings[r.method]=dict(threshold=None if pd.isna(r.threshold) else float(r.threshold),
                               quantile=None if pd.isna(r.quantile) else float(r.quantile),k=int(r.k),n=int(r.n))
    primary=ranked[ranked.method.isin(contestants)].method.iloc[0]
    write_json("frozen",dict(primary=primary,settings=settings,selection="Training budget, then well-macro coverage-adjusted event recall, abnormal observation recall and detection delay.",
         models={n:digest(model_path(n,"final")) for n in contestants}))
    print("Frozen",primary,settings[primary],flush=True)


def legacy_settings():
    d=json.loads((D_DATA/"selected_detector.json").read_text())
    f=json.loads((F_DATA/"frozen.json").read_text())
    settings={"9D":d["settings"]["Naive_instant"],"9F":f["settings"][f["primary"]]}
    path=C_TABLES/"frozen_detector.json"
    if path.exists() and (C_DATA/"validation").exists() and len(list((C_DATA/"validation").glob("*.parquet")))==5:
        c=json.loads(path.read_text())
        for name in dict.fromkeys([c["primary"],"rolling_z","robust_z","rolling_sd","fixed_local","P-MON-CKP"]):
            settings["9C_"+name]=c["settings"][name]
    return settings


def evaluate_case(method,setting,shared=(),split="validation",details=False,anchor=None):
    inv=inventory(split)
    parts=[]; ev=[]; values=[]; labels=[]; well_rows=[]; classes={}
    # A Stage 9E native ledger supplies the canonical chronology for every comparator.
    cols=list(dict.fromkeys([anchor or "base",method,*shared]))
    for well in well_ids(split):
        d=load_ledger(split,well,cols)
        scores=d[method].to_numpy()
        stage=d.stage.to_numpy()
        active,starts=threshold(scores,setting,d.reset.to_numpy())
        mask=np.isfinite(scores)
        for other in shared:
            mask &= np.isfinite(d[other].to_numpy())
        y=mask & d.target.ge(0).to_numpy()
        c=counts(stage,mask,active,starts)
        e=events(d,mask,active,starts,inv,well)
        if shared:
            e=[r for r in e if r["monitored"]]
        parts.append(c);ev.extend(e);values.append(scores[y]);labels.append(stage[y]!=0)
        if details:
            well_rows.append(dict(well=well,**summary([scores[y]],[stage[y]!=0],[c],e)))
            folders=d.instance.map(inv.folder).to_numpy()
            for code in np.unique(folders):
                select=folders==code
                group=classes.setdefault(int(code),[[],[],[],[],set()])
                group[0].append(scores[y&select]);group[1].append(stage[y&select]!=0)
                group[2].append(counts(stage[select],mask[select],active[select],starts[select]))
                group[3].extend(r for r in e if r["folder"]==code)
                if (y&select).any(): group[4].add(well)
    result=summary(values,labels,parts,ev)
    for metric in ["ap","roc_auc","precision","recall","f1","event_recall","coverage_adjusted_recall","false_per_hour"]:
        x=[r[metric] for r in well_rows if np.isfinite(r[metric])]
        if details: result["well_macro_"+metric]=float(np.mean(x)) if x else np.nan
    return (dict(**result,budget_met=passing(result)),well_rows,
            [dict(folder=k,wells=len(v[4]),**summary(*v[:4])) for k,v in classes.items()],ev)


def evaluate():
    frozen=read_json("frozen")
    assert read_json("validation_receipt")["frozen_sha256"]==digest(TABLES/"frozen.json")
    settings=frozen["settings"]
    legacy=legacy_settings()
    primary=frozen["primary"]
    metrics_rows=[]; wells=[]; classes=[]; event_rows=[]; ci=[]; training_coverage=[]
    for split in ["train","validation"]:
        group=settings if split=="train" else {**settings,**legacy}
        for method,setting in group.items():
            m,w,c,e=evaluate_case(method,setting,split=split,details=split=="validation")
            tag=dict(method=method,split=split)
            metrics_rows.append(dict(**tag,**m))
            wells.extend(dict(**tag,**r) for r in w);classes.extend(dict(**tag,**r) for r in c)
            if split=="validation":
                event_rows.extend(dict(**tag,**r) for r in e)
                ci.extend(dict(**tag,**r) for r in grouped_uncertainty(w))
            else:
                for folder in sorted({r["folder"] for r in e}):
                    group_events=[r for r in e if r["folder"]==folder]
                    training_coverage.append(dict(method=method,folder=folder,
                        wells=len({r["well"] for r in group_events if r["monitored"]}),**event_summary(group_events)))
            print(split,method,m["detected_events"],flush=True)
    table("performance",metrics_rows);table("well_performance",wells);table("class_performance",classes)
    table("event_evaluation",event_rows);table("cluster_intervals",ci)
    table("training_class_coverage",training_coverage)
    shared=[]
    other_forest=next(n for n in settings if n in DESIGNS and n!=primary)
    for other in [*legacy,"missingness",other_forest]:
        pair=(primary,other)
        for name in pair:
            m,*_=evaluate_case(name,({**settings,**legacy})[name],shared=pair)
            shared.append(dict(comparator=other,method=name,**m))
    if primary!="base":
        for other in [n for n in ("9C_rolling_sd","9D","9F") if n in legacy]:
            pair=("base",other)
            for name in pair:
                m,*_=evaluate_case(name,({**settings,**legacy})[name],shared=pair)
                shared.append(dict(comparator="base_vs_"+other,method=name,**m))
    table("shared_performance",shared)
    grid=pd.read_csv(TABLES/"threshold_grid.csv").query("method==@primary")
    chosen=settings[primary]
    rows=[]
    for r in grid[(grid.k==chosen["k"]) & (grid.n==chosen["n"])].itertuples():
        point=dict(k=r.k,n=r.n,threshold=None if pd.isna(r.threshold) else float(np.float32(r.threshold)))
        m,*_=evaluate_case(primary,point)
        rows.append(dict(method=primary,quantile=r.quantile,**point,**m))
    table("validation_tradeoff",rows)
    write_json("comparators",dict(available=list(legacy),stage9c_available=any(n.startswith("9C_") for n in legacy)))


if __name__=="__main__":
    {"freeze":freeze,"evaluate":evaluate}[sys.argv[1]]()
