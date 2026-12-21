"""Training-only reference preparation, availability and descriptive feature summaries."""
import inspect
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest
from sklearn.utils import get_tags
from .eligibility import TABLES,save
from .preprocessing import OUT,S5,CONTEXTS
from .temporal_features import CORE,CANDIDATES

def fit_normal(frame,names):
    """Guard the fit population and derive global and robust summaries."""
    if not (frame.split.eq("train") & frame.target.eq(0) & frame.normal_fit).all():
        raise ValueError("Requires wholly normal training windows")
    rows=[]
    for name in names:
        v=frame[["well",name]].dropna()
        x=v[name]
        per=v.groupby("well")[name]
        center=per.median()
        within=(per.quantile(.75)-per.quantile(.25))/1.349
        center_global=center.median();within_scale=within[within>0].median()
        q=x.quantile([.25,.5,.75]);iqr=q.loc[.75]-q.loc[.25]
        scale=iqr/1.349
        floor=1e-8*max(1,abs(q.loc[.5])) if len(x) else np.nan
        robust=scale if scale>floor else np.nan
        standard=x.std()
        rows.append(dict(feature=name,n=len(x),wells=v.well.nunique(),mean=x.mean(),std=standard,
            median=q.loc[.5],iqr=iqr,robust_scale=robust,
            standard_usable=bool(standard>floor),robust_usable=bool(robust>floor),
            global_center=center_global,typical_within_well_scale=within_scale if within_scale>floor else np.nan,
            well_center_range=center.max()-center.min()))
    return pd.DataFrame(rows)

def transform(frame,scaling):
    """Apply frozen robust feature scaling. Missing or degenerate coordinates remain NaN."""
    s=scaling.set_index("feature").reindex(frame.columns)
    return ((frame-s["median"])/s["robust_scale"]).astype("float32")

def standardized_levels(features,references):
    """Global training-normal view. A deployment well is not needed to fit its center."""
    names=[s+"_latest" for s in S5]
    observed=features[names].copy()
    r=references.set_index("feature").reindex(names)
    return (observed-r.global_center)/r.typical_within_well_scale

def read_table(name):return pd.read_csv(TABLES/(name+".csv"))

def summarize():
    coverage=read_table("anomaly_preprocessing_instances")
    group=["split","folder","window","configuration","reference"]
    rows=[]
    for keys,g in coverage.groupby(group):
        events=g[g.event]
        counts=g[["eligible_normal","eligible_transient","eligible_developed","unknown",
                  "missing_or_warmup","fit_normal"]].sum().to_dict()
        known=sum(counts[k] for k in ["eligible_normal","eligible_transient","eligible_developed"])
        rows.append(dict(zip(group,keys),**counts,origins=known,hours=known/3600,
            events=len(events),event_wells=events.well.nunique(),recordings=g.instance.nunique(),
            wells=g.loc[g[["eligible_normal","eligible_transient","eligible_developed"]].sum(axis=1)>0,"well"].nunique()))
    save("anomaly_preprocessing_coverage",rows)
    table=pd.DataFrame(rows)
    rows=[]
    for key,g in coverage.groupby(["split","window","configuration","reference"]):
        e=g[g.event]
        rows.append(dict(zip(["split","window","configuration","reference"],key),
            normal=g.eligible_normal.sum(),transient=g.eligible_transient.sum(),developed=g.eligible_developed.sum(),
            events=len(e),event_wells=e.well.nunique(),normal_wells=g.loc[g.eligible_normal>0,"well"].nunique(),
            normal_hours=g.eligible_normal.sum()/3600,abnormal_hours=(g.eligible_transient+g.eligible_developed).sum()/3600))
    save("anomaly_context_comparison",rows)
    # Distinguish unavailable local commissioning from initial sensor-history failures.
    key=["instance","well","split","folder","window","configuration"]
    base=coverage[coverage.reference.eq("global")].merge(coverage[coverage.reference.eq("local")],on=key,suffixes=("_global","_local"))
    warmup=pd.concat([pd.read_parquet(OUT/f"{split}_60s.parquet",
        filters=[("offset","<",max(CONTEXTS))],columns=["instance","target","offset"])
        for split in ["train","validation"]],ignore_index=True)
    first=[]
    for w in CONTEXTS:
        g=warmup.loc[warmup.offset.lt(w)&warmup.target.ge(0)].groupby("instance").size()
        first.append(g.rename("elapsed_warmup_exclusions").reset_index().assign(window=w))
    base=base.merge(pd.concat(first,ignore_index=True),on=["instance","window"],how="left")
    base["elapsed_warmup_exclusions"]=base.elapsed_warmup_exclusions.fillna(0).astype("int64")
    base["sensor_history_exclusions"]=base.missing_or_warmup_global-base.elapsed_warmup_exclusions
    assert base.sensor_history_exclusions.ge(0).all()
    for stage in ["normal","transient","developed"]:
        base[stage+"_excluded_by_local_reference"]=base[f"eligible_{stage}_global"]-base[f"eligible_{stage}_local"]
    save("anomaly_reference_exclusions",base)
    ref=read_table("normal_reference_instances")
    rows=[]
    for key,g in ref.groupby(["split","folder","sensor"]):
        use=g[g.usable]
        rows.append(dict(zip(["split","folder","sensor"],key),recordings=len(g),wells=g.well.nunique(),
            certified_recordings=int((g.certified_prefix>0).sum()),usable_recordings=len(use),
            usable_wells=use.well.nunique(),unavailable_recordings=len(g)-len(use)))
    save("normal_reference_coverage",rows)
    diagnostics=[];sample_rows=[];redundancy=[];comparisons=[];availability=[]
    for w in CONTEXTS:
        c=pd.read_parquet(OUT/f"normal_candidates_{w}s.parquet")
        for control in ["S5","S2",*S5]:
            mask=c[control+"_global"] if control in ["S5","S2"] else c[control+"_complete"]
            q=c[mask].copy()
            cols=CORE if control=="S5" else [k for k in CORE if k.startswith(tuple(s+"_" for s in (S5[:2] if control=="S2" else [control])))]
            if control=="S2":cols+=["temperature_pressure_corr"]
            scaling=fit_normal(q,cols);diagnostics.append(scaling.assign(window=w,configuration=control))
            metadata=q[["instance","well","timestamp","split","target","normal_fit"]]
            result=pd.concat([metadata,transform(q[cols],scaling)],axis=1)
            result.to_parquet(OUT/f"normal_{control}_{w}s.parquet",index=False,compression="zstd")
            for well,g in q.groupby("well"):
                sample_rows.append(dict(window=w,configuration=control,well=well,origins=len(g),recordings=g.instance.nunique()))
        q=c[c.S5_global]
        for s in S5:
            for candidate,retained,reason in [("mean","latest","avoid duplicated level family"),
              ("net","slope","retain whole-window direction rather than two endpoints"),
              ("diff_sd","max_rate","retain single-step extremes; keep rolling SD as spread control")]:
                a,b=s+"_"+candidate,s+"_"+retained
                p=q[["well",a,b]].dropna()
                rho=p[a].corr(p[b],method="spearman") if p[a].nunique()>1 and p[b].nunique()>1 else np.nan
                redundancy.append(dict(window=w,candidate=a,retained=b,rho=rho,n=len(p),wells=p.well.nunique(),
                    near_duplicate=bool(abs(rho)>=.95 and len(p)>=100 and p.well.nunique()>=3),reason=reason))
    save("anomaly_scaling_diagnostics",pd.concat(diagnostics,ignore_index=True));save("normal_training_sample_summary",sample_rows)
    save("anomaly_feature_redundancy",redundancy)
    d=pd.read_parquet(OUT/"descriptive.parquet")
    for key,g in d.groupby(["window","folder","stage"]):
        for name in CORE:
            v=g[["well","instance",name]].dropna()
            availability.append(dict(zip(["window","folder","stage"],key),feature=name,sampled_rows=len(g),
                finite_rows=len(v),recordings=v.instance.nunique(),wells=v.well.nunique()))
    save("anomaly_feature_availability",availability)
    for w in CONTEXTS:
        e=d[d.window==w]
        norms=e[e.normal_fit].groupby(["well"])[CORE].median()
        for (folder,stage),g in e[e.target.eq(1)].groupby(["folder","stage"]):
            abnormal=g.groupby("well")[CORE].median()
            shared=abnormal.index.intersection(norms.index)
            diff=abnormal.loc[shared]-norms.loc[shared]
            for f in CORE:
                record=g[["instance","well",f]].dropna()
                paired=diff[f].dropna()
                a=abnormal.loc[paired.index,f].to_numpy();b=norms.loc[paired.index,f].to_numpy()
                edges=np.unique(np.quantile(np.r_[a,b],np.linspace(0,1,6))) if len(a) else []
                overlap=(np.minimum(np.histogram(a,edges)[0],np.histogram(b,edges)[0]).sum()/len(a)
                         if len(edges)>1 else 1. if len(a) else np.nan)
                comparisons.append(dict(window=w,folder=folder,stage=stage,feature=f,
                    abnormal_recordings=record.instance.nunique(),abnormal_wells=record.well.nunique(),
                    paired_wells=len(paired),median_well_difference=paired.median(),median_abs_well_difference=paired.abs().median(),
                    positive_wells=int((paired>0).sum()),negative_wells=int((paired<0).sum()),well_histogram_overlap=overlap))
    save("anomaly_feature_contrasts",comparisons)
    instrumentation=[]
    for key,g in d.groupby(["window","folder","stage"]):
        for s in S5:
            by=g.groupby("well")[s+"_complete"].mean()
            instrumentation.append(dict(window=key[0],folder=key[1],stage=key[2],sensor=s,
                recordings=g.instance.nunique(),wells=len(by),median_well_complete=by.median(),
                min_well_complete=by.min(),max_well_complete=by.max()))
    save("feature_instrumentation_support",instrumentation)
    path=OUT/"adaptive_instances.csv"
    adaptation=(pd.read_csv(path) if path.exists() else
                pd.DataFrame(columns=["folder","sensor","well","fixed","adaptive"]))
    a=adaptation.groupby(["folder","sensor","well"])[["fixed","adaptive"]].median().reset_index()
    a["attenuated"]=a.adaptive<a.fixed
    save("reference_adaptation_comparison",a)
    definitions=[]
    for s in S5:
        for key,meaning in [("latest","current native level"),("sd","sample SD across complete history"),
             ("slope","OLS slope per second"),("recent","last 11 readings mean minus full history mean"),
             ("max_rate","largest absolute one-second difference")]:
            definitions.append(dict(feature=s+"_"+key,group="core",definition=meaning))
        definitions.extend([dict(feature=s+"_missing_fraction",group="diagnostic",definition="unavailable fraction over existing native input"),
            dict(feature=s+"_complete",group="diagnostic",definition="all required readings finite")])
    for key,meaning in [("pressure_difference","current P-TPT minus P-MON-CKP, Pa"),
        ("pressure_corr","P-TPT and P-MON-CKP Pearson correlation"),
        ("temperature_pressure_corr","P-TPT and T-TPT Pearson correlation")]:
        definitions.append(dict(feature=key,group="core",definition=meaning))
    save("anomaly_feature_definitions",definitions)
    # Verify installed estimator declarations and input code without fitting any tree.
    forest=IsolationForest()
    assert get_tags(forest).input_tags.allow_nan
    assert "ensure_all_finite=False" in inspect.getsource(IsolationForest.score_samples)
    save("isolation_forest_missing_support",[dict(version=sklearn.__version__,allow_nan=True,
         score_input_finite_check=False,model_fitted=False,policy="leave native NaN; no imputation")])

if __name__=="__main__":summarize()

