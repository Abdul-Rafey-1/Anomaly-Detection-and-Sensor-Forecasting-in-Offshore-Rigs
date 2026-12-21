"""Aggregate per-recording calculations with wells as the descriptive unit."""
from .eligibility import *

def table(name):return pd.read_csv(TABLES/(name+".csv"))

def run():
    d=table("anomaly_dataset_inventory")
    counts=[];well=[]
    for (split,folder),g in d.groupby(["split","folder"]):
        counts.append(dict(split=split,folder=folder,recordings=len(g),wells=g.well.nunique(),
            events=int(g.observed_onset.notna().sum()),pointwise_label_recordings=int(g.observed_onset.notna().sum()),
            observable=int(g.onset_status.eq("observable").sum()) if split!="test" else np.nan,
            left_censored=int(g.onset_status.eq("left censored").sum()) if split!="test" else np.nan,
            interval_censored=int(g.onset_status.eq("interval censored by unknown").sum()) if split!="test" else np.nan,
            duration_min_s=g.duration_s.min(),duration_q1_s=g.duration_s.quantile(.25),
            duration_median_s=g.duration_s.median(),duration_q3_s=g.duration_s.quantile(.75),duration_max_s=g.duration_s.max(),
            **g[["rows","owned",*STAGES,*[f"owned_{s}_{b}" for s in STAGES for b in ["lower","upper"]]]].sum().to_dict()))
    a=pd.DataFrame(counts)
    a["normal_hours_lower"]=a.owned_normal_lower/3600
    a["normal_hours_upper"]=a.owned_normal_upper/3600
    a["abnormal_hours_lower"]=(a.owned_transient_lower+a.owned_developed_lower)/3600
    a["abnormal_hours_upper"]=(a.owned_transient_upper+a.owned_developed_upper)/3600
    save("anomaly_class_distribution",a)
    well=d.groupby(["well","existing_split","split","assignment","folder"]).agg(
        recordings=("instance","size"),events=("observed_onset","count"),owned_rows=("owned","sum"),
        normal_rows_lower=("owned_normal_lower","sum"),normal_rows_upper=("owned_normal_upper","sum")).reset_index()
    save("anomaly_well_distribution",well)
    save("proposed_well_manifest",d[["well","existing_split","split","assignment"]].drop_duplicates())
    cov=table("sensor_instance_coverage")
    availability=[]
    for keys,g in [*cov.groupby(["folder","sensor"]),*((("all",s),g) for s,g in cov.groupby("sensor"))]:
        w=g.groupby("well")[["finite","rows"]].sum()
        rate=w.finite/w.rows
        row=dict(folder=keys[0],sensor=keys[1],recordings=len(g),wells=len(w),
            available_wells=int((rate>0).sum()),available_recordings=int((g.finite>0).sum()),
            completely_missing=int(g.absent.sum()),constant_recordings=int(g.constant.sum()),
            frozen_recordings=int(g.frozen.sum()),frozen_seconds=g.frozen_seconds.sum(),
            missing_percent=100*(1-g.finite.sum()/g.rows.sum()),
            min_well_availability=rate.min(),median_well_availability=rate.median(),max_well_availability=rate.max(),
            normal_sd_well_median=g.groupby("well").normal_sd.median().median(),
            abnormal_sd_well_median=g.groupby("well").abnormal_sd.median().median())
        for name in STAGES:
            total=g[name+"_rows"].sum()
            row[name+"_availability"]=g[name+"_finite"].sum()/total if total else np.nan
        availability.append(row)
    save("anomaly_sensor_coverage",availability)
    definitions=[dict(sensor=s,description=INI["PARQUET_FILE_PROPERTIES"][s]) for s in SENSORS]
    save("channel_dictionary",definitions)
    for source,name,keys,kind in [
        ("configuration_instances","sensor_configuration_comparison",["folder","configuration","policy"],"point"),
        ("resolution_instances","resolution_comparison",["folder","step_s","window_s","configuration","policy"],"resolution"),
        ("initialization_instances","detector_initialization_feasibility",["folder","configuration","policy","reference_s"],"init")]:
        f=table(source)
        out=[]
        for key,g in f.groupby(keys):
            hit=g["delay_eligible" if kind=="init" else "point_event"]
            row=dict(zip(keys,key));row.update(recordings=g.instance.nunique(),wells=g.well.nunique(),
                events=int(hit.sum()),event_wells=g.loc[hit,"well"].nunique())
            for k in ["normal","transient","developed","abnormal","mixed","bins","normal_reference_origins"]:
                if k in g:row[k]=g[k].sum()
            if kind=="resolution":
                row["normal_hours"]=row["normal"]*row["step_s"]/3600
                row["abnormal_hours"]=row["abnormal"]*row["step_s"]/3600
            out.append(row)
        save(name,out)
    c=table("configuration_instances")
    i=table("initialization_instances")
    e=d[d.folder.ne(0)].merge(c.query("configuration=='S5' and policy=='any_two'")[["instance","point_event"]],on="instance",how="left")
    e=e.merge(i.query("configuration=='S5' and policy=='any_two' and reference_s==60")[["instance","delay_eligible"]],on="instance",how="left")
    save("anomaly_event_eligibility",e)
    refs=c.query("configuration=='S5' and policy=='any_two'").merge(
        d[["instance","end"]],on="instance")
    prior=[]
    for r in e[e.split.eq("train")&e.observed_onset.notna()].itertuples():
        # Count only earlier, distinct, fully ended files. This is exposure, not a contiguous prefix.
        p=refs[(refs.well==r.well)&(refs.end<r.observed_onset)&(refs.instance!=r.instance)]
        seconds=int(p.normal.sum())
        prior.append(dict(instance=r.instance,well=r.well,folder=r.folder,
            earlier_distinct_file_normal_seconds=seconds,earlier_normal_hours=seconds/3600,
            covers_one_hour=seconds>=3600,covers_four_hours=seconds>=14400))
    save("earlier_well_reference_exposure",prior)
    contrast=table("paired_sensor_statistics")
    nums=["mean_change","median_change","absolute_change","relative_change","sd_change","slope_change","acf1_change","histogram_overlap"]
    out=[]
    for (c,s,k),g in contrast.groupby(["folder","sensor","contrast"]):
        w=g.groupby("well")[nums].median()
        out.append(dict(folder=c,sensor=s,contrast=k,recordings=g.instance.nunique(),events=g.instance.nunique(),
            wells=len(w),positive_median_wells=int((w.median_change>0).sum()),
            negative_median_wells=int((w.median_change<0).sum()),**w.median().to_dict()))
    a=pd.DataFrame(out)
    save("normal_anomaly_comparison",a[a.contrast.str.startswith("normal")])
    save("transient_developed_comparison",a[a.contrast.eq("transient_to_developed")])
    # Separate cross-recording comparison for continuously abnormal recordings with no within-file normal.
    v=table("stage_sensor_statistics")
    reference=v[v.stage.eq("normal")].groupby(["well","sensor"])[["median","sd","slope_per_s","acf1"]].median()
    q=v[v.stage.ne("normal")].join(reference.add_prefix("reference_"),on=["well","sensor"])
    for k in reference:
        q[k+"_difference"]=q[k]-q["reference_"+k]
    save("within_well_anomaly_contrasts",q)
    behavior=[]
    measures=["median_difference","sd_difference","slope_per_s_difference","acf1_difference"]
    for key,g in q.dropna(subset=["reference_median"]).groupby(["folder","sensor","stage"]):
        wp=g.groupby("well")[measures].median()
        behavior.append(dict(folder=key[0],sensor=key[1],stage=key[2],recordings=g.instance.nunique(),
                             events=g.instance.nunique(),wells=len(wp),**wp.median().to_dict()))
    save("within_well_contrast_summary",behavior)
    p=table("cross_sensor_correlations").pivot(index=["folder","well","instance","sensor_a","sensor_b"],columns="stage",values="pearson").reset_index()
    shifts=[]
    for earlier,later in [("normal","transient"),("normal","developed"),("transient","developed")]:
        x=p.dropna(subset=[earlier,later]).assign(delta=lambda a:a[later]-a[earlier])
        for key,g in x.groupby(["folder","sensor_a","sensor_b"]):
            shifts.append(dict(folder=key[0],sensor_a=key[1],sensor_b=key[2],contrast=earlier+"_to_"+later,
                events=g.instance.nunique(),wells=g.well.nunique(),median_delta=g.groupby("well").delta.median().median()))
    save("cross_sensor_changes",shifts)
    ref=v[v.stage.eq("normal")].groupby(["well","sensor"]).observations.sum().reset_index()
    save("normal_reference_by_well",ref)
    print("Inventory by split",d.groupby("split").agg(recordings=("instance","size"),wells=("well","nunique")).to_dict("index"))
    print("Raw archived totals",d[STAGES].sum().to_dict())
    print("Development owned",d[[f"owned_{s}" for s in STAGES]].sum().to_dict())
    print("Development onset status",d[d.split.ne("test")].onset_status.value_counts().to_dict())
if __name__=="__main__":run()

