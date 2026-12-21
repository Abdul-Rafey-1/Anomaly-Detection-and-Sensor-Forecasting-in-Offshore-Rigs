"""Long-context eligibility counts only. No predictors, fitting or model scores."""
import numpy as np
import pandas as pd
from .inputs import CFG, DATA, FILES, SENSORS, MINUTE, native, consecutive, save, table

KEYS = ["configuration","window_min","horizon_min","stride_min"]
CONFIGS = [(key,opts["history_min"],opts["horizon_min"])
           for key,opts in CFG["configurations"].items()]


def exclusions(event,history,w,risks,native_supported,scheduled):
    if not event:
        return "normal reference"
    if history<=w:
        return "too little history for any lead"
    if not native_supported:
        return "fewer than two complete sensors"
    if not len(risks):
        return "no scheduled time with enough history"
    if not scheduled:
        return "complete sensors only off grid"
    return "eligible"


def inspect(r,configs):
    time,normal,x = native(r.instance)
    event = pd.notna(r.onset_time)
    stamp = time.to_numpy(dtype="datetime64[s]").astype("int64")
    past = consecutive(normal)
    remaining = consecutive(normal[::-1])[::-1]
    lead = len(time)-np.arange(len(time))
    runs = np.column_stack([consecutive(np.isfinite(z)) for z in x.T])
    history = int(past[-1]) if event else 0
    common = dict(instance=r.instance,well=r.well,folder=r.folder_class,split=r.split,
                  onset=r.onset_time,onset_label=r.onset_label,history_s=history if event else None)
    records,quality,opportunities = [],[],[]
    for config,window,horizon in configs:
        w,h = window*MINUTE,horizon*MINUTE
        # W full bins (t-W,t] plus a confirmed normal left boundary at t-W.
        labelled = past>=w+1
        complete = runs>=w
        support = complete.sum(axis=1)
        valid = labelled & (support>=CFG["min_complete"])
        positive = labelled & event & (lead<=h) & (remaining==lead)
        negative = labelled & (remaining>h)
        seconds = consecutive((negative & valid)[::-1])[::-1]
        all_seconds = consecutive((negative & (support==len(SENSORS)))[::-1])[::-1]
        exact = bool(event and history>=w+h)
        tick = len(time)-h
        exact_count = int(support[tick]) if exact else None
        native_ok = bool((positive & valid).any())
        for stride in CFG["strides_min"]:
            step = stride*MINUTE
            grid = stamp%step==0
            risk = np.flatnonzero(grid & positive)
            hit = risk[valid[risk]]
            all_hit = risk[support[risk]==len(SENSORS)]
            neg = np.flatnonzero(grid & negative & valid)
            all_neg = np.flatnonzero(grid & negative & (support==len(SENSORS)))
            exact_supported = exact and exact_count>=CFG["min_complete"]
            params = dict(configuration=config,window_min=window,horizon_min=horizon,stride_min=stride)
            meta = dict(**common,**params)
            records.append(dict(**meta,full_duration=exact,exact_native=exact_supported,
                exact_time=r.onset_time-pd.Timedelta(seconds=h) if event else pd.NaT,
                exact_complete_sensors=exact_count,exact_grid=exact_supported and bool(grid[tick]),
                exact_all_five=exact and exact_count==5,
                native_within=native_ok,scheduled_label=bool(len(risk)),eligible=bool(len(hit)),
                all_five=bool(len(all_hit)),positives=len(hit),negatives=len(neg),
                all_five_positives=len(all_hit),all_five_negatives=len(all_neg),
                all_five_seconds=np.minimum(step,all_seconds[all_neg]).sum(),
                first_origin=time[hit[0]] if len(hit) else pd.NaT,
                last_origin=time[hit[-1]] if len(hit) else pd.NaT,
                max_lead_s=lead[hit[0]] if len(hit) else None,
                min_lead_s=lead[hit[-1]] if len(hit) else None,
                normal_seconds=np.minimum(step,seconds[neg]).sum(),
                reason=exclusions(event,history,w,risk,native_ok,len(hit)),
                exact_reason=("normal reference" if not event else "short of W + H" if not exact else
                    "incomplete sensors" if not exact_supported else "off grid" if not grid[tick] else "eligible")))
            if config=="screen":
                continue
            # Denominator includes every label-valid origin before sensor filtering.
            idx = np.flatnonzero(grid & (positive|negative))
            for j,s in enumerate(SENSORS):
                missing = np.r_[0,np.cumsum(~np.isfinite(x[:,j]))]
                lost = missing[idx+1]-missing[idx+1-w]
                quality.append(dict(**params,folder=r.folder_class,sensor=s,
                     opportunities=len(idx),complete_inputs=int((lost==0).sum()),
                     missing_readings=lost.sum(),input_readings=w*len(idx),
                     positive_opportunities=len(risk),complete_positive_inputs=complete[risk,j].sum(),
                     event_complete=int(complete[risk,j].any()),exact_inputs=int(exact),
                     exact_complete=int(exact and complete[tick,j])))
            if config=="main":
                k = idx[valid[idx]]
                # Only eligibility metadata is stored. Durations refer to the same
                # two sensors being complete throughout the input and warm-up.
                prior = np.partition(runs[k],-2,axis=1)[:,-2]//MINUTE-window
                d = pd.DataFrame(dict(instance=r.instance,well=r.well,folder=r.folder_class,
                    stride_min=stride,origin=time[k],target=positive[k].astype(int),
                    normal_seconds=np.minimum(step,seconds[k]),local_minutes=prior))
                for j,s in enumerate(SENSORS):
                    d[s] = complete[k,j]
                opportunities.append(d)
    return records,quality,opportunities


def summarize(d):
    out = []
    for key,g in d.groupby(KEYS):
        for folder,a in [("all",g),*g.groupby("folder")]:
            prev = a[a.onset.notna()]
            yes = prev[prev.eligible]
            p,n = a.positives.sum(),a.negatives.sum()
            out.append(dict(**dict(zip(KEYS,key)),folder=folder,recordings=len(a),
                previous=len(prev),previous_wells=prev.well.nunique(),
                full_duration=a.full_duration.sum(),exact_native=a.exact_native.sum(),
                exact_grid=a.exact_grid.sum(),native_within=a.native_within.sum(),
                label_grid=a.scheduled_label.sum(),events=len(yes),event_wells=yes.well.nunique(),
                lost=len(prev)-len(yes),loss_fraction=1-len(yes)/len(prev) if len(prev) else np.nan,
                all_five_events=a.all_five.sum(),all_five_wells=a[a.all_five].well.nunique(),
                all_five_positives=a.all_five_positives.sum(),all_five_negatives=a.all_five_negatives.sum(),
                all_five_hours=a.all_five_seconds.sum()/3600,
                positives=p,negatives=n,origins=p+n,negative_per_positive=n/p if p else np.nan,
                normal_hours=a.normal_seconds.sum()/3600,monitored_wells=a[a.negatives>0].well.nunique(),
                shared_input_pct=100*(1-key[3]/key[1]),
                median_max_lead_s=yes.max_lead_s.median()))
    return pd.DataFrame(out)


def run():
    rows,quality,meta = [],[],[]
    for i,r in enumerate(FILES.itertuples(),1):
        a,b,c = inspect(r,CONFIGS)
        rows.extend(a)
        quality.extend(b)
        meta.extend(c)
        if i%150==0:
            print("Audited",i,flush=True)
    d = pd.DataFrame(rows)
    total = summarize(d)
    events = d[d.onset.notna()]
    save("event_eligibility_audit",events)
    save("eligibility_by_class",total)
    save("stride_comparison",total[total.folder=="all"])
    save("exclusion_reasons",events.groupby(KEYS+["folder","reason"]).size().reset_index(name="events"))
    save("monitoring_by_well",d.groupby(KEYS+["well","folder"])[
        ["eligible","all_five","positives","negatives","normal_seconds"]].sum().reset_index())
    hist = events.drop_duplicates("instance")
    history = []
    for folder,g in [("all",hist),*hist.groupby("folder")]:
        q = (g.history_s/60).quantile([0,.25,.5,.75,1])
        history.append(dict(folder=folder,events=len(g),wells=g.well.nunique(),
                            **dict(zip(["min_min","q1_min","median_min","q3_min","max_min"],q))))
    save("history_distribution",history)
    sensors = pd.DataFrame(quality).groupby(KEYS+["folder","sensor"]).sum().reset_index()
    sensors["complete_fraction"] = sensors.complete_inputs/sensors.opportunities
    sensors["missing_fraction"] = sensors.missing_readings/sensors.input_readings
    sensors["positive_complete_fraction"] = sensors.complete_positive_inputs/sensors.positive_opportunities
    save("sensor_completeness",sensors)
    origins = pd.concat(meta,ignore_index=True).sort_values(["well","origin","stride_min"])
    assert not origins.duplicated(["well","origin","stride_min"]).any()
    origins.to_parquet(DATA/"main_eligibility.parquet",index=False,compression="zstd")
    # Sensitivity counts only. No short-window predictors or dataset.
    main = total[(total.configuration=="main") & ~total.folder.isin([0,"all"])]
    trigger = CFG["loss_trigger"]
    subset = main[(main.loss_fraction>=trigger-1e-10) |
                  (1-main.exact_native/main.previous>=trigger-1e-10)]
    screens = [("screen",w,CFG["configurations"]["main"]["horizon_min"])
               for w in CFG["shorter_screen_min"]]
    checks = []
    for r in FILES[FILES.folder_class.isin(subset.folder)].itertuples():
        checks.extend(inspect(r,screens)[0])
    if checks:
        short = summarize(pd.DataFrame(checks))
        save("shorter_history_screen",short[short.folder!="all"].drop(columns=[
            "normal_hours","negatives","negative_per_positive","origins","monitored_wells",
            "all_five_negatives","all_five_hours"]))
    print(total[total.folder=="all"].to_string(index=False),flush=True)


if __name__=="__main__":
    run()

