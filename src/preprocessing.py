"""Phase 2. Run from the repository root: python -m src.preprocessing."""
from itertools import combinations

import numpy as np
import pandas as pd

from .data_loader import ROOT, settings, open_instance, read_columns

CFG = settings()
P = CFG["phase2"]
TABLES = ROOT / CFG["tables"]
DATA = ROOT / CFG["dataset"]
DEST = ROOT / P["processed"]
HORIZONS = [P["primary_horizon"], P["secondary_horizon"]]
WINDOW = P["input_seconds"]
SPLITS = ["train", "validation", "test"]


def read(instance, columns):
    with open_instance(DATA / instance) as rec:
        return read_columns(rec, columns)


def manifest():
    inv = pd.read_csv(TABLES / "inventory.csv", parse_dates=["start", "end", "onset_time"])
    m = inv[(inv.source == P["source"]) & inv.folder_class.isin(P["classes"])].copy()
    assert m.cadence_s.eq(1).all() and m.irregular_steps.eq(0).all()
    m = m.sort_values(["well","start","instance"]).reset_index(drop=True)
    overlaps = []
    m["owner_start"] = m.start
    for well, group in m.groupby("well"):
        active = []
        for row in group.itertuples():
            active = [a for a in active if a.end >= row.start]
            for a in active:
                overlaps.append((well,a.instance,row.instance,row.start,min(a.end,row.end)))
            if active:
                m.loc[row.Index,"owner_start"] = max(a.end for a in active) + pd.Timedelta(seconds=1)
            active.append(row)
    pd.DataFrame(overlaps,columns=["well","earlier_instance","later_instance","start","end"]).to_csv(
        TABLES/"recording_overlaps.csv",index=False)
    # Stratify on inventory counts only. No sensor values or model scores enter the split.
    counts = pd.crosstab(m.well,m.folder_class)
    wells = counts.index.to_numpy()
    fractions = np.array(P["split_fractions"])
    holdout = np.rint(len(wells)*fractions[1:]).astype(int)
    cuts = [len(wells)-sum(holdout),len(wells)-holdout[1]]
    rng = np.random.default_rng(P["seed"])
    best = np.inf
    values = counts.to_numpy()
    for _ in range(8000):
        groups = np.split(rng.permutation(len(wells)),cuts)
        sizes = np.array([values[g].sum(axis=0) for g in groups])
        score = 100*(sizes == 0).sum() + np.square(sizes/values.sum(axis=0)-fractions[:,None]).sum()
        if score < best:
            best = score
            mapping = {wells[j]:s for s,g in zip(SPLITS,groups) for j in g}
    m["split"] = m.well.map(mapping)
    return m


def consecutive(mask):
    """Length of current True run, using only the current and preceding rows."""
    ix = np.arange(len(mask))
    return ix - np.maximum.accumulate(np.where(mask,-1,ix))


def raw_coverage(m, sensors):
    """One native recording at a time. Retain compact counts and event-window masks."""
    normal_rows, events = [], []
    for r in m.itertuples():
        df = read(r.instance,["timestamp","class",*sensors])
        owner = df.timestamp.ge(r.owner_start).to_numpy()
        normal = df["class"].eq(0).to_numpy() & owner
        n = int(normal.sum())
        possible = int((consecutive(normal) >= WINDOW+1).sum())
        windows = {}
        for h in HORIZONS:
            if r.folder_class and r.history_s >= WINDOW+h:
                end = int(r.onset_row)-h
                start = end-WINDOW
                if normal[start:end+1].all() and owner[start:int(r.onset_row)+1].all():
                    windows[h] = (start,end+1)
        for sensor in sensors:
            a = df[sensor].to_numpy(dtype=float)
            present = np.isfinite(a)
            valid = a[present & normal]
            count = len(valid)
            normal_rows.append((r.split,r.well,r.instance,sensor,n,count,
                int(count>=2 and valid.min()!=valid.max()),possible,
                int((consecutive(present & normal)>=WINDOW+1).sum())))
            for h,(lo,hi) in windows.items():
                v = a[lo:hi]
                v = v[np.isfinite(v)]
                events.append((r.split,r.well,r.instance,r.folder_class,h,sensor,len(v),
                               len(v)>=2 and v.min()!=v.max()))
    normal = pd.DataFrame(normal_rows,columns=["split","well","instance","sensor","normal_seconds",
              "finite_seconds","variable_recording","possible_normal_windows","complete_normal_windows"])
    event = pd.DataFrame(events,columns=["split","well","instance","folder_class","horizon_s","sensor",
                                       "finite_samples","variable"])
    return normal,event


def compare(event, sets):
    rows = []
    for h,g in event.groupby("horizon_s"):
        keys = ["instance","well","folder_class"]
        complete = g.pivot(index=keys,columns="sensor",values="finite_samples").eq(WINDOW+1)
        variable = g.pivot(index=keys,columns="sensor",values="variable")
        for cols in sets:
            ok = complete[list(cols)].all(axis=1)
            both = ok & variable[list(cols)].all(axis=1)
            rows.append((h," + ".join(cols),len(cols),len(ok),int(ok.sum()),
                         ok[ok].index.get_level_values("well").nunique(),int(both.sum())))
    return pd.DataFrame(rows,columns=["horizon_s","sensor_set","channels","candidate_events",
                        "complete_events","complete_event_wells","all_variable_complete_events"])


def select_sensors(normal,event,sensors):
    n = normal.groupby("sensor").sum(numeric_only=True)
    sets = [(s,) for s in sensors] + list(combinations(sensors,2))
    sets.append(tuple(P["primary_candidates"]+[P["additional_candidate"]]))
    ranks = compare(event,sets)
    # Choose one common pair with useful variation in both channels. Never route by fault type.
    pairs = ranks[(ranks.channels==2) & (ranks.horizon_s==HORIZONS[0])].copy()
    pairs["normal_support"] = [min(n.loc[c,"complete_normal_windows"] for c in s.split(" + "))
                               for s in pairs.sensor_set]
    top = pairs.sort_values(["all_variable_complete_events","complete_events","complete_event_wells",
                              "normal_support","sensor_set"],ascending=[False,False,False,False,True]).iloc[0]
    ranks.to_csv(TABLES/"training_sensor_combinations.csv",index=False)
    return top.sensor_set.split(" + ")


def summarize_coverage(normal,event):
    rows = []
    for (split,sensor),n in normal.groupby(["split","sensor"]):
        for h in HORIZONS:
            e = event[(event.split==split)&(event.sensor==sensor)&(event.horizon_s==h)]
            good = e.finite_samples.eq(WINDOW+1)
            rows.append(dict(split=split,sensor=sensor,horizon_s=h,normal_seconds=n.normal_seconds.sum(),
                finite_normal_seconds=n.finite_seconds.sum(),possible_normal_windows=n.possible_normal_windows.sum(),
                complete_normal_windows=n.complete_normal_windows.sum(),variable_normal_recordings=n.variable_recording.sum(),
                candidate_events=len(e),missing_window_samples=(WINDOW+1-e.finite_samples).sum(),
                complete_events=good.sum(),complete_event_wells=e.loc[good,"well"].nunique(),
                variable_complete_events=(good & e.variable).sum()))
    pd.DataFrame(rows).to_csv(TABLES/"sensor_window_coverage.csv",index=False)


def clean_signal(series):
    """Retain native values and missing gaps. A forward-looking gap length is unavailable online."""
    x = series.where(np.isfinite(series))
    frozen = consecutive(x.eq(x.shift()).to_numpy()) >= CFG["frozen_run_seconds"]
    return x,pd.Series(frozen,index=x.index,name=series.name)


def trailing(series, seconds):
    """Full (t-seconds, t] bins anchored to recording start; return right endpoints only."""
    return series.rolling(seconds,min_periods=seconds).mean().iloc[seconds-1::seconds]


def training_gaps(m, channels):
    """Distinguish short holes from channels absent for an entire training recording."""
    counts = {s:dict(absent_files=0,short_internal_gaps=0,long_internal_gaps=0,
                     edge_gaps=0) for s in channels}
    for r in m[m.split=="train"].itertuples():
        frame = read(r.instance,channels)
        for s in channels:
            missing = ~np.isfinite(frame[s].to_numpy())
            if missing.all():
                counts[s]["absent_files"] += 1
                continue
            edges = np.flatnonzero(np.diff(np.r_[False,missing,False]))
            for a,b in zip(edges[::2],edges[1::2]):
                if a==0 or b==len(frame):
                    counts[s]["edge_gaps"] += 1
                elif b-a<=2:
                    counts[s]["short_internal_gaps"] += 1
                else:
                    counts[s]["long_internal_gaps"] += 1
    pd.DataFrame.from_dict(counts,orient="index").rename_axis("sensor").to_csv(TABLES/"training_gaps.csv")


def trial(m, sensors):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sec = P["trial_seconds"]
    stats = []
    stages = []
    examples = {}
    for r in m[m.split.eq("train") & m.folder_class.ne(0)].itertuples():
        df = read(r.instance,["timestamp","class",*sensors])
        idx = int(r.onset_row)
        labels = df["class"].to_numpy()[idx:]
        changes = np.flatnonzero(labels != r.onset_label)
        duration = int(changes[0]) if len(changes) else len(labels)
        stages.append((r.instance,r.folder_class,duration,(sec-1-idx)%sec))
        for sensor in sensors:
            raw,_ = clean_signal(df[sensor])
            bins = trailing(raw,sec)
            local = raw.iloc[max(0,idx-60):idx+61]
            b = bins.loc[local.index.min():local.index.max()]
            # Compare means to the simultaneous native endpoint, without looking ahead.
            span = local.max()-local.min()
            error = (b-raw.loc[b.index]).abs().max()
            if pd.isna(error) or not span>0:
                continue
            ratio = error/span
            offset = (sec-1-idx)%sec
            stats.append((r.instance,r.folder_class,sensor,ratio,offset))
            if r.folder_class not in examples or ratio>examples[r.folder_class][0]:
                examples[r.folder_class]=(ratio,r.instance,sensor,local,b,idx)
    report = pd.DataFrame(stats,columns=["instance","folder_class","sensor","max_error_over_local_range",
                                        "seconds_to_next_endpoint"])
    report.to_csv(TABLES/"sampling_comparison.csv",index=False)
    pd.DataFrame(stages,columns=["instance","folder_class","first_abnormal_stage_seconds",
        "seconds_to_next_endpoint"]).to_csv(TABLES/"training_onset_alignment.csv",index=False)
    fig, axes = plt.subplots(len(examples),1,figsize=(9,2.8*len(examples)),layout="constrained",squeeze=False)
    for ax,(c,(_,instance,sensor,raw,b,idx)) in zip(axes[:,0],sorted(examples.items())):
        ax.plot(raw.index-idx,raw,label="Native · 1 s",color="#185e76")
        ax.plot(b.index-idx,b,"o-",ms=3,label="Trailing mean · 5 s",color="#d28028")
        ax.axvline(0,color="grey",ls="--")
        ax.set(title=f"Class {c} | {instance}",ylabel=sensor+(" (Pa)" if sensor.startswith("P-") else " (°C)"),
               xlabel="Seconds relative to exact labelled onset")
        ax.legend(fontsize=8)
    fig.savefig(ROOT/CFG["figures"]/"phase2_sampling.png",dpi=150)
    plt.close(fig)
    return report


def process(m,sensors):
    records = []
    normal_stats = []
    channels = list(dict.fromkeys(sensors + P["primary_candidates"] + [P["additional_candidate"]]))
    sets = [cols for k in range(1,len(channels)+1) for cols in combinations(channels,k)]
    for r in m.itertuples():
        df = read(r.instance,["timestamp","class","state",*channels])
        df["class"] = df["class"].astype("Int16")
        df["state"] = df.state.astype("Int16")
        owner = df.timestamp.ge(r.owner_start).to_numpy()
        normal = owner & df["class"].eq(0).fillna(False).to_numpy(dtype=bool)
        complete = np.ones(len(df),dtype=bool)
        any_present = np.zeros(len(df),dtype=bool)
        missing = frozen = infinite = 0
        for sensor in channels:
            infinite += np.isinf(df[sensor]).sum()
            df[sensor],df[sensor+"_flat"] = clean_signal(df[sensor])
            present = df[sensor].notna().to_numpy()
            if sensor in sensors:
                complete &= present
            any_present |= present
            missing += (~present).sum()
            frozen += df[sensor+"_flat"].sum()
        for cols in sets:
            valid = normal.copy()
            for sensor in cols:
                valid &= df[sensor].notna().to_numpy()
            normal_stats.append(dict(split=r.split,well=r.well,sensor_set=" + ".join(cols),
                normal_seconds=int(normal.sum()),complete_seconds=int(valid.sum()),
                complete_windows=int((consecutive(valid)>=WINDOW+1).sum())))
        df["evaluation_owner"] = owner
        for col in ["instance","well","source","folder_class"]:
            df[col] = getattr(r,col)
        path = DEST/r.instance
        path.parent.mkdir(parents=True,exist_ok=True)
        temp = path.with_suffix(".partial")
        df.to_parquet(temp,index=False,engine="pyarrow",compression="zstd")
        temp.replace(path)
        record = dict(instance=r.instance,normal_seconds=int(normal.sum()),owned_seconds=int(owner.sum()),
                      complete_normal_seconds=int((normal & complete).sum()),
                      complete_normal_windows=int((consecutive(normal & complete)>=WINDOW+1).sum()),
                      module_a_normal=bool((normal & any_present).any()),
                      module_c_observed=bool((owner & any_present & df["class"].notna().to_numpy()).any()),
                      missing_cells=int(missing),infinite_cells=int(infinite),flat_flag_cells=int(frozen))
        for h in HORIZONS:
            ok = False
            if r.folder_class and r.history_s>=WINDOW+h:
                idx = int(r.onset_row)
                start = idx-h-WINDOW
                end = idx-h+1
                ok = (normal[start:end] & complete[start:end]).all() and owner[start:idx+1].all()
            record[f"b_event_{h}s"] = bool(ok)
        records.append(record)
    by_set = pd.DataFrame(normal_stats)
    by_set["covered_well"] = by_set.well.where(by_set.complete_windows>0)
    by_set.groupby(["split","sensor_set"]).agg(normal_seconds=("normal_seconds","sum"),
        complete_seconds=("complete_seconds","sum"),complete_windows=("complete_windows","sum"),
        wells_with_complete_windows=("covered_well","nunique")).reset_index().to_csv(
            TABLES/"normal_set_coverage.csv",index=False)
    return m.merge(pd.DataFrame(records),on="instance",validate="one_to_one")


def run():
    m = manifest()
    dictionary = pd.read_csv(TABLES/"sensors.csv")
    sensors = [s for s in dictionary.sensor if not s.startswith("ESTADO-")]
    n,e = raw_coverage(m[m.split=="train"],sensors)
    shared = select_sensors(n,e,sensors)
    training_gaps(m,list(dict.fromkeys(shared+P["primary_candidates"]+[P["additional_candidate"]])))
    trial(m,shared)
    print("Frozen training-only selection:",shared,"; native sampling",flush=True)
    hn,he = raw_coverage(m[m.split!="train"],sensors)
    normal,event = pd.concat([n,hn]),pd.concat([e,he])
    summarize_coverage(normal,event)
    candidates = P["primary_candidates"]+[P["additional_candidate"]]
    sets = set([tuple(shared)] + [cols for k in (1,2,3) for cols in combinations(candidates,k)])
    pd.concat([compare(g,sorted(sets)).assign(split=s) for s,g in event.groupby("split")]).to_csv(
        TABLES/"candidate_set_coverage.csv",index=False)
    save_processed(m,shared)


def save_processed(m,shared):
    m = process(m,shared)
    m["shared_sensors"] = " + ".join(shared)
    m["sampling_seconds"] = P["native_seconds"]
    preserve_other_channels(m)
    save_summary(m)


def preserve_other_channels(m):
    """Keep measured signals for A/C in files without standard-channel normal support."""
    dictionary = pd.read_csv(TABLES/"sensors.csv")
    standard = P["primary_candidates"]+[P["additional_candidate"]]
    others = [s for s in dictionary.sensor if not s.startswith("ESTADO-") and s not in standard
              and dictionary.loc[dictionary.sensor==s,"observed"].iloc[0]>0]
    m["auxiliary_sensors"] = ""
    for r in m[~m.module_a_normal | ~m.module_c_observed].itertuples():
        other = read(r.instance,others)
        path = DEST/r.instance
        df = pd.read_parquet(path)
        labelled = df.evaluation_owner & df["class"].notna()
        normal = labelled & df["class"].eq(0).fillna(False)
        kept = []
        for sensor in others:
            x,flat = clean_signal(other[sensor])
            if (labelled & x.notna()).any():
                kept.append(sensor)
                df[sensor],df[sensor+"_flat"] = x,flat
                m.loc[r.Index,"module_c_observed"] = True
                if (normal & x.notna()).any():
                    m.loc[r.Index,"module_a_normal"] = True
        if kept:
            m.loc[r.Index,"auxiliary_sensors"] = " + ".join(kept)
            temp = path.with_suffix(".partial")
            df.to_parquet(temp,index=False,compression="zstd")
            temp.replace(path)


def save_summary(m):
    m.to_csv(TABLES/"split_manifest.csv",index=False)
    summary = m.groupby(["split","folder_class"]).agg(recordings=("instance","size"),wells=("well","nunique"),
        native_rows=("rows","sum"),owned_seconds=("owned_seconds","sum"),normal_seconds=("normal_seconds","sum"),
        complete_normal_windows=("complete_normal_windows","sum"),module_a_normal=("module_a_normal","sum"),
        module_c_observed=("module_c_observed","sum"),primary_events=(f"b_event_{HORIZONS[0]}s","sum"),
        secondary_events=(f"b_event_{HORIZONS[1]}s","sum"),missing_cells=("missing_cells","sum"),
        infinite_cells=("infinite_cells","sum"),flat_flag_cells=("flat_flag_cells","sum")).reset_index()
    summary.to_csv(TABLES/"preprocessing_summary.csv",index=False)
    print("Wrote",len(m),"individual recordings.",flush=True)
    plot_flat_example(m)


def plot_flat_example(m):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sensor = P["primary_candidates"][0]
    for instance in m.loc[m.split=="train","instance"]:
        frame = pd.read_parquet(DEST/instance,columns=["timestamp",sensor,sensor+"_flat"])
        changes = np.flatnonzero(frame[sensor+"_flat"].diff().eq(True))
        if not len(changes) or frame[sensor].nunique()<2:
            continue
        idx = changes[0]
        sl = slice(max(0,idx-360),idx+61)
        raw = read(instance,[sensor])[sensor].iloc[sl]
        shown = frame.iloc[sl]
        elapsed = (shown.timestamp-frame.timestamp.iloc[idx]).dt.total_seconds()
        fig,(ax,flag) = plt.subplots(2,1,sharex=True,figsize=(9,4.6),height_ratios=[3,1],layout="constrained")
        ax.plot(elapsed,raw/1e6,color="#195d75",label="Original")
        ax.plot(elapsed,shown[sensor]/1e6,"--",color="#d28028",label="Processed")
        ax.set(title=instance,ylabel=f"{sensor} (MPa)")
        ax.legend()
        flag.step(elapsed,shown[sensor+"_flat"].astype(int),where="post")
        flag.set(yticks=[0,1],yticklabels=["Off","On"],ylabel="Flat flag",xlabel="Seconds from flag activation")
        fig.savefig(ROOT/CFG["figures"]/"phase2_flat_flag.png",dpi=150)
        plt.close(fig)
        break


if __name__=="__main__":
    run()

