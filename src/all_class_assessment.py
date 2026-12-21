"""Stage 8C. Read-only real-well assessment, keeping the original split frozen."""
import numpy as np
import pandas as pd

from .expanded_feature_engineering import (
    CONFIGS, HORIZONS, SENSORS, STRIDE, TABLES, WINDOWS, check_clock,
    consecutive, feature_block, origin_metadata, policy_key, read)
from .feature_engineering import CFG, P
from .stage7b_analysis import CONTROL_LEADS, KEY, matched_contrasts, relevance

CURRENT = P["classes"]
ADDED = sorted(set(range(10)) - set(CURRENT))
DESIGN = ["window", "horizon", "configuration", "policy"]
POLICIES = [(name, policy, policy_key(name, policy))
            for name in CONFIGS
            for policy in (["complete"] if name=="S2" else ["complete", "core", "any_two"])]


def save(frame, name):
    frame.to_csv(TABLES/f"{name}.csv", index=False, float_format="%.10g")


def records():
    """Extend the earliest-start rule locally without editing the original manifest."""
    inv = pd.read_csv(TABLES/"inventory.csv", parse_dates=["start","end","onset_time"])
    m = pd.read_csv(TABLES/"split_manifest.csv", parse_dates=["owner_start"]).set_index("instance")
    assert m.groupby("well").split.nunique().max()==1
    d = inv[inv.source.eq("real")].sort_values(["well","start","instance"]).reset_index(drop=True)
    d["split"] = d.well.map(m.groupby("well").split.first()).fillna("unassigned")
    d["original_owner_start"] = d.instance.map(m.owner_start)
    d["owner_start"] = d.start
    assert d.instance.is_unique and set(d[d.folder_class.isin(CURRENT)].instance)==set(m.index)
    overlaps = []
    for well, group in d.groupby("well"):
        active = []
        for r in group.itertuples():
            active = [a for a in active if a.end>=r.start]
            if active:
                d.at[r.Index,"owner_start"] = max(a.end for a in active)+pd.Timedelta(seconds=1)
            for a in active:
                overlaps.append(dict(well=well, earlier=a.instance, later=r.instance,
                                     start=r.start, end=min(a.end,r.end)))
            active.append(r)
    # Exact event keys are distinct in this release. Reject unexpected collisions.
    assert not d.dropna(subset=["onset_time"]).duplicated(["well","onset_time"]).any()
    return d, pd.DataFrame(overlaps)


def flat_count(x):
    same = np.isfinite(x[1:]) & (x[1:]==x[:-1])
    return int((consecutive(same)>=CFG["frozen_run_seconds"]).sum())


def inspect(r):
    raw = read(r.instance, ["timestamp","class",*SENSORS])
    clock = check_clock(raw)
    assert len(raw)==r.rows and clock[0]==r.start and clock[-1]==r.end
    labels = raw["class"].to_numpy(dtype=float,na_value=np.nan)
    abnormal = np.flatnonzero(np.isfinite(labels) & (labels!=0))
    t = int(abnormal[0]) if abnormal.size else len(raw)
    has = t<len(raw)
    if has:
        assert clock[t]==r.onset_time and labels[t]==r.onset_label
        assert set(labels[abnormal]) <= {r.folder_class,100+r.folder_class}
    else:
        assert pd.isna(r.onset_time)
    owner = clock>=r.owner_start
    if pd.notna(r.original_owner_start):
        # All changes to legacy ownership must be confined to unknown labels.
        assert np.isnan(labels[owner!=(clock>=r.original_owner_start)]).all()
    normal = owner[:t] & (labels[:t]==0)
    owned = bool(has and owner[t])
    history = int(consecutive(normal)[-1]) if owned and t else 0
    if has:
        assert int(consecutive(labels[:t]==0)[-1])==int(r.history_s)
    # Sensitivity only. Contiguous abnormal spans may indicate repeated views.
    end = t+int(consecutive((np.isfinite(labels[t:]) & (labels[t:]!=0))[::-1])[-1])-1 if has else None
    info = dict(owned_onset=owned, owned_history_s=history if has else np.nan,
                first_abnormal_end=clock[end] if has else pd.NaT,
                normal_before_or_reference=int(normal.sum()), unknown=int(np.isnan(labels).sum()),
                transient_rows=int((labels>=101).sum()), developed_rows=int(((labels>0)&(labels<100)).sum()),
                owned_seconds=int(owner.sum()))
    values = raw[SENSORS].to_numpy(dtype=float,copy=True)
    past = values[:t].copy()
    past[~normal] = np.nan
    sensors = []
    for j,s in enumerate(SENSORS):
        x = values[:,j]
        v = past[:,j]
        sensors.append(dict(sensor=s, rows=len(x), missing=int((~np.isfinite(x)).sum()),
            absent_files=int(not np.isfinite(x).any()), flat_flags=flat_count(x),
            normal_rows=int(normal.sum()), normal_missing=int((normal & ~np.isfinite(v)).sum()),
            normal_flat_flags=flat_count(v)))
    return info, sensors, clock[:t], normal, past


def controls(r, clock, x, positions, meta, w):
    """Use only selected training timestamps. Never materialize a new training matrix."""
    lead = len(clock)-positions
    earlier = np.zeros(len(lead),bool)
    for a in CONTROL_LEADS:
        earlier |= (lead>=a) & (lead<a+STRIDE) & meta.y300.eq(0).to_numpy()
    keep = earlier.copy()
    for h in HORIZONS:
        keep |= (lead>h-STRIDE) & meta[f"y{h}"].eq(1).to_numpy()
    f = feature_block(x,positions[keep],w)
    ids = meta.loc[keep,["origin","S5","y60","y300"]].reset_index(drop=True)
    return pd.concat([ids,f],axis=1).assign(control=earlier[keep], instance=r.instance,
        well=r.well, folder=r.folder_class, onset=r.onset_time)


def reason(r, owned, history, supported, eligible):
    if not r.folder_class:
        return "normal reference"
    if pd.isna(r.onset_time):
        return "no labelled onset"
    if not owned:
        return "onset outside ownership"
    if history==0:
        return "no normal history"
    if not supported:
        return "short history or grid"
    return "eligible" if eligible else "incomplete sensors"


def assess(r, samples):
    info, sensors, clock, normal, x = inspect(r)
    event = info["owned_onset"]
    duration = info["owned_history_s"]
    # Number of consecutive owned normal finite timestamps ending at each second.
    runs = np.column_stack([consecutive(np.isfinite(v)) for v in x.T])
    lead = len(clock)-np.arange(len(clock))
    on_grid = clock.to_numpy(dtype="datetime64[s]").astype("int64")%STRIDE==0
    rows = []
    for w in WINDOWS:
        pos, meta = origin_metadata(clock, normal, x, event, w)
        if r.split=="train" and r.folder_class in ADDED and event and len(pos):
            samples[w].append(controls(r,clock,x,pos,meta,w))
        for h in HORIZONS:
            exact = bool(event and duration>=w+h)
            tick = len(clock)-h
            aligned = bool(exact and on_grid[tick])
            risk = np.flatnonzero(on_grid & (lead<=h) & (lead+w<=duration)) if event else np.array([],int)
            exact_ok = runs[tick]>w if exact else np.zeros(len(SENSORS),bool)
            within_ok = (runs[risk]>w).any(axis=0)
            for j,s in enumerate(sensors):
                s[f"exact_{w}_{h}"] = int(exact_ok[j])
                s[f"within_{w}_{h}"] = int(within_ok[j])
            y = meta[f"y{h}"].to_numpy()
            stats = {}
            for name, policy, key in POLICIES:
                if key not in stats:
                    mask = meta[key].to_numpy()
                    width = len(CONFIGS[key.split("_")[0]])
                    need = width if key.endswith("_all") else 2
                    at_lead = int(exact_ok[:width].sum()>=need)
                    n = int((mask & (y==1)).sum())
                    # Independent direct check of the native-time risk interval.
                    assert n==int(((runs[risk,:width]>w).sum(axis=1)>=need).sum())
                    stats[key] = dict(exact_events=at_lead, exact_grid_events=int(at_lead and aligned),
                        events=int(n>0), positives=n, negatives=int((mask & (y==0)).sum()),
                        normal_seconds=int(meta[f"seconds_{key}_{h}"].sum()),
                        within_reason=reason(r,event,duration,len(risk),n),
                        exact_reason=reason(r,event,duration,exact,at_lead))
                rows.append(dict(window=w,horizon=h,configuration=name,policy=policy,
                    label_exact=int(exact),label_within=int(len(risk)>0),**stats[key]))
    return info,sensors,rows


def groups(frame):
    return [("all",frame), *frame.groupby("split")]


def inventory_summary(d):
    result = []
    for split, part in groups(d):
        for c,q in part.groupby("folder_class"):
            found = q[q.onset_time.notna()]
            h = found.owned_history_s
            # Count connected observed abnormal spans as a sensitivity measure only.
            blocks = 0
            for _,g in found.sort_values("onset_time").groupby("well"):
                end = None
                for r in g.itertuples():
                    if end is None or r.onset_time>end+pd.Timedelta(seconds=1):
                        blocks += 1
                    end = max(end,r.first_abnormal_end) if end is not None else r.first_abnormal_end
            result.append(dict(split=split,folder=c,recordings=len(q),wells=q.well.nunique(),
                distinct_onsets=len(found),owned_events=q.owned_onset.sum(),abnormal_blocks=blocks,
                no_onset=len(q)-len(found) if c else 0,transient_files=q.transient_rows.gt(0).sum(),
                developed_files=q.developed_rows.gt(0).sum(),normal_history_files=h.gt(0).sum(),
                min_s=h.min(),median_s=h.median(),max_s=h.max()))
    return pd.DataFrame(result)


def summarize(rows,sensors):
    result, exclusions, quality = [],[],[]
    keys = ["folder",*DESIGN]
    for split,d in groups(rows):
        counts = d.groupby(keys).agg(recordings=("instance","size"),wells=("well","nunique"),
            label_exact=("label_exact","sum"),label_within=("label_within","sum"),
            exact_events=("exact_events","sum"),exact_grid_events=("exact_grid_events","sum"),
            events=("events","sum"),positives=("positives","sum"),
            negatives=("negatives","sum"),normal_seconds=("normal_seconds","sum"))
        for col in ["events","exact_events"]:
            name = "event_wells" if col=="events" else "exact_wells"
            counts[name] = d[d[col]==1].groupby(keys).well.nunique().reindex(counts.index,fill_value=0)
        counts["normal_hours"] = counts.normal_seconds/3600
        result.append(counts.reset_index().assign(split=split))
        for mode in ["exact","within"]:
            x = d[d.folder.ne(0)].rename(columns={mode+"_reason":"reason"})
            exclusions.append(x.groupby(keys+["reason"]).size().reset_index(name="recordings")
                              .assign(split=split,mode=mode))
    for split,d in groups(sensors):
        a = d.drop(columns=["split","instance","well"]).groupby(["folder","sensor"]).sum()
        a["missing_pct"] = 100*a.missing/a.rows
        a["normal_missing_pct"] = 100*a.normal_missing/a.normal_rows
        quality.append(a.reset_index().assign(split=split))
    return pd.concat(result),pd.concat(exclusions),pd.concat(quality)


def scenarios(rows):
    """Incremental training totals, counting distinct wells across the union."""
    train = rows[rows.split.eq("train")]
    scenarios = [("current",[])] + [(f"add_{c}",[c]) for c in ADDED] + [("all",ADDED)]
    result = []
    for name,extra in scenarios:
        d = train[train.folder.isin(CURRENT+extra)]
        counts = d.groupby(DESIGN)[["events","exact_events","positives","negatives","normal_seconds"]].sum()
        hits = d[d.events==1].groupby(DESIGN)
        counts["event_wells"] = hits.well.nunique()
        counts["mechanisms"] = hits.folder.nunique()
        counts["monitored_wells"] = d[d.positives+d.negatives>0].groupby(DESIGN).well.nunique()
        counts["negative_per_positive"] = counts.negatives/counts.positives
        counts["normal_hours"] = counts.normal_seconds/3600
        if not extra:
            base = counts.copy()
        delta = (counts-base).add_prefix("change_")
        result.append(pd.concat([counts,delta],axis=1).reset_index().assign(scenario=name))
    return pd.concat(result,ignore_index=True)


def run():
    d,overlap = records()
    info, sensors, counts = [],[],[]
    samples = {w:[] for w in WINDOWS}
    for r in d.itertuples():
        meta = dict(instance=r.instance,split=r.split,well=r.well,folder=r.folder_class)
        facts, channels, rows = assess(r,samples)
        info.append(facts)
        sensors.extend({**meta,**s} for s in channels)
        counts.extend({**meta,**s} for s in rows)
        if (r.Index+1)%200==0:
            print("Checked",r.Index+1,"real recordings",flush=True)
    inventory = pd.concat([d,pd.DataFrame(info)],axis=1)
    rows = pd.DataFrame(counts)
    totals, reasons, coverage = summarize(rows,pd.DataFrame(sensors))
    save(inventory,"all_class_inventory")
    save(inventory_summary(inventory),"all_class_summary")
    save(overlap,"all_class_overlaps")
    save(totals,"all_class_forecasting_eligibility")
    save(coverage,"all_class_sensor_coverage")
    save(reasons,"all_class_exclusion_reasons")
    save(scenarios(rows),"potential_class_expansion")
    save(rows[rows.folder.ne(0)],"all_class_event_audit")
    matched = {w:pd.concat(parts).set_index(KEY,drop=False).sort_index() for w,parts in samples.items()}
    pairs = matched_contrasts(matched)
    save(pairs,"all_class_training_pairs")
    save(relevance(pairs),"all_class_training_signals")
    print("Assessment complete",len(inventory),"recordings",len(overlap),"overlaps")


if __name__=="__main__":
    run()

