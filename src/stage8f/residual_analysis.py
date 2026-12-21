"""Exploratory matched development comparisons after locking normal-only choices."""
import pandas as pd
import numpy as np
from .residual_features import read_fc,read,KEY,SENSORS,STATS,METHODS,C,save,table


def compare():
    meta,avail = read("origins"),read_fc("availability")
    raw = read("raw_features")
    comp = read_fc("comparison_features").set_index(["row","sensor","method"])
    choices = table("forecaster_selection").set_index(["held_out","sensor"]).method
    keys = pd.MultiIndex.from_frame(meta[KEY])
    pos = meta[meta.target.eq(1)&avail.selected.ge(2)].drop_duplicates("instance")
    pairs, timing = [],[]
    for i,row in pos.iterrows():
        ids = [keys.get_loc((row.instance,row.origin-pd.Timedelta(minutes=k)))
               if (row.instance,row.origin-pd.Timedelta(minutes=k)) in keys else -1
               for k in [0,30,C["pairing_offset_minutes"],90]]
        _,early,j,old = ids
        if j<0 or avail.selected[j]<2:
            continue
        assert meta.target[j]==0
        for s in SENSORS:
            chosen = choices[row.well,s]
            details = dict(instance=row.instance,well=row.well,folder=row.folder,sensor=s,
                           origin=row.origin,lead_s=(row.onset-row.origin).total_seconds())
            for method in METHODS:
                if min(avail[method][i],avail[method][j])<2 and method!=chosen:
                    continue
                end,control = [comp.loc[(a,s,method)].to_numpy() for a in (i,j)]
                if not (np.isfinite(end).all() and np.isfinite(control).all()):
                    continue
                d = dict(**details,method=method,selected=method==chosen)
                for k,a,b in zip(STATS,end,control):
                    d["before_"+k],d["pre_"+k],d["change_"+k] = b,a,a-b
                pairs.append(d)
                if method==chosen and min(ids)>=0 and avail.selected.iloc[ids].min()>=2:
                    # Before the final input, compare consecutive 30-minute movements
                    # against the immediately preceding movement on the same scale.
                    assert meta.target[early]==meta.target[old]==0
                    err = np.array([comp.loc[(a,s,method),"absolute"] for a in [old,j,early,i]])
                    level = raw.loc[[old,j,early,i],s+"_mean"].to_numpy()
                    if np.isfinite(err).all() and np.isfinite(level).all():
                        e,r = abs(np.diff(err)),abs(np.diff(level))
                        timing.append(dict(**details,residual_earlier=int(e[1]>e[0]),raw_earlier=int(r[1]>r[0]),
                            residual_late=int(e[2]>e[0]),raw_late=int(r[2]>r[0])))
    q = pd.DataFrame(pairs)
    q = q.sort_values(["instance","sensor","method"])
    save("residual_matched_pairs",q)
    # All candidate comparisons share the sensor, event and both matched origins.
    common = q.groupby(["instance","sensor"]).method.transform("nunique")==len(METHODS)
    groups = pd.concat([q[common],q[q.selected].assign(method="selected")])
    summary=[]
    for keys,g in groups.groupby(["folder","method","sensor"]):
        for k in STATS:
            by = g.groupby("well")[["before_"+k,"pre_"+k,"change_"+k]].median()
            m = by["change_"+k]
            summary.append(dict(folder=keys[0],method=keys[1],sensor=keys[2],feature=k,
                events=len(g),wells=len(by),normal=by["before_"+k].median(),prefault=by["pre_"+k].median(),
                change=m.median(),up_wells=(m>0).sum(),down_wells=(m<0).sum(),
                tied_wells=(m==0).sum(),min_change=m.min(),max_change=m.max()))
    save("prefault_residual_analysis",summary)
    # An equal vote for sensors inside an event, events inside a well, then wells.
    signed = groups[["folder","method","well","instance"]].copy()
    for k in STATS:
        signed[k] = np.sign(groups["change_"+k])
    events = signed.groupby(["folder","method","well","instance"])[STATS].mean().reset_index()
    wells = events.groupby(["folder","method","well"])[STATS].mean().reset_index()
    save("residual_well_scores",wells)
    scores = wells.groupby(["folder","method"])[STATS].mean()
    scores["wells"] = wells.groupby(["folder","method"]).size()
    scores["events"] = events.groupby(["folder","method"]).size()
    save("residual_class_scores",scores.reset_index())
    timing = pd.DataFrame(timing)
    save("residual_timing_pairs",timing)
    cols=["residual_earlier","raw_earlier","residual_late","raw_late"]
    by = timing.groupby(["folder","well","instance"])[cols].mean().groupby(["folder","well"]).mean()
    save("residual_timing_by_well",by.reset_index())
    print(scores.loc[(slice(None),"selected"),:].round(3).to_string())
    print(by.groupby("folder").mean().round(3), "timing events",timing.instance.nunique())
    print("Selected pairs",q[q.selected].instance.nunique(),q[q.selected].well.nunique())


if __name__=="__main__":
    compare()

