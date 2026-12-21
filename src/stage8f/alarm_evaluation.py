"""Label-independent persistence and event matching."""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

def alarms(d, score, threshold, k=1, n=1):
    if not len(d):return np.zeros(0,bool),np.zeros(0,bool)
    gap=d.instance.ne(d.instance.shift()).to_numpy() | d.origin.diff().ne(pd.Timedelta(minutes=1)).to_numpy()
    missing=~np.isfinite(score)
    reset=gap|missing|np.r_[False,missing[:-1]]
    last=np.maximum.accumulate(np.where(reset,np.arange(len(d)),0))
    length=np.arange(len(d))-last+1
    counts=np.zeros(len(d),int)
    hits=np.isfinite(score)&(score>=threshold)
    for lag in range(n):counts[lag:]+=hits[:len(d)-lag]
    flags=(counts>=k)&(length>=n)&~missing
    starts=flags&(~np.r_[False,flags[:-1]]|gap)
    return flags,starts

def metrics(d,score,flag,start,total_events):
    y=d.target.to_numpy()==1
    tp=int((y&flag).sum());fp=int((~y&flag).sum());fn=int((y&~flag).sum())
    hours=d.normal_seconds.sum()/3600
    events=[];matched=set()
    for name,g in d[y].groupby("instance"):
        idx=d.index.get_indexer(g.index)
        hits=idx[start[idx]]
        lead=(g.onset.iloc[0]-d.origin.iloc[hits[0]]).total_seconds() if len(hits) else np.nan
        events.append(dict(instance=name,well=g.well.iloc[0],folder=g.folder.iloc[0],hit=bool(len(hits)),lead_s=lead))
        if len(hits):matched.add(name)
    precision=tp/(tp+fp) if tp+fp else 0
    recall=tp/(tp+fn) if tp+fn else 0
    ap=average_precision_score(y,score) if y.any() else np.nan
    prevalence=y.mean() if len(y) else np.nan
    row=dict(origins=len(d),events=len(events),hits=len(matched),event_recall=len(matched)/len(events) if events else np.nan,
        coverage_adjusted_recall=len(matched)/total_events if total_events else np.nan,wells=d.well.nunique(),
        ap=ap,prevalence=prevalence,ap_lift=ap/prevalence if prevalence else np.nan,precision=precision,
        recall=recall,f1=2*precision*recall/(precision+recall) if precision+recall else 0,
        false_episodes=int((start&~y).sum()),normal_hours=hours,
        false_per_hour=(start&~y).sum()/hours if hours else np.nan,
        normal_flag_fraction=(flag&~y).sum()/(~y).sum() if (~y).any() else np.nan,
        median_lead_s=pd.Series([e["lead_s"] for e in events],dtype=float).median())
    return row,events

