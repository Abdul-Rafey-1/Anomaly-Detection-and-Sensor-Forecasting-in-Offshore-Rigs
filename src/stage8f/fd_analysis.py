"""Predefined matched early-warning features. Development-only descriptive evidence."""
import numpy as np
import pandas as pd
from .temporal_features import read,KEY
from .residual_features import read_fc
from experiments.stage_8f.inputs import save

def run():
    m=read("origins")
    f=read("trailing_features").drop(columns=KEY)
    residual=read_fc("residual_features").drop(columns=KEY).add_prefix("res_")
    f=pd.concat([f,residual],axis=1)
    index=pd.MultiIndex.from_frame(m[KEY]);rows=[]
    for name,g in m[m.target==1].groupby("instance"):
        # Native 15 and 5 minute leads, first scheduled minute at or after each desired lead.
        onset=g.onset.iloc[0]
        for lead in [15,5]:
            eligible=g[g.origin>=onset-pd.Timedelta(minutes=lead)]
            if eligible.empty:continue
            i=eligible.index[0];key=(name,m.origin[i]-pd.Timedelta(minutes=60))
            if key not in index:continue
            j=index.get_loc(key)
            if m.target[j]!=0:continue
            for feature in f:
                a,b=f.loc[i,feature],f.loc[j,feature]
                if np.isfinite(a) and np.isfinite(b):
                    rows.append(dict(well=m.well[i],instance=name,folder=m.folder[i],lead_min=lead,
                        feature=feature,normal=b,prefault=a,difference=a-b))
    pairs=pd.DataFrame(rows);save("fd_precursor_pairs",pairs)
    effects=[]
    for key,g in pairs.groupby(["folder","lead_min","feature"]):
        by=g.groupby("well").difference.median()
        med=by.median();scale=np.median(abs(by-med))*1.4826
        omitted=[by.drop(w).median() for w in by.index] if len(by)>1 else [np.nan]
        effects.append(dict(folder=key[0],lead_min=key[1],feature=key[2],events=g.instance.nunique(),
            wells=len(by),median_difference=med,effect_size=med/scale if scale>0 else np.nan,
            positive_wells=(by>0).sum(),negative_wells=(by<0).sum(),
            omission_min=np.nanmin(omitted) if len(by)>1 else np.nan,
            omission_max=np.nanmax(omitted) if len(by)>1 else np.nan))
    e=pd.DataFrame(effects)
    save("paired_feature_effects",e)
    save("signal_existence_results",e.assign(
        direction_consistent=(e.positive_wells.eq(e.wells)|e.negative_wells.eq(e.wells))&e.wells.ge(4),
        interpretation="exploratory descriptive screen; no multiplicity-adjusted inference"))
if __name__=="__main__":run()

