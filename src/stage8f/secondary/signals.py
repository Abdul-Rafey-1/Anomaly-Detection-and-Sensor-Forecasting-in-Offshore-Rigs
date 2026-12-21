"""Matched native-lead comparisons on the same events, times and earlier controls."""
import numpy as np
import pandas as pd
from experiments.stage_8f.inputs import DATA,TABLES,FILES,SENSORS
from ..normalization import inputs,usable,MIN
from ..forecasters import select
from ..residual_features import cusum
from .eligibility import OUT,save

def extra(frame,origin,window):
    clock=pd.DatetimeIndex(frame.origin);i=clock.get_indexer([origin])[0]
    if i<window+29:return {}
    if clock[i]-clock[i-window-29]!=(window+29)*MIN:return {}
    x=frame[SENSORS].to_numpy()
    ref=x[i-window-29:i-window+1]
    scale=ref.std(0,ddof=1);mean=ref.mean(0)
    z=(x[i-window+1:i+1]-mean)/np.where(usable(mean,scale),scale,np.nan)
    ew=np.zeros(5)
    for row in z:ew=.2*row+.8*ew
    up,down=cusum(z.T)
    return {s+"_"+k:values[j] for j,s in enumerate(SENSORS)
            for k,values in [("EWMA",abs(ew)),("CUSUM_up",up[:,-1]),("CUSUM_down",down[:,-1])]}

def run():
    main=pd.read_parquet(DATA/"8fe/training_features.parquet").set_index(["instance","origin"])
    secondary=pd.read_parquet(OUT/"training_features.parquet").set_index(["instance","origin"])
    bins,_=inputs();frames=dict(tuple(bins.groupby("instance")))
    recipes=pd.read_csv(TABLES/"forecast_by_well.csv")
    rows=[]
    for r in FILES[FILES.onset_time.notna()].itertuples():
        choice=select(recipes,[r.well]).set_index("sensor").method
        for lead in [15,30]:
            origin=(r.onset_time-lead*MIN).ceil("min")
            control=origin-120*MIN
            keys=[(r.instance,t) for t in [origin,control]]
            if not all(k in main.index and k in secondary.index for k in keys):continue
            a=main.loc[keys];b=secondary.loc[keys]
            if a.target.iloc[1]!=0 or b.target.iloc[1]!=0:continue
            if min(a.available_temporal.min(),b.available_temporal.min())<2:continue
            from .features import TEMP
            values={}
            for label,frame,W in [("main",a,30),("secondary",b,60)]:
                out={key:frame[key].to_numpy() for key in TEMP}
                for s in SENSORS:
                    for stat in ["bias","sd","positive","negative"]:
                        out["res_"+s+"_"+stat]=frame[choice[s]+"__"+s+"_"+stat].to_numpy()
                extras=[extra(frames[r.instance],t,W) for t in [origin,control]]
                for key in extras[0]:
                    out[key]=np.array([extras[0][key],extras[1].get(key,np.nan)])
                values[label]=out
            for feature in set(values["main"])&set(values["secondary"]):
                if not all(np.isfinite(values[label][feature]).all() for label in values):continue
                for label,out in values.items():
                    pre,normal=out[feature]
                    rows.append(dict(configuration=label,folder=r.folder_class,instance=r.instance,well=r.well,
                        lead_min=lead,actual_lead_s=(r.onset_time-origin).total_seconds(),feature=feature,
                        normal=normal,prefault=pre,difference=pre-normal,control_gap_min=120))
    pairs=pd.DataFrame(rows)
    save("paired_precursor_values",pairs)
    summary=[]
    for key,g in pairs.groupby(["configuration","folder","lead_min","feature"]):
        well=g.groupby("well").difference.median();median=well.median()
        scale=1.4826*np.median(abs(well-median))
        omitted=[well.drop(w).median() for w in well.index] if len(well)>1 else [np.nan]
        summary.append(dict(configuration=key[0],folder=key[1],lead_min=key[2],feature=key[3],
            events=g.instance.nunique(),wells=len(well),median_difference=median,
            effect_size=median/scale if scale>0 else np.nan,positive_wells=(well>0).sum(),negative_wells=(well<0).sum(),
            omission_min=np.nanmin(omitted) if len(well)>1 else np.nan,
            omission_max=np.nanmax(omitted) if len(well)>1 else np.nan,
            interpretation="exploratory matched measurement changes; window and normalization-reference timing differ"))
    save("signal_existence_results",summary)
if __name__=="__main__":run()

