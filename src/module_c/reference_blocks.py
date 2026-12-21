"""Pointers to contiguous training-normal native sequences. No forecasting fits."""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from .eligibility import save
from .preprocessing import OUT,S5

def run():
    source=pq.ParquetFile(OUT/"train_60s.parquet")
    cols=["instance","well","timestamp","normal_fit",*[s+"_complete" for s in S5]]
    active={};rows=[]
    def flush(s):
        if s not in active:return
        file,well,start,end=active.pop(s)
        seconds=int((end-start).total_seconds())+61
        rows.append(dict(sensor=s,instance=file,well=well,start=start-pd.Timedelta(seconds=60),
            end=end,seconds=seconds,usable_300s=seconds>=300,usable_600s=seconds>=600,
            fit300_plus_error300=seconds>=600,fit600_plus_error300=seconds>=900))
    for batch in source.iter_batches(batch_size=75000,columns=cols):
        d=batch.to_pandas()
        change=(d.instance.ne(d.instance.shift())|d.timestamp.diff().ne(pd.Timedelta(seconds=1))).to_numpy(copy=True)
        change[0]=False
        for s in S5:
            valid=(d.normal_fit&d[s+"_complete"]).to_numpy()
            start=np.flatnonzero(valid & (change|~np.r_[False,valid[:-1]]))
            stop=np.flatnonzero(valid & (np.r_[change[1:],True]|~np.r_[valid[1:],False]))
            if not len(start):
                flush(s);continue
            for a,b in zip(start,stop):
                left,right=d.iloc[a],d.iloc[b]
                prior=active.get(s)
                if a==0 and prior and left.instance==prior[0] and left.timestamp-prior[3]==pd.Timedelta(seconds=1):
                    active[s]=(prior[0],prior[1],prior[2],right.timestamp)
                else:
                    flush(s)
                    active[s]=(left.instance,left.well,left.timestamp,right.timestamp)
                if b<len(d)-1:flush(s)
    for s in S5:flush(s)
    save("forecast_reference_blocks",rows)

if __name__=="__main__":run()

