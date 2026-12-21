"""Same compact feature definitions with a 60-minute input and 30-minute reference."""
import numpy as np
import pandas as pd
from ..normalization import usable
from ..residual_features import cusum
W=60
def features(x,raw,reference):
    t=np.arange(W)-(W-1)/2
    mean=x.mean(1);center=x-mean[:,None,:]
    center=np.where((np.ptp(x,axis=1)==0)[:,None,:],0.,center)
    sd=np.sqrt((center**2).sum(1)/(W-1))
    slope=(center*t[None,:,None]).sum(1)/(t@t)
    values={"mean":mean,"sd":sd,"slope":slope,"recent":x[:,-5:].mean(1)-mean}
    from experiments.stage_8f.inputs import SENSORS
    result={s+"_"+k:v[:,j] for j,s in enumerate(SENSORS) for k,v in values.items()}
    mu,sigma,_=reference
    both=usable(mu,sigma)[:,[0,3]].all(1)
    result["pressure_drop"]=(raw[:,:,0].mean(1)-raw[:,:,3].mean(1)-(mu[:,0]-mu[:,3]))/np.where(both,np.hypot(sigma[:,0],sigma[:,3]),np.nan)
    varying=usable(raw.mean(1),raw.std(1,ddof=1))
    for name,j in [("pressure_corr",3),("pt_corr",1)]:
        denom=(W-1)*sd[:,0]*sd[:,j]
        ok=varying[:,0]&varying[:,j]&(denom>0)
        result[name]=np.clip((center[:,:,0]*center[:,:,j]).sum(1)/np.where(ok,denom,np.nan),-1,1)
    return pd.DataFrame(result),pd.DataFrame()
def block(z):
    assert z.shape[1]==W
    up,down=cusum(z);t=np.arange(W)-(W-1)/2
    return np.column_stack([z.mean(1),z.std(1,ddof=1),up.max(1),down.max(1),
                           abs(z).mean(1),(z*t).sum(1)/(t@t),z.sum(1)])
def summary(z):
    ew=np.zeros(len(z));up=ew.copy();down=ew.copy()
    for j in range(W):
        ew=.2*z[:,j]+.8*ew
        up=np.maximum(0,up+z[:,j]-.5);down=np.maximum(0,down-z[:,j]-.5)
    return np.column_stack([abs(z[:,-1]),z[:,-1],-z[:,-1],abs(ew),np.maximum(up,down)])

