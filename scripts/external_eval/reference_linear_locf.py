import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np
from common import *
v,m,split,mu,sd=load()
te=split["test"]; x,mn=v[te],m[te]
protos=[("mcar",0.1),("mcar",0.3),("mcar",0.5),("block",None)]
out={}
for p,r in protos:
    rows={"locf":[],"linear":[],"mean":[]}
    for seed in range(5):
        me=draw_mask(mn,p,r,seed=seed); tgt=(mn>0.5)&(me<0.5)
        xo=x*me
        rows["locf"].append(score(x,locf(xo,me,mu),tgt,sd))
        rows["linear"].append(score(x,linear(xo,me,mu),tgt,sd))
        rows["mean"].append(score(x,np.broadcast_to(mu,x.shape),tgt,sd))
    key=f"{p}_{r if r else 8}"
    out[key]={k:{"mae_mean":np.mean([q['mae'] for q in vv]),"mae_sd":np.std([q['mae'] for q in vv]),
              "rmse":np.mean([q['rmse'] for q in vv]),"nmae":np.mean([q['nmae'] for q in vv]),
              "per_feat_mae":np.mean([q['per_feat_mae'] for q in vv],0).round(2).tolist()} for k,vv in rows.items()}
    out[key]["n_targets_seed0"]=int(((mn>0.5)&(draw_mask(mn,p,r,seed=0)<0.5)).sum())
    print(key, json.dumps(out[key],default=float))
json.dump(out,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"step1.json"),"w"),default=float,indent=1)
