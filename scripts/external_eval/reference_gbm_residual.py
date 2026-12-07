import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, time, numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from common import *
v,m,split,mu,sd=load()
PROTOS=[("mcar",0.1),("mcar",0.3),("mcar",0.5),("block",None)]
K=50

def feats(x, me):
    """Per-cell design matrix (B,T,F,nf) in normalized units, built only from context."""
    xn=(x-mu)/sd
    mun=np.zeros(6)
    lin=linear(xn*me,me,mun)
    lo=locf(xn*me,me,mun)
    p_i,p_v,n_i,n_v,t=neighbors(xn*me,me); T=x.shape[1]
    dp=np.where(p_i>=0,t-p_i,99).astype(np.float32); dn=np.where(n_i<T,n_i-t,99).astype(np.float32)
    nocb=np.where(n_i<T,n_v,0.0)
    wmean=(xn*me).sum(1,keepdims=True)/np.maximum(me.sum(1,keepdims=True),1)
    wmean=np.broadcast_to(wmean,x.shape)
    obsv=np.where(me>0.5,xn,-99.0)
    tt=np.broadcast_to(np.arange(T)[None,:,None]/T,x.shape)
    blocks=[lin,lo,nocb,dp,dn,wmean,obsv]   # each (B,T,F)
    return blocks, tt, lin

def design(blocks, tt, idx, f):
    b,t_,_=idx
    cols=[blk[b,t_,:] for blk in blocks]   # each (N,F) -> all features' info at that time step
    cols.append(tt[b,t_,0][:,None])
    return np.concatenate(cols,1).astype(np.float32)

def collect(windows, seeds, per_proto):
    rows={f:([],[],[]) for f in range(6)}
    rng=np.random.default_rng(123)
    for (p,r),sdd in zip(PROTOS,seeds):
        x,mn=v[windows],m[windows]
        me=draw_mask(mn,p,r,seed=sdd)
        blocks,tt,lin=feats(x,me)
        dist=gap_distance(me)
        for f in range(6):
            tgt=np.argwhere((mn[...,f]>0.5)&(me[...,f]<0.5))
            if per_proto and len(tgt)>per_proto: tgt=tgt[rng.choice(len(tgt),per_proto,replace=False)]
            idx=(tgt[:,0],tgt[:,1],None)
            X=design(blocks,tt,idx,f)
            y=(x[tgt[:,0],tgt[:,1],f]-mu[f])/sd[f]
            rows[f][0].append(X); rows[f][1].append(y); rows[f][2].append(np.c_[dist[tgt[:,0],tgt[:,1],f], lin[tgt[:,0],tgt[:,1],f]])
    return {f:(np.concatenate(a),np.concatenate(b),np.concatenate(c)) for f,(a,b,c) in rows.items()}

t0=time.time()
tr=collect(split["train"],[101,102,103,104],50000)
models={}
for f in range(6):
    X,y,_=tr[f]
    mdl=HistGradientBoostingRegressor(loss="absolute_error",max_iter=300,learning_rate=0.1,max_leaf_nodes=63,random_state=0)
    mdl.fit(X,y); models[f]=mdl
    print("fit",FEATS[f],X.shape,round(time.time()-t0),"s",flush=True)

# residual banks from VAL (calibration), normalized units, bucketed by gap distance + level
def dbucket(d): return np.digitize(d,[1.5,2.5,4.5,8.5,50])  # 1,2,3-4,5-8,9+,none
cal=collect(split["val"],[201,202,203,204],None)
banks={}
for f in range(6):
    X,y,(info)=cal[f]
    d=dbucket(info[:,0])
    for name,pred in (("hgb",models[f].predict(X)),("linear",info[:,1])):
        res=y-pred
        lv_edges=np.quantile(pred,[0.2,0.4,0.6,0.8])
        lv=np.digitize(pred,lv_edges)
        banks[(name,f)]=(lv_edges,{(a,b):np.quantile(res[(d==a)&(lv==b)],(np.arange(K)+0.5)/K) for a in range(6) for b in range(5) if ((d==a)&(lv==b)).sum()>=30},np.quantile(res,(np.arange(K)+0.5)/K))

def ensemble(name,f,pred,dist):
    lv_edges,tab,glob=banks[(name,f)]
    d=dbucket(dist); lv=np.digitize(pred,lv_edges)
    out=np.empty((len(pred),K))
    for i,(a,b) in enumerate(zip(d,lv)):
        out[i]=pred[i]+tab.get((a,b),glob)
    return out

# TEST
te=split["test"]; x,mn=v[te],m[te]
results={}
for (p,r) in PROTOS:
    key=f"{p}_{r if r else 8}"; results[key]={}
    for seed in (0,1,2):
        me=draw_mask(mn,p,r,seed=seed); tgt=(mn>0.5)&(me<0.5)
        blocks,tt,lin=feats(x,me); dist=gap_distance(me)
        meanfill={"hgb":x*me,"linear":linear(x*me,me,mu)}
        samp={k:np.repeat((x*me)[:,None],K,1) for k in ("hgb","linear")}
        for f in range(6):
            cells=np.argwhere(tgt[...,f]); b,t_=cells[:,0],cells[:,1]
            X=design(blocks,tt,(b,t_,None),f)
            preds={"hgb":models[f].predict(X),"linear":lin[b,t_,f]}
            for k,pn in preds.items():
                meanfill[k][b,t_,f]=pn*sd[f]+mu[f]
                ens=ensemble(k,f,pn,dist[b,t_,f])*sd[f]+mu[f]
                samp[k][b,:,t_,f]=ens
        for k in ("hgb","linear"):
            s_point=score(x,meanfill[k],tgt,sd)
            s_prob=score(x,np.median(samp[k],1) if False else meanfill[k],tgt,sd,samples=samp[k])
            results[key].setdefault(k,[]).append({**s_point,"crps":s_prob["crps"],"cov50":s_prob["cov50"],"cov90":s_prob["cov90"]})
        print(key,seed,{k:{q:round(results[key][k][-1][q],3) for q in ("mae","rmse","nmae","crps","cov50","cov90")} for k in ("hgb","linear")},flush=True)
json.dump(results,open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"step2.json"),"w"),default=float)
print("done",round(time.time()-t0),"s")
