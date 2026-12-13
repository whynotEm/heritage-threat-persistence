"""No aggregate or network is estimated from evaluation-period rows."""
from heritage import panel,F,KEEP,NEXT,network
import numpy as np
import pandas as pd
BASE=["year","age","since_prior","n_current","prior_count","ever_target","prior_share","rate","current"]+F
HIST=["log_prior_hits","log_years_last","previous_hit","current_run","last3_share","decayed_share",
      "reports5","last_turnover","combo_run","new_last_time","previous_observed"]
NET={"static":["jac_avg","jac_peak"],"fixed":["fixed_avg","fixed_peak"],
     "window":["window_avg","window_peak"],"shrunk":["shrink_avg","shrink_peak"]}
ID=["site_id","year","next_year","target","current","y"]
WINDOW=12

def examples(end):
    a=panel()
    a=a[a.year<=end]
    rows=[]
    for site,g in a.groupby("site_id"):
        history=[];times=[];run=np.zeros(len(F),dtype=int);combo=0;last=None
        for r in g.itertuples():
            if not r.labelled:
                last=None
                run[:]=0;combo=0
                continue
            x=np.array([getattr(r,f) for f in F],int)
            prev=last is not None
            run=np.where(x==last,run+1,1) if prev else np.ones(len(F),int)
            combo=combo+1 if prev and np.array_equal(last,x) else 1
            if r.eligible and (r.year<=2013 or 2017<=r.year<=2023):
                past=np.array(history,dtype=float).reshape(-1,len(F))
                since=r.year-np.asarray(times)
                n=len(times)
                freq=np.average(past,axis=0,weights=2**(-since/5.)) if n else np.zeros(len(F))
                for j,k in enumerate(F):
                    if k not in KEEP: continue
                    h=past[:,j]
                    hits=int(h.sum())
                    rows.append(dict(site_id=site,year=r.year,next_year=int(r.next_year),region=r.region,
                        target=k,current=x[j],y=int(getattr(r,NEXT[j])),age=r.year-r.inscribed,
                        n_current=x.sum(),since_prior=r.since_prior,prior_count=n,ever_target=int(hits>0),
                        prior_share=hits/max(n,1),log_prior_hits=np.log1p(hits),
                        log_years_last=np.log1p(since[h==1][-1]) if hits else 0.,
                        previous_hit=int(last[j]) if prev else 0,current_run=run[j],
                        last3_share=h[-3:].mean() if n else 0.,decayed_share=freq[j],
                        reports5=(since<=5).sum(),last_turnover=(x!=last).sum() if prev else 0,
                        combo_run=combo,new_last_time=(x>last).sum() if prev else 0,
                        previous_observed=int(prev),**dict(zip(F,x))))
            history.append(x);times.append(r.year);last=x
    return pd.DataFrame(rows)

def risk_set(d,task):
    if task=="A": return d[d.current==0].reset_index(drop=True)
    if task=="C": return d[d.current==1].reset_index(drop=True)
    return d.reset_index(drop=True)

def totals(x):
    j=x.target.map(F.index).to_numpy(int)
    a=x[F].to_numpy(float)
    one=np.eye(len(F))[j]
    n=one.sum(0); p=one.T@x.y.to_numpy(float)
    den=a.T@one
    num=a.T@(one*x.y.to_numpy()[:,None])
    return n,p,den,num

def matrices(hist,year,task):
    early=hist[hist.next_year<year]
    n,p,den,num=totals(early)
    prior=(p+1)/(n+(20 if task=="A" else 2))
    fixed=(num-den*prior)/(den+20)
    recent=early[early.next_year>=year-WINDOW]
    n2,p2,d2,a2=totals(recent)
    pr=(p2+20*prior)/(n2+20)
    window=(a2-d2*pr)/(d2+20)
    # Regularise the recent source effect towards its long-run counterpart.
    shrunk=(a2-d2*pr+40*fixed)/(d2+40)
    return prior,fixed,window,shrunk

def build(d,origin,last,task):
    # All anchors in the common fitting block can contribute to co-occurrence.
    block=d[(d.year+3<origin)|d.year.between(origin,last)]
    train=block[block.year+3<origin].drop_duplicates(["site_id","year"])
    frame=risk_set(block,task)
    h=frame[frame.year+3<origin]
    assert h.next_year.max()<origin and h.year.max()<=origin-4
    for yr,b in frame.groupby("year"):
        src=train[train.next_year<yr]
        jac=np.nan_to_num(network(src[F].to_numpy(float))[1])
        rate,fixed,window,shrunk=matrices(h,yr,task)
        ids=b.target.map(F.index).to_numpy()
        xi=b[F].to_numpy(bool)
        xi[np.arange(len(b)),ids]=False
        frame.loc[b.index,"rate"]=rate[ids]
        frame.loc[b.index,"transition"]=rate[ids]
        cnt=xi.sum(1)
        for key,m in zip(NET,[jac,fixed,window,shrunk]):
            w=m.T[ids]
            avg=(w*xi).sum(1)/np.maximum(cnt,1)
            peak=np.where(cnt>0,np.where(xi,w,-np.inf).max(1),0.)
            frame.loc[b.index,NET[key][0]]=avg
            frame.loc[b.index,NET[key][1]]=peak
            if key=="fixed":
                frame.loc[b.index,"transition"]=np.clip(rate[ids]+avg,0,1)
    for k in sorted(h.region.unique()):
        frame["region_"+k]=(frame.region==k).astype(float)
    for k in KEEP:
        frame["target_"+k]=(frame.target==k).astype(float)
    fit=frame[frame.year<origin].reset_index(drop=True)
    ev=frame[frame.year>=origin].reset_index(drop=True)
    assert len(ev)>0 and ev.year.min()>=origin and (ev.next_year-ev.year).between(1,3).all()
    return fit,ev
