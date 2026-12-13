"""Descriptive full-series analysis, never used to fit forecasts."""
import numpy as np
import pandas as pd
from scripts.analysis import F,NAMES,NEXT,network,transitions
from pathlib import Path
DATA=Path("../data")
OLD=Path("../benchmark")
T=Path("tables")
R=Path("results")
KEEP=[k for k in F if k not in ["F06","F12"]]
LABEL=dict(zip(F,NAMES))
PERIODS=["1979-1999","2000-2009","2010-2019","2020-2026"]

def out(frame,path):
    frame.to_csv(path,index=False,na_rep="NA",float_format="%.12g")

def panel():
    a=pd.read_csv(DATA/"site_year.csv").sort_values(["site_id","year"]).reset_index(drop=True)
    a["period"]=pd.cut(a.year,[1978,1999,2009,2019,2026],labels=PERIODS).astype(str)
    return a

def groups(x):
    yield "all","all",x
    for v in ["period","region","gap","year","split"]:
        for k,b in x.groupby(v):
            yield v,str(int(k) if v in ["year","gap"] else k),b

def rate(x,n):
    return x/n if n>0 else np.nan

def describe():
    a=panel()
    raw=pd.read_csv(DATA/"soc_reports.csv")
    sec=raw.set_index(["site_id","year"]).threats.fillna("").map(lambda x:frozenset(v.strip() for v in x.split(";") if v.strip()))
    assert sec.index.is_unique and len(sec)==len(a)
    a["sets"]=sec.loc[pd.MultiIndex.from_frame(a[["site_id","year"]])].to_list()
    a["sec_same"]=a.sets.eq(a.groupby("site_id").sets.shift(-1))
    # A third state must be the immediate successor of another valid pair.
    nxt=a.groupby("site_id").eligible.shift(-1,fill_value=False)
    third=a.groupby("site_id")[NEXT].shift(-1).where(nxt,axis=0)
    p=a[a.eligible].copy()
    burden=[];rows=[]
    for group,key,b in groups(p):
        x=b[F].to_numpy(int); y=b[NEXT].to_numpy(int)
        z=third.loc[b.index].to_numpy()
        past=b[["prior_"+k for k in F]].to_numpy()>0
        change=y.sum(1)-x.sum(1)
        burden.append(dict(group=group,stratum=key,pairs=len(b),sites=b.site_id.nunique(),
              mean_index=x.sum(1).mean(),mean_next=y.sum(1).mean(),net_change=change.mean(),
              increase=(change>0).mean(),decrease=(change<0).mean(),
              same_count=(change==0).mean(),same_set=(x==y).all(1).mean(),
              same_secondary=b.sec_same.mean(),any_addition=(y>x).any(1).mean(),
              mean_added=(y>x).sum(1).mean(),mean_removed=(y<x).sum(1).mean()))
        for j,k in enumerate(F+["All"]):
            s,t,u,h=[v[:,j] if k!="All" else v.ravel() for v in (x,y,z,past)]
            n00,n01,n10,n11=np.bincount(2*s+t,minlength=4)
            back=(s==1)&(t==0)&np.isfinite(u)
            stable=(s==0)&(t==0)&np.isfinite(u)
            hist=(s==0)&h
            first=(s==0)&~h
            rows.append(dict(group=group,stratum=key,target=k,name=LABEL.get(k,"All categories"),
                opportunities=len(s),n00=n00,n01=n01,n10=n10,n11=n11,
                p00=rate(n00,n00+n01),p01=rate(n01,n00+n01),p10=rate(n10,n10+n11),
                p11=rate(n11,n10+n11),eligible_10x=back.sum(),n101=(back&(u==1)).sum(),
                p101_given_10=rate((back&(u==1)).sum(),back.sum()),eligible_00x=stable.sum(),
                n001=(stable&(u==1)).sum(),p001_given_00=rate((stable&(u==1)).sum(),stable.sum()),
                absent_seen=hist.sum(),reentries=t[hist].sum(),reentry_rate=rate(t[hist].sum(),hist.sum()),
                absent_unseen=first.sum(),first_entries=t[first].sum(),first_rate=rate(t[first].sum(),first.sum())))
    states=pd.DataFrame(rows)
    out(states[states.group=="all"],"threat_persistence_results.csv")
    out(states,T/"state_strata.csv")
    out(pd.DataFrame(burden),T/"burden.csv")
    # Property-level paired weights account for overlap between consecutive triples.
    rng=np.random.default_rng(42)
    site,ids=pd.factorize(p.site_id)
    w=rng.exponential(size=(500,len(ids)))[:,site]
    x=p[F].to_numpy(); y=p[NEXT].to_numpy();z=third.loc[p.index].to_numpy()
    stat=[]
    for arm,mask in [("10",(x==1)&(y==0)),("00",(x==0)&(y==0))]:
        den=(mask&np.isfinite(z)).sum(1)
        num=(mask&(z==1)).sum(1)
        stat.append((num.sum()/den.sum(),(w@num)/(w@den)))
    out(pd.DataFrame([dict(measure="P(1|10) minus P(1|00)",delta=stat[0][0]-stat[1][0],
        low=np.quantile(stat[0][1]-stat[1][1],.025),high=np.quantile(stat[0][1]-stat[1][1],.975),
        sites=len(ids),draws=500)]),T/"triple_contrast.csv")
    nets=[]
    for period in PERIODS:
        b=a[(a.period==period)&a.labelled]
        joint,jac,phi=network(b[F].to_numpy(float))
        num,den,n,pos=transitions(p[p.period==period])
        for i,k in enumerate(F):
            for j,f in enumerate(F):
                if i==j: continue
                cond=rate(num[i,j],den[i,j])
                other=rate(pos[j]-num[i,j],n[j]-den[i,j])
                nets.append(dict(period=period,source=k,target=f,source_name=LABEL[k],target_name=LABEL[f],
                    shared=joint[i,j],jaccard=jac[i,j],phi=phi[i,j],exposed=den[i,j],additions=num[i,j],
                    unexposed=n[j]-den[i,j],other_additions=pos[j]-num[i,j],conditional=cond,
                    reference=other,difference=cond-other))
    nets=pd.DataFrame(nets);out(nets,T/"period_edges.csv")
    co=nets[nets.source<nets.target].groupby(["source","target"]).agg(
        min_joint=("shared","min"),min_jaccard=("jaccard","min"),mean_jaccard=("jaccard","mean"),
        min_phi=("phi","min"),max_phi=("phi","max"),periods_positive=("phi",lambda s:(s>0).sum()))
    out(co.reset_index().sort_values("min_jaccard",ascending=False),T/"stable_cooccurrence.csv")
    tx=nets.groupby(["source","target"]).agg(min_exposed=("exposed","min"),min_unexposed=("unexposed","min"),
       additions=("additions","sum"),exposed=("exposed","sum"),other_additions=("other_additions","sum"),
       unexposed=("unexposed","sum"),positive_periods=("difference",lambda s:(s>0).sum()),
       mean_difference=("difference","mean"),min_difference=("difference","min"),max_difference=("difference","max"))
    out(tx.reset_index().sort_values("mean_difference",ascending=False),T/"stable_transitions.csv")
    gap=[]
    for split in ["train","test"]:
        b=p[p.split==split]
        for g in [1,2,3]:
            q=b[b.gap==g]
            xx=q[KEEP].to_numpy()
            yy=q[["next_"+f for f in KEEP]].to_numpy()
            gap.append(dict(split=split,gap=g,rows=(1-xx).sum(),events=(yy>xx).sum(),rate=rate((yy>xx).sum(),(1-xx).sum())))
    gap=pd.DataFrame(gap)
    gap["common_gap_weight"]=gap.groupby("gap").rows.transform("sum")/gap.rows.sum()
    gap["weighted_rate"]=gap.rate*gap.common_gap_weight
    out(gap,T/"gap_standardization.csv")
    original=pd.read_csv(OLD/"results/test_probabilities.csv")
    base=pd.read_csv(OLD/"tables/test.csv").set_index("label")
    from sklearn.metrics import average_precision_score
    audit=[]
    for name,row in base.iterrows():
        ap=np.mean([average_precision_score(v.y,v[name]) for _,v in original.groupby("target")])
        assert abs(ap-row.macro_AP)<1e-8
        audit.append(dict(model=name,recomputed_macro_AP=ap,original_macro_AP=row.macro_AP,
            mean_p=original[name].mean(),observed=original.y.mean(),mean_error=(original[name]-original.y).mean(),
            old_top1=original.sort_values([name,"target"],ascending=[False,True]).drop_duplicates(["site_id","year"]).y.sum()))
    out(pd.DataFrame(audit),T/"prior_audit.csv")
    print(states[states.group=="all"][["target","n01","n10","n11","p11","eligible_10x","n101","p101_given_10"]].round(4).to_string(index=False))
    print("Pairs",len(p),"triples",nxt.loc[p.index].sum(),"audit",len(audit))
