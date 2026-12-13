import numpy as np
import pandas as pd
from math import comb
from sklearn.metrics import average_precision_score,roc_auc_score,f1_score
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

def score(b,p,baseline,threshold,rare=(),detail=False):
    p=np.asarray(p)
    y=b.y.to_numpy()
    assert np.isfinite(p).all() and p.min()>=0 and p.max()<=1
    per=[]
    for target,idx in b.groupby("target").indices.items():
        yy,pp=y[idx],p[idx]
        prev=yy.mean()
        ok=0<prev<1
        ap=average_precision_score(yy,pp) if ok else np.nan
        per.append(dict(target=target,n=len(yy),events=yy.sum(),prevalence=prev,mean_p=pp.mean(),
            AP=ap,AP_lift=ap/prev if ok else np.nan,AUROC=roc_auc_score(yy,pp) if ok else np.nan,
            Brier=np.mean((yy-pp)**2),F1=f1_score(yy,pp>=threshold,zero_division=0) if ok else np.nan))
    per=pd.DataFrame(per)
    use=per.AP.notna()
    per["macro_contribution"]=per.AP/use.sum()
    per["macro_without"]=(per.AP.sum()-per.AP)/(use.sum()-1) if use.sum()>1 else np.nan
    bs=np.mean((y-p)**2)
    ref=np.mean((y-np.asarray(baseline))**2)
    ok=len(np.unique(y))==2
    ap=average_precision_score(y,p) if ok else np.nan
    row=dict(rows=len(b),sites=b.site_id.nunique(),events=int(y.sum()),prevalence=y.mean(),
        mean_p=p.mean(),bias=p.mean()-y.mean(),macro_AP=per.AP.mean(),supported=int(use.sum()),
        macro_random=per.loc[use,"prevalence"].mean(),macro_AP_lift=per.AP.mean()/per.loc[use,"prevalence"].mean(),
        rare_macro_AP=per.loc[per.target.isin(rare),"AP"].mean() if len(rare) else np.nan,
        micro_AP=ap,micro_AP_lift=ap/y.mean() if ok else np.nan,macro_AUROC=per.AUROC.mean(),
        micro_AUROC=roc_auc_score(y,p) if ok else np.nan,Brier=bs,BSS=1-bs/ref if ref>0 else np.nan,
        macro_F1=per.F1.mean(),threshold=threshold)
    bins=[]
    if detail:
        lp=logit(p.clip(1e-6,1-1e-6))
        if ok and np.ptp(lp)>1e-7:
            # Evaluation diagnostic only. Never used to modify any probability.
            m=LogisticRegression(penalty=None,max_iter=400,tol=1e-8).fit(lp[:,None],y)
            row.update(cal_slope=m.coef_[0,0],cal_intercept=m.intercept_[0])
        else:
            row.update(cal_slope=np.nan,cal_intercept=np.nan)
        edges=np.unique(np.quantile(p,np.arange(.1,1,.1)))
        cats=np.searchsorted(edges,p,side="left")
        for group in np.unique(cats):
            ii=cats==group
            bins.append(dict(bin_id=group,n=ii.sum(),mean_p=p[ii].mean(),observed=y[ii].mean()))
        row["ECE"]=sum(abs(r["mean_p"]-r["observed"])*r["n"] for r in bins)/len(b)
    return row,per,bins

def utility(d,names,rare):
    keys=["site_id","year"]
    all_scores=[]
    n=d.groupby(keys).size()
    a=d.groupby(keys).y.sum()
    positives=int(a.sum())
    positive_reports=int((a>0).sum())
    r=d.target.isin(rare)
    rare_total=int(d.loc[r,"y"].sum())
    rare_n=d.assign(rare_hit=d.y*r).groupby(keys).rare_hit.sum()
    for k in [1,2,3,5]:
        reviews=n.clip(upper=k)
        total=int(reviews.sum())
        rand=(reviews*a/n).sum()
        rand_rare=(reviews*rare_n/n).sum()
        rr=sum(1-comb(int(c-z),int(t))/comb(int(c),int(t)) for c,z,t in zip(n,a,reviews))
        for name in ["Uniform random expectation"]+list(names):
            if name=="Uniform random expectation":
                hits,hit_reports,rare_hits=rand,rr,rand_rare
            else:
                first=d.sort_values([name,"target"],ascending=[False,True]).groupby(keys).head(k)
                assert len(first)==total
                hits=first.y.sum()
                hit_reports=first.groupby(keys).y.max().sum()
                rare_hits=first.loc[first.target.isin(rare),"y"].sum()
            all_scores.append(dict(model=name,k=k,candidate_reports=len(n),reviewed=total,
                additions=positives,reports_with_addition=positive_reports,hits=hits,
                hit_reports=hit_reports,precision=hits/total,recall=hits/positives,
                report_recall=hit_reports/positive_reports,lift=hits/rand,report_lift=hit_reports/rr,
                rare_events=rare_total,rare_hits=rare_hits,rare_recall=rare_hits/rare_total,
                rare_lift=rare_hits/rand_rare))
    return pd.DataFrame(all_scores)
