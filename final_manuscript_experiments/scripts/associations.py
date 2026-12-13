"""Explanatory models on observed pairs. The follow-up gap never enters the forecast models."""
from common import *
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

def long_data(a):
    rows=[]
    for f in keep:
        b=a.loc[a.eligible,["site_id","year","period","region","gap","prior_labelled","n_factors"]].copy()
        b["target"]=f
        b["current"]=a.loc[b.index,f].astype(int)
        b["y"]=a.loc[b.index,"next_"+f].astype(int)
        b["earlier"]=(a.loc[b.index,"prior_"+f]>0).astype(int)
        last=a.year.where(a[f]==1).groupby(a.site_id).ffill().groupby(a.site_id).shift(1)
        b["years_last"]=b.year-last.loc[b.index]
        assert (b.earlier.eq(b.years_last.notna())).all()
        b["other_count"]=b.n_factors-b.current
        b["log2_prior"]=np.log2(1+b.prior_labelled)
        b["no_prior"]=b.prior_labelled.eq(0).astype(int)
        b["recent"]=b.years_last.le(3).astype(int)
        rows.append(b)
    return pd.concat(rows,ignore_index=True)

def regression(d,task):
    re=task=="Return"
    var="recent" if re else "earlier"
    cols=[var,"other_count","log2_prior"]+([] if re else ["no_prior"])
    adj=["target","region","period","gap"]
    x=pd.concat([d[cols].astype(float),pd.get_dummies(d[adj].astype(str),drop_first=True,dtype=float)],axis=1)
    x.insert(0,"Intercept",1.)
    n=len(x);k=x.shape[1];y=d.y.to_numpy()
    a=x.to_numpy()
    # Unpenalised likelihood. Cluster scores are summed over all categories and years at one site.
    fit=LogisticRegression(solver="newton-cholesky",penalty=None,fit_intercept=False,max_iter=150,tol=1e-10).fit(a,y)
    beta=fit.coef_[0];p=expit(a@beta)
    bread=np.linalg.inv(a.T@(a*(p*(1-p))[:,None]))
    ix,ids=pd.factorize(d.site_id);m=len(ids)
    score=np.zeros((m,k));np.add.at(score,ix,a*(y-p)[:,None])
    v=bread@score.T@score@bread*(m/(m-1))*((n-1)/(n-k))
    se=np.sqrt(np.diag(v))
    if np.max(abs(beta))>15 or np.max(se)>10:
        raise ValueError(f"Check support for {task}")
    res=pd.DataFrame(dict(outcome=task,term=x.columns,n=n,events=int(y.sum()),sites=m,log_OR=beta,cluster_se=se,
            OR=np.exp(beta),lower=np.exp(beta-1.96*se),upper=np.exp(beta+1.96*se)))
    # Absolute contrasts use covariates of the observed subset with previous documentation.
    subset=d.no_prior.eq(0).to_numpy()
    base=a[subset]@beta-a[subset,1]*beta[1]
    row=dict(outcome=task,contrast=var,n_standardized=len(base),p0=expit(base).mean(),
        p1=expit(base+beta[1]).mean(),difference=(expit(base+beta[1])-expit(base)).mean())
    return res,row

def run():
    data=long_data(panel())
    fits=[];standard=[];strata=[]
    for task,block in [("Addition",data[data.current==0]),("Persistence",data[data.current==1]),
        ("Return",data[(data.current==0)&(data.earlier==1)])]:
        res,row=regression(block,task)
        fits.append(res);standard.append(row)
        for col in ["target","period","gap"]:
            v=block.groupby([col,"recent" if task=="Return" else "earlier"]).y.agg(n="size",events="sum",rate="mean").reset_index()
            v.columns=["stratum","exposure","n","events","rate"]
            strata.append(v.assign(group=col,outcome=task))
    f=pd.concat(fits)
    save(f,C/"associated_factors_results.csv")
    save(pd.DataFrame(standard),C/"adjusted_probabilities.csv")
    save(pd.concat(strata),C/"history_strata.csv")
    print(f[f.term.isin(["earlier","recent","other_count","log2_prior","period_2020–26"])][["outcome","term","n","events","sites","OR","lower","upper"]].round(3).to_string(index=False))
    print(pd.DataFrame(standard).round(5).to_string(index=False))
if __name__=="__main__":run()
