"""Independent survivor frame of pre-2016 scheduled monuments still in the open NHLE."""
from common import *
from sklearn.metrics import average_precision_score,roc_auc_score
from sklearn.linear_model import LogisticRegression

def cohort(years):
    if not (E/"raw/NHLE_scheduled.csv").exists() and (E/"registered_states.csv").exists():
        return read(E/"registered_states.csv"),read(E/"linkage.csv").to_dict("records")
    if not (E/"raw/NHLE_scheduled.csv").exists():
        import subprocess
        subprocess.run([sys.executable,str(D/"scripts/fetch.py")],check=True)
    b=read(E/"raw/NHLE_scheduled.csv")
    assert b.id.is_unique
    b["scheduled"]=pd.to_datetime(b.date,unit="ms",utc=True).dt.tz_convert("Europe/London").dt.year
    u=b.loc[b.scheduled<2016,["id","scheduled"]].copy().sort_values("id")
    audit=[]
    for y in years:
        r=read(E/f"raw/HAR_{y}.csv")
        z=r[r.category.eq("Scheduled Monument")]
        ids=set(pd.to_numeric(z.id,errors="raise").dropna().astype(int))
        u[str(y)]=u.id.isin(ids).astype(int)
        audit.append(dict(year=y,nhle=len(b),unknown_date=b.scheduled.isna().sum(),
             later=(b.scheduled>=2016).sum(),cohort=len(u),all_features=len(r),scheduled_rows=len(z),
             unique_scheduled=len(ids),duplicates=len(z)-len(ids),outside_current=len(ids-set(b.id)),
             matched_current=len(ids&set(b.id)),in_frame=u[str(y)].sum()))
    save(pd.DataFrame(audit),E/"linkage.csv")
    save(u,E/"registered_states.csv")
    return u,audit

def run():
    years=list(range(2016,2027))
    u,audit=cohort(years)
    x=u[list(map(str,years))].to_numpy()
    a=x[:,:-1];b1=x[:,1:];pp=x[:,:-2];q=x[:,1:-1];next2=x[:,2:]
    counts=np.bincount((2*a+b1).ravel(),minlength=4)
    triples=[(pp==z)&(q==0) for z in [1,0]]
    out=[]
    for i,mask in enumerate([a==0,a==1]+triples):
        num=(mask*(b1 if i<2 else next2)).sum(1)
        den=mask.sum(1)
        out.append(dict(history=["0","1","10","00"][i],events=num.sum(),opportunities=den.sum(),rate=num.sum()/den.sum(),
            assets=len(u),contributing_assets=(den>0).sum()))
    # Preserve within-monument pairing in resampling. Avoid inferring precision for zero observed returns.
    rng=np.random.default_rng(42)
    m=np.stack([f for mask in triples for f in [mask.sum(1),(mask*next2).sum(1)]],axis=1)
    draws=[]
    if min(m[:,1].sum(),m[:,3].sum())>0:
        for i in range(10):
            sums=rng.exponential(size=(50,len(u)))@m
            draws.extend(sums[:,1]/sums[:,0]-sums[:,3]/sums[:,2])
    ci=np.quantile(draws,[.025,.975]) if draws else [np.nan,np.nan]
    save(pd.DataFrame(out),E/"state_transitions.csv")
    save(pd.DataFrame([dict(difference=out[2]["rate"]-out[3]["rate"],low=ci[0],high=ci[1],draws=len(draws),
        n00=counts[0],n01=counts[1],n10=counts[2],n11=counts[3])]),E/"return_difference.csv")
    rows=[]
    for j in range(1,len(years)-1):
        p=x[:,:j]
        rows.append(pd.DataFrame(dict(id=u.id,year=years[j],current=x[:,j],previous=p[:,-1],
            prior_share=p.mean(1),y=x[:,j+1])))
    d=pd.concat(rows,ignore_index=True)
    records=[]
    for k in "ABC":
        g=d if k=="B" else d[d.current==int(k=="C")]
        tr=g[g.year<=2021];ev=g[g.year>=2023]
        assert tr.year.max()+1<ev.year.min()
        cols=(["current"] if k=="B" else [])+["previous","prior_share"]
        model=LogisticRegression(C=1,max_iter=400,random_state=42).fit(tr[cols],tr.y)
        probs={"Training frequency":np.full(len(ev),tr.y.mean()),"Copy current state":ev.current.to_numpy(),
              "Logistic":model.predict_proba(ev[cols])[:,1]}
        y=ev.y.to_numpy()
        for name,p in probs.items():
            ok=len(np.unique(y))==2
            ap=average_precision_score(y,p) if ok else np.nan
            records.append(dict(task=k,model=name,n_fit=len(tr),events_fit=tr.y.sum(),assets_test=ev.id.nunique(),
              n=len(ev),events=y.sum(),prevalence=y.mean(),mean_p=p.mean(),AP=ap,AP_lift=ap/y.mean() if ok else np.nan,
              AUROC=roc_auc_score(y,p) if ok else np.nan,Brier=np.mean((p-y)**2)))
    result=pd.DataFrame(records)
    save(result,E/"external_validation_results.csv")
    print(pd.DataFrame(audit).iloc[[0,-1]].to_string(index=False))
    print(pd.DataFrame(out).to_string(index=False),"interval",ci)
    print(result[["task","model","n","events","prevalence","AP","AUROC","Brier"]].round(6).to_string(index=False))
if __name__=="__main__":run()
