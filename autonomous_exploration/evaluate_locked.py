"""Final comparison. Does not fit, search or change configurations using the test scores."""
from forecast import *
from metrics import average_precision_score
from pathlib import Path

def ap_draws(y,p,w):
    # Same tied-score, non-interpolated AP as in the original paired comparison.
    ix=np.argsort(-p,kind="stable")
    last=np.r_[p[ix][1:]!=p[ix][:-1],True]
    v=w[:,ix]
    tp=np.cumsum(v*y[ix],axis=1)[:,last]
    prec=tp/np.cumsum(v,axis=1)[:,last]
    return (prec*np.diff(tp,axis=1,prepend=0)).sum(1)/tp[:,-1]

def paired(frame,lock):
    selected=lock["selected"]
    names=list(dict.fromkeys([selected]+lock["contrasts"]+["History + fixed"]))
    groups=list(frame.groupby("target").indices.values())
    site,ids=pd.factorize(frame.site_id)
    rng=np.random.default_rng(42)
    w=np.vstack([np.ones(len(ids)),rng.exponential(size=(500,len(ids)))])[:,site]
    y=frame.y.to_numpy()
    scores={};rows=[]
    for name in names:
        p=frame[name].to_numpy()
        macro=np.mean([ap_draws(y[ix],p[ix],w[:,ix]) for ix in groups],axis=0)
        micro=ap_draws(y,p,w)
        bs=w@((p-y)**2)/w.sum(1)
        assert np.isclose(micro[0],average_precision_score(y,p))
        scores[name]=np.c_[macro,micro,bs]
        if name==selected:continue
        diff=scores[selected]-scores[name]
        for j,k in enumerate(["macro_AP","micro_AP","Brier"]):
            lo,hi=np.quantile(diff[1:,j],[.025,.975])
            rows.append(dict(method=selected,reference=name,metric=k,difference=diff[0,j],
                             low=lo,high=hi,draws=500,sites=len(ids)))
    out(pd.DataFrame(rows),T/"paired_intervals.csv")

def sensitivity(frame,details):
    w=details.pivot(index="model",columns="target",values="macro_without")
    base=details.groupby("model").AP.mean()
    w.insert(0,"full",base)
    rank=w.rank(method="min",ascending=False)
    out(w.reset_index(),T/"single_category_AP.csv")
    out(rank.reset_index(),T/"single_category_ranks.csv")
    rows=[]
    for name in w.index:
        for target,g in frame.groupby("target"):
            y,p=g.y.to_numpy(),g[name].to_numpy()
            ap=average_precision_score(y,p)
            for i in np.flatnonzero(y):
                # If the only case is removed, AP for this category is undefined.
                after=average_precision_score(np.delete(y,i),np.delete(p,i)) if y.sum()>1 else np.nan
                rows.append(dict(model=name,target=target,site_id=g.site_id.iloc[i],year=g.year.iloc[i],
                    events=y.sum(),event_rank=1+(p>p[i]).sum()+.5*((p==p[i]).sum()-1),AP=ap,
                    macro_AP_after=base[name]+(after-ap)/len(KEEP),macro_change=(after-ap)/len(KEEP)))
    out(pd.DataFrame(rows),T/"single_event_influence.csv")

def evaluate():
    lock=json.loads((R/"lock.json").read_text())
    choice=lock["selected"]
    if Path("final_model_comparison.csv").exists():
        raise ValueError("A final evaluation is already present. Preserve it.")
    d=examples(2023)
    records=[];targets=[];bins=[];periods=[];coeff=[];models={}
    oldpred=pd.read_csv(OLD/"results/test_probabilities.csv")
    oldscore=pd.read_csv(OLD/"tables/test.csv").set_index("label")
    for task in "ABC":
        tr,te=build(d,2017,2023,task)
        pred=te[ID].copy()
        rare=lock["rare"] if task=="A" else []
        names=(lock["methods"] if task=="A" else list(dict.fromkeys(lock["task_BC"])))
        old=list(oldscore.index) if task=="A" else []
        if old:
            # The original file is year-major. This panel is property-major.
            keys=["site_id","year","target"]
            assert len(te)==len(oldpred)
            oldpred=te[keys].merge(oldpred,on=keys,how="left",sort=False,validate="1:1")
            assert np.array_equal(te[["next_year","y"]].to_numpy(),oldpred[["next_year","y"]].to_numpy())
        cache={}
        threshold=tr.y.mean()
        times=[]
        for name in names+old:
            try:
                if name in old:
                    p=oldpred[name].to_numpy()
                    ts,ps=oldscore.loc[name,["train_s","predict_s"]]
                    source="archived";obj=None
                else:
                    p,ts,ps,obj=model(name,tr,te,d,2017,task,cache)
                    source="additional"
                s,per,b=score(te,p,te.rate,threshold,rare,True)
                if name in old:
                    assert abs(s["macro_AP"]-oldscore.loc[name,"macro_AP"])<1e-8
                if name==choice:
                    obj["threshold"]=threshold
                    models[task]=obj
                    assert np.allclose(p,expit(logit(obj["estimator"].predict_proba(te[obj["features"]])[:,1])+obj["shift"]))
                    if hasattr(obj["estimator"],"steps"):
                        coeff+= [dict(task=task,feature=k,log_odds_per_SD=v,abs_coefficient=abs(v))
                                 for k,v in zip(obj["features"],obj["estimator"][-1].coef_[0])]
                    out(te[ID+obj["features"]].loc[:,lambda x:~x.columns.duplicated()],R/f"inputs_{task}.csv")
                records.append(dict(task=task,model=name,status="OK",source=source,fit_s=ts,predict_s=ps,
                                    train_n=len(tr),train_positive=int(tr.y.sum()),**s))
                pred[name]=p
                targets.append(per.assign(task=task,model=name))
                bins.extend([dict(task=task,model=name,**z) for z in b])
                if task=="A":
                    for label,idx in [("2017-2019",te.year<=2019),("2021-2023",te.year>=2021)]:
                        ss,_,_=score(te.loc[idx].reset_index(drop=True),p[idx],te.rate[idx],threshold,rare)
                        periods.append(dict(period=label,model=name,**ss))
            except Exception as exc:
                records.append(dict(task=task,model=name,status="FAILED",reason=str(exc)))
                out(pd.DataFrame(records),T/"incomplete_evaluation.csv")
                raise
        # Full precision prevents rounding from breaking ties in a subsequent reanalysis.
        pred.to_csv(R/f"predictions_{task}.csv",index=False)
        if task=="A":
            a=pred
            out(utility(a,names+old,rare),"monitoring_utility_results.csv")
    results=pd.DataFrame(records)
    details=pd.concat(targets)
    out(details,T/"per_target.csv")
    out(pd.DataFrame(bins),T/"calibration.csv")
    out(pd.DataFrame(periods),T/"test_periods.csv")
    out(pd.DataFrame(coeff),T/"coefficients.csv")
    out(results[results.task!="A"],T/"tasks_BC.csv")
    out(results[results.model.isin([choice,"Locked frequency","Copy state","Separate history","Shared history"])],T/"tasks_ABC.csv")
    paired(a,lock)
    sensitivity(a,details[details.task=="A"])
    joblib.dump(models,R/"final_models.joblib",compress=3)
    res=results[results.task=="A"].sort_values("macro_AP",ascending=False).copy()
    res.insert(0,"rank_macro_AP",res.macro_AP.rank(method="min",ascending=False).astype(int))
    out(res,"final_model_comparison.csv")
    print(res[res.model.isin(names+lock['methods']+lock["contrasts"])][["model","macro_AP","micro_AP","macro_AUROC","Brier","BSS","rare_macro_AP"]].round(5).to_string(index=False))
    print(results[results.task!="A"][["task","model","rows","events","prevalence","macro_AP","micro_AP_lift","macro_AUROC","BSS"]].round(4).to_string(index=False))
