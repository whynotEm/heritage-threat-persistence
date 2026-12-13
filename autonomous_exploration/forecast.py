"""Fixed development comparison, then one exploratory evaluation on the historical holdout."""
import json
import joblib
from time import perf_counter
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from catboost import CatBoostClassifier
from heritage import T,R,OLD,out,KEEP
from features import BASE,HIST,NET,ID,examples,build
from metrics import score,utility

ORIGINS=[2005,2008,2011]
REFERENCES=["Locked frequency","Locked transition"]
CHECKS=["Separate base","Shared base","Separate history","Shared history"]
NETWORKS=["History + "+key for key in NET]
TRIALS=["Pooled CatBoost","Recent weighted","Intercept update"]
CHOICES=["Shared base","Shared history","History + shrunk"]+TRIALS
CONTROL=REFERENCES+CHECKS+NETWORKS
ALL=CONTROL+TRIALS
BENCH="Random Forest | A+B+C"

def design(name,tr):
    cols=BASE+[k for k in tr if k.startswith("region_")]
    if name not in ("Separate base","Shared base"):
        cols=cols+HIST
    if name in NETWORKS:
        cols=cols+NET[name.split()[-1]]
    if not name.startswith("Separate"):
        cols=cols+[k for k in tr if k.startswith("target_")]
    return cols

def logistic():
    return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=800,random_state=42))

def intercept_update(d,origin,task):
    # Nested time split only inside the outer fit block. Fold-specific rates and graphs.
    end=origin-4
    a,b=build(d,end-3,end,task)
    cols=design("Shared history",a)
    m=logistic().fit(a[cols],a.y)
    lp=m.decision_function(b[cols])
    return brentq(lambda z:expit(lp+z).mean()-b.y.mean(),-25,25)

def model(name,tr,te,d,origin,task,cache):
    tic=perf_counter()
    if name in REFERENCES or name=="Copy state":
        key={"Locked frequency":"rate","Locked transition":"transition","Copy state":"current"}[name]
        return te[key].to_numpy(float),0.,perf_counter()-tic,None
    key="Shared history" if name=="Intercept update" else name
    cols=design(key,tr)
    shift=intercept_update(d,origin,task) if name=="Intercept update" else 0.
    if key in cache:
        p,ts,ps,obj=cache[key]
        return expit(logit(p.clip(1e-12,1-1e-12))+shift),ts+perf_counter()-tic,ps,dict(obj,shift=shift)
    if name.startswith("Separate"):
        models={}
        for k,g in tr.groupby("target"):
            models[k]=logistic().fit(g[cols],g.y) if g.y.nunique()==2 else float((g.y.sum()+1)/(len(g)+2))
        train_s=perf_counter()-tic
        tic=perf_counter()
        p=np.zeros(len(te))
        for k,g in te.groupby("target"):
            m=models[k]
            p[g.index]=m if isinstance(m,float) else m.predict_proba(g[cols])[:,1]
        return p,train_s,perf_counter()-tic,None
    if name=="Pooled CatBoost":
        m=CatBoostClassifier(iterations=120,depth=4,learning_rate=.05,random_seed=42,
            verbose=False,thread_count=1,allow_writing_files=False).fit(tr[cols],tr.y)
    else:
        kw={}
        if name=="Recent weighted":
            w=2**((tr.year-tr.year.max())/6)
            kw["logisticregression__sample_weight"]=w/w.mean()
        m=logistic().fit(tr[cols],tr.y,**kw)
    train_s=perf_counter()-tic
    tic=perf_counter()
    p=m.predict_proba(te[cols])[:,1]
    if shift: p=expit(logit(p.clip(1e-12,1-1e-12))+shift)
    obj=dict(estimator=m,features=cols,shift=shift,task=task,method=name)
    res=p,train_s,perf_counter()-tic,obj
    if name=="Shared history": cache[key]=res
    return res

def develop():
    if (R/"lock.json").exists(): raise ValueError("Selection already fixed")
    d=examples(2013)
    records=[];details=[];allpred=[]
    for origin in ORIGINS:
        tr,te=build(d,origin,origin+2,"A")
        rare=tr.groupby("target").y.sum().loc[lambda s:s<=30].index
        pred=te[ID].copy()
        pred["origin"]=origin
        cache={}
        for name in ALL:
            rec=dict(model=name,origin=origin,last_fit_anchor=int(tr.year.max()),
                last_fit_outcome=int(tr.next_year.max()),validation_end=int(te.year.max()),fit_rows=len(tr))
            try:
                p,ts,ps,obj=model(name,tr,te,d,origin,"A",cache)
                s,per,_=score(te,p,te.rate,tr.y.mean(),rare)
                rec.update(s,status="OK",fit_s=ts,predict_s=ps,reason="",
                           log_odds_shift=obj["shift"] if obj else 0.)
                pred[name]=p
                details.append(per.assign(model=name,origin=origin))
            except Exception as err:
                rec.update(status="FAILED",reason=str(err)[:180])
            records.append(rec)
        allpred.append(pred)
    res=pd.DataFrame(records)
    out(res,"exploration_results.csv")
    out(pd.concat(details),T/"development_targets.csv")
    out(pd.concat(allpred),R/"development_predictions.csv")
    agg=res[res.status=="OK"].groupby("model").agg(folds=("origin","size"),mean_AP=("macro_AP","mean"),
        weakest_AP=("macro_AP","min"),sd_AP=("macro_AP","std"),mean_Brier=("Brier","mean"),
        mean_micro=("micro_AP","mean"),mean_AUROC=("macro_AUROC","mean"),fit_s=("fit_s","sum")).reset_index()
    agg=agg.sort_values("mean_AP",ascending=False)
    cand=agg[agg.model.isin(CHOICES)&(agg.folds==len(ORIGINS))]
    short=cand[cand.mean_AP>=cand.mean_AP.max()-.002]
    chosen=short.sort_values(["mean_Brier","weakest_AP","model"],ascending=[True,False,True]).iloc[0].model
    agg["selectable"]=agg.model.isin(CHOICES)
    agg["selected"]=agg.model==chosen
    out(agg,T/"development_rank.csv")
    sup=d[d.current==0].groupby("target").y.sum()
    lock=dict(selected=chosen,methods=list(dict.fromkeys(CONTROL+[chosen])),
       controls=CONTROL,selection_pool=CHOICES,folds=ORIGINS,target_codes=KEEP,rare=sup[sup<=30].index.tolist(),
       rule="unweighted mean of supported within-fold macro AP, within .002 choose lowest mean Brier, then highest minimum AP",
       evaluation="exploratory 2017-2023 only, train index <=2013, observed outcomes <=2016",
       task_BC=["Locked frequency","Copy state","Separate history","Shared history",chosen],
       budgets=[1,2,3,5],ties="ascending category ID",primary="Task A macro AP",
       contrasts=["Historical frequency","First-order transition","Random Forest","FT-Transformer",BENCH,
                  "Separate history","Shared base","Shared history","Locked frequency"],
       parameters=dict(seed=42,C=.1,category_min_events_from_original=10,
                       recent_half_life=6,local_half_life=5,window=12,transition_strength=20,
                       shrink_strength=40,calibration_years=4,draws=500,cat_depth=4,cat_iterations=120,cat_lr=.05))
    (R/"lock.json").write_text(json.dumps(lock,indent=2))
    print(agg.round(5).to_string(index=False),flush=True)
    print("Selected",chosen,"Failures",len(res[res.status!="OK"]),flush=True)
