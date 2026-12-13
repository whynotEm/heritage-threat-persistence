"""Plot coordinates and evaluation metrics without fitting any estimators."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, f1_score
from sklearn.calibration import calibration_curve

HERE=Path(__file__).resolve().parent
P=HERE.parent
A=P/"autonomous_exploration"
D=HERE/"figure_source_data"
METRICS=["macro_AP","micro_AP","macro_AUROC","macro_F1","Brier"]

def read(f):
    return pd.read_csv(f)

def curves(name,d,models,n_bins):
    coords=[]
    for m in models:
        p,y=d[m],d.y
        fp,tp,t=roc_curve(y,p)
        pr,r,h=precision_recall_curve(y,p)
        obs,hat=calibration_curve(y,p,n_bins=n_bins,strategy="quantile")
        for kind,x,v,c in [("ROC",fp,tp,t),("PR",r,pr,np.r_[h,np.nan]),("calibration",hat,obs,np.full(len(obs),np.nan))]:
            coords.append(pd.DataFrame(dict(model=m,curve=kind,x=x,y=v,threshold=c)))
    pd.concat(coords).to_csv(D/"calibration"/f"{name}.csv.gz",index=False)

def distribution(d,names,task):
    # Score frequencies only. No property, year, report key, or joins across models.
    return pd.concat([d.groupby(["target",m],sort=True).y.agg(n="size",events="sum").rename_axis(["target","score"])
                     .reset_index().assign(model=m,task=task) for m in names],ignore_index=True)

def summarize(hist,reference):
    result=[]
    for (task,model),g in hist.groupby(["task","model"]):
        r=reference.loc[task,model]
        def metrics(z):
            y=np.repeat([0,1],len(z))
            p=np.tile(z.score.to_numpy(),2)
            w=np.r_[z.n-z.events,z.events]
            nz=w>0
            y,p,w=y[nz],p[nz],w[nz]
            if np.unique(y).size!=2: return [np.nan]*3
            return [average_precision_score(y,p,sample_weight=w),roc_auc_score(y,p,sample_weight=w),
                    f1_score(y,p>=r.threshold,sample_weight=w,zero_division=0)]
        a,u,f=np.nanmean([metrics(z) for _,z in g.groupby("target")],axis=0)
        b=((g.n-g.events)*g.score**2+g.events*(1-g.score)**2).sum()/g.n.sum()
        result.append(dict(task=task,model=model,macro_AP=a,micro_AP=metrics(g)[0],macro_AUROC=u,macro_F1=f,Brier=b))
    q=pd.DataFrame(result).set_index(["task","model"])
    err=(q-reference.loc[q.index,METRICS]).abs()
    print("Scores checked",len(q),"max absolute deviations",err.max().to_dict())
    if not (err<1e-8).all().all():
        print(err[(err>=1e-8).any(axis=1)])
        raise ValueError("Check CSV precision, tied scores and decision thresholds")
    return q

def export():
    for path in ["calibration","model_comparison","monitoring_utility"]:
        (D/path).mkdir(exist_ok=True,parents=True)
    ref=pd.concat([read(A/"final_model_comparison.csv"),read(A/"tables/tasks_BC.csv")]).set_index(["task","model"])
    dest=D/"model_comparison/score_frequencies.csv.gz"
    if (A/"results/predictions_A.csv").exists():
        blocks=[]
        for t in "ABC":
            d=pd.read_csv(A/f"results/predictions_{t}.csv",float_precision="round_trip")
            names=list(d.columns[6:])
            assert set(names)==set(ref.loc[t].index)
            curves("test_"+t,d,names,10)
            blocks.append(distribution(d,names,t))
            if t=="A":
                rows=[]
                for name in names:
                    z=d.sort_values([name,"target"],ascending=[False,True]).copy()
                    z["rank"]=z.groupby(["site_id","year"]).cumcount()+1
                    for k in (1,2,3,5):
                        s=z.assign(reviewed=z["rank"].le(k))
                        s["hits"]=s.y*s.reviewed
                        v=s.groupby("target").agg(eligible=("y","size"),events=("y","sum"),reviewed=("reviewed","sum"),hits=("hits","sum"))
                        rows.append(v.assign(recall=v.hits/v.events,model=name,k=k))
                q=pd.concat(rows).reset_index()
                a=q.groupby(["model","k"])[["reviewed","hits"]].sum()
                b=read(A/"monitoring_utility_results.csv").set_index(["model","k"])
                assert np.allclose(a,b.loc[a.index,["reviewed","hits"]])
                q.to_csv(D/"monitoring_utility/category_recall.csv",index=False)
        hist=pd.concat(blocks)
        hist.to_csv(dest,index=False)
        for key in ["predictions","geographic_predictions"]:
            d=read(P/f"results/{key}.csv")
            curves(key,d,["M0","M1","M2"],8)
        d=read(P/"benchmark/results/validation_probabilities.csv")
        curves("validation",d,d.columns[5:],10)
    else:
        print("Using archived score distributions")
    hist=pd.read_csv(dest,float_precision="round_trip")
    scores=summarize(hist,ref)
    print(scores.loc["A"].sort_values("macro_AP",ascending=False).head(3).round(5).to_string())
    return scores

if __name__=="__main__":
    export()
