"""Recover the English evaluation rows from the frozen panel. No fitting by default."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

HERE=Path(__file__).resolve().parent
E=HERE.parent/"final_manuscript_experiments/external_validation"
OUT=HERE/"figure_source_data/external_replication"

def panel_from_extracts():
    """Rebuild the survivor panel with the original field and time-zone rules."""
    df=pd.read_csv(E/"raw/NHLE_scheduled.csv")
    df["scheduled"]=pd.to_datetime(df.date,unit="ms",utc=True).dt.tz_convert("Europe/London").dt.year
    u=df.loc[df.scheduled.lt(2016),["id","scheduled"]].sort_values("id").reset_index(drop=True)
    for yr in range(2016,2027):
        r=pd.read_csv(E/f"raw/HAR_{yr}.csv")
        ids=pd.to_numeric(r.loc[r.category.eq("Scheduled Monument"),"id"]).dropna().astype(int)
        u[str(yr)]=u.id.isin(ids).astype(int)
    return u

def score_table(frame,task,refit=False):
    tr=frame.loc[frame.year<=2021]
    ev=frame.loc[frame.year>=2023].copy()
    ev["training_frequency"]=tr.y.mean()
    ev["copy_current"]=ev.current
    names={"training_frequency":"Training frequency","copy_current":"Copy current state"}
    if refit:
        from sklearn.linear_model import LogisticRegression
        cols=(["current"] if task=="B" else [])+["previous","prior_share"]
        fit=LogisticRegression(C=1,max_iter=400,random_state=42).fit(tr[cols],tr.y)
        ev["regenerated_logistic"]=fit.predict_proba(ev[cols])[:,1]
        names["regenerated_logistic"]="Logistic"
    ref=pd.read_csv(E/"external_validation_results.csv")
    for s,model in names.items():
        row=ref[(ref.task==task)&(ref.model==model)].iloc[0]
        y=ev.y
        v=[len(y),y.sum(),ev[s].mean(),average_precision_score(y,ev[s]),roc_auc_score(y,ev[s]),((y-ev[s])**2).mean()]
        assert np.allclose(v,row[["n","events","mean_p","AP","AUROC","Brier"]].astype(float),atol=2e-8,rtol=1e-6),(task,model)
    return ev

def export(rebuild=False,refit=False):
    u=pd.read_csv(E/"registered_states.csv")
    OUT.mkdir(exist_ok=True,parents=True)
    if rebuild:
        check=panel_from_extracts()
        pd.testing.assert_frame_equal(u,check,check_dtype=False)
        print("Raw fields reproduce the saved panel",len(u))
    x=u[list(map(str,range(2016,2027)))].to_numpy()
    d=pd.concat([pd.DataFrame(dict(id=u.id,year=2016+j,current=x[:,j],previous=x[:,j-1],
                          prior_share=x[:,:j].mean(1),y=x[:,j+1])) for j in range(1,10)],ignore_index=True)
    d["split"]=np.select([d.year<=2021,d.year>=2023],["fit","test"],default="boundary")
    d["next_year"]=d.year+1
    if not refit:
        d.to_csv(OUT/"english_features_labels.csv.gz",index=False)
    for t in "ABC":
        g=d if t=="B" else d.loc[d.current.eq(int(t=="C"))]
        ev=score_table(g,t,refit)
        fields=["id","year","next_year","current","y","training_frequency","copy_current"]
        if refit: fields+=["regenerated_logistic"]
        path=OUT/(("refitted_" if refit else "baselines_")+t+".csv.gz")
        ev[fields].to_csv(path,index=False)
        print(t,len(ev),int(ev.y.sum()),path.name)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--rebuild",action="store_true",help="Compare the raw-field rebuild with the archived panel")
    ap.add_argument("--refit",action="store_true",help="Explicit new fits. Separate files, never the lost historical vectors.")
    args=ap.parse_args()
    export(args.rebuild,args.refit)
