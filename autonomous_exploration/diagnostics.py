"""Post-evaluation diagnostics only. No searching, calibration or refitting."""
from heritage import *
from metrics import score
from evaluate_locked import ap_draws
import json

def diagnostics():
    # Compare immediate re-entry with 001, standardised to the composition of observed 10x triples.
    a=panel()
    valid=a.eligible & a.groupby("site_id").eligible.shift(-1,fill_value=False)
    first=a[valid]
    third=a.groupby("site_id")[NEXT].shift(-1)[valid]
    gap2=a.groupby("site_id").gap.shift(-1)[valid]
    ix,j=np.where(first[NEXT].to_numpy()==0)
    z=pd.DataFrame(dict(period=first.period.to_numpy()[ix],site=first.site_id.to_numpy()[ix],
              target=np.asarray(F)[j],gap2=gap2.to_numpy()[ix].astype(int),
              prior=first[F].to_numpy(int)[ix,j],event=third.to_numpy(int)[ix,j]))
    res=[]
    for dims in [["target"],["target","period"],["target","period","gap2"]]:
        cols=dims+["prior"]
        s=z.groupby(cols).event.agg(["size","sum","mean"]).unstack().dropna()
        # The same stratum weights apply to both groups. Do not extrapolate to empty cells.
        w=s["size"][1]/s["size"][1].sum()
        r1=(s["mean"][1]*w).sum();r0=(s["mean"][0]*w).sum()
        res.append(dict(standardized_by="+".join(dims),strata=len(s),covered10=s["size"][1].sum(),
           all10=z.prior.sum(),reentry=r1,reference=r0,difference=r1-r0))
    out(pd.DataFrame(res),T/"recurrence_standardized.csv")
    d=pd.read_csv(R/"predictions_A.csv")
    w=pd.read_csv(T/"single_event_influence.csv")
    w["new_rank"]=w.groupby(["site_id","year","target"]).macro_AP_after.rank(ascending=False,method="min")
    event=w.groupby("model").agg(min_change=("macro_change","min"),max_change=("macro_change","max"),
        best_rank=("new_rank","min"),worst_rank=("new_rank","max"),defined=("new_rank","count")).reset_index()
    out(event,T/"event_ranks.csv")
    # Category-level leave-one-out with a common reference, no post-test model changes.
    rare=json.loads((R/"lock.json").read_text())["rare"]
    row,_,_=score(d,d.current,d["Locked frequency"],.5,rare)
    abc=pd.read_csv(T/"tasks_ABC.csv")
    row.update(model="Copy state",task="A",source="deterministic reference",status="OK")
    out(pd.concat([abc,pd.DataFrame([row])],ignore_index=True),T/"task_comparison.csv")
    rng=np.random.default_rng(42)
    site,ids=pd.factorize(d.site_id)
    weights=np.vstack([np.ones(len(ids)),rng.exponential(size=(500,len(ids)))])[:,site]
    y=d.y.to_numpy()
    groups=list(d.groupby("target").indices.values())
    effects=[]
    for label,ref in [("Shared history","Separate history"),("Shared history","Shared base"),
                      ("History + static","Shared history")]:
        def macro(k):
            p=d[k].to_numpy()
            return np.mean([ap_draws(y[g],p[g],weights[:,g]) for g in groups],axis=0)
        q=macro(label)-macro(ref)
        effects.append(dict(method=label,reference=ref,difference=q[0],low=np.quantile(q[1:],.025),
                            high=np.quantile(q[1:],.975),draws=500))
    out(pd.DataFrame(effects),T/"explanatory_contrasts.csv")
    # Check identical review budgets even when fewer than k targets remain.
    u=pd.read_csv("monitoring_utility_results.csv")
    assert u.groupby("k").reviewed.nunique().max()==1
    # Post-lock uncertainty for review recall. The random comparator uses exact inclusion probabilities.
    locked=json.loads((R/"lock.json").read_text())
    primary=locked["selected"]
    keys=["site_id","year"]
    references=["Shared history","Historical frequency","FT-Transformer","Uniform random expectation"]
    positions={}
    for model in [primary]+references[:-1]:
        ranked=d.sort_values([model,"target"],ascending=[False,True])
        positions[model]=ranked.groupby(keys).cumcount().reindex(d.index).to_numpy()+1
    candidates=d.groupby(keys).y.transform("size").to_numpy()
    intervals=[]
    for k in locked["budgets"]:
        pick=(positions[primary]<=k).astype(float)
        for ref in references:
            baseline=(positions[ref]<=k) if ref in positions else np.minimum(1.,k/candidates)
            for scope,mask in [("all",y==1),("rare",(y==1)&d.target.isin(rare).to_numpy())]:
                w=weights[:,mask]
                delta=(w@(pick-baseline)[mask])/w.sum(1)
                intervals.append(dict(method=primary,reference=ref,k=k,scope=scope,events=mask.sum(),
                    recall_difference=delta[0],low=np.quantile(delta[1:],.025),high=np.quantile(delta[1:],.975),
                    draws=500))
    out(pd.DataFrame(intervals),T/"review_intervals.csv")
    assert len(d)==4512 and d.y.sum()==94 and d.current.sum()==0
    assert len(d)==len(d.drop_duplicates(["site_id","year","target"]))
    p=pd.read_csv(T/"per_target.csv")
    full=pd.read_csv("final_model_comparison.csv").set_index("model")
    assert np.allclose(p[p.task=="A"].groupby("model").AP.mean().reindex(full.index),full.macro_AP)
    print("Common support",res[-1])
    print("Additional explanatory contrasts",effects)
