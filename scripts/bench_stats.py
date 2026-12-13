"""Paired property-weighted uncertainty and influence of single categories."""
import numpy as np
import pandas as pd
from .benchmark import T, R, SCORES


def weighted_ap(y,prob,weights):
    # Evaluate non-interpolated AP at the final member of each tied score.
    order = np.argsort(-prob, kind="stable")
    last = np.r_[prob[order][:-1]!=prob[order][1:],True]
    w = weights[:,order]
    tp = np.cumsum(w*y[order],axis=1)[:,last]
    prec = tp/np.cumsum(w,axis=1)[:,last]
    return (prec*np.diff(tp,axis=1,prepend=0.)).sum(axis=1)/tp[:,-1]


def paired(data,results,dec):
    name = dec["backbone"]
    full = name+" | A+B+C"
    comparisons = [(full,name),(name+" | A+B",name),(name+" | A+C",name),
                   (full,name+" | A+B"),(full,name+" | A+C"),(full,name+" | A+B+fixed")]
    comparisons.extend((m+" | A+B+C",m) for m in dec["representatives"] if m!=name)
    comparisons.extend([(full,"Historical frequency"),(full,"First-order transition"),(full,"TabICLv2"),
                        (full,"FT-Transformer"),("FT-Transformer",name)])
    labels = list(dict.fromkeys(x for ab in comparisons for x in ab))
    rng = np.random.default_rng(42)
    site,ids = pd.factorize(data.site_id)
    weights = np.vstack([np.ones(len(ids)),rng.exponential(size=(500,len(ids)))])[:,site]
    groups = list(data.groupby("target").indices.values())
    y = data.y.to_numpy()
    samples = {}
    for key in labels:
        p = data[key].to_numpy()
        macro = np.mean([weighted_ap(y[g],p[g],weights[:,g]) for g in groups],axis=0)
        micro = weighted_ap(y,p,weights)
        brier = weights @ ((y-p)**2)/weights.sum(axis=1)
        draws = np.c_[macro,micro,brier]
        metrics = ["macro_AP","micro_AP","Brier"]
        assert np.allclose(draws[0],results.loc[key,metrics].to_numpy(float),atol=1e-10)
        samples[key]=draws
    rows=[]
    for a,b in comparisons:
        draws = samples[a]-samples[b]
        ci = np.quantile(draws[1:],[.025,.975],axis=0)
        for i,k in enumerate(metrics):
            rows.append(dict(model=a,comparator=b,metric=k,difference=draws[0,i],
                             low=ci[0,i],high=ci[1,i],draws=len(draws)-1,sites=len(ids)))
    delta=pd.DataFrame(rows)
    delta.to_csv(T/"paired_differences.csv",index=False)
    return delta


def summarize(dec):
    name=dec["backbone"]
    full=name+" | A+B+C"
    val=pd.read_csv(T/"validation.csv").set_index("label")
    scores=pd.read_csv(T/"test.csv").set_index("label")
    data=pd.read_csv(R/"test_probabilities.csv")
    assert set(val.index)==set(dec["models"])
    assert len(scores)==len(val)+6 and set(scores.index)==set(data.columns[5:])
    table=scores.join(val[SCORES+["early_AP","late_AP","train_s","predict_s"]].add_prefix("val_"))
    table=table.sort_values("macro_AP",ascending=False)
    table["test_rank_all"]=table.macro_AP.rank(ascending=False,method="min").astype(int)
    table["validation_rank"]=table.val_macro_AP.rank(ascending=False,method="min").astype("Int64")
    table.to_csv(T/"comparison.csv")
    keys=["site_id","year"]
    # One shortlisted category per report. Resolve equal scores by category ID.
    pick={}
    for label in scores.index:
        top=data.sort_values([label,"target"],ascending=[False,True]).drop_duplicates(keys)
        pick[label]=top.set_index(keys).y.sort_index()
    positive=int(data.groupby(keys).y.max().sum())
    rows=[]
    for label,h in pick.items():
        rows.append(dict(label=label,reports=len(h),reports_with_addition=positive,
                         hits=int(h.sum()),precision=h.mean(),recall=h.sum()/positive,
                         gained_vs_backbone=int((h>pick[name]).sum()),
                         lost_vs_backbone=int((h<pick[name]).sum())))
    pd.DataFrame(rows).to_csv(T/"monitoring.csv",index=False)
    split=pd.read_csv("data/prediction_features.csv").groupby(keys+["next_year","split"]).y.agg(
        eligible_targets="size",events="sum").reset_index()
    split["selection_stage"]=np.select([split.year<=2006,split.year.between(2010,2013)],
                                       ["fit","validation"],default="excluded")
    split.to_csv(R/"index_splits.csv",index=False)
    scores.loc[scores.model==name].to_csv(T/"ablation.csv")
    scores.loc[scores.model.isin(dec["representatives"]) & scores.variant.isin(["A","A+B+C"])].to_csv(T/"transfer.csv")
    targets=pd.read_csv(T/"test_targets.csv")
    # Descriptive influence diagnostic only. This never changes the evaluation set.
    by_label=targets.pivot(index="label",columns="target",values="AP")
    omit=by_label.rsub(by_label.sum(axis=1),axis=0)/(by_label.shape[1]-1)
    omit.columns=["omit_"+f for f in omit.columns]
    omit.insert(0,"all_targets",by_label.mean(axis=1))
    omit.sort_values("all_targets",ascending=False).to_csv(T/"leave_one_target_out.csv")
    at=targets[targets.label==name].set_index("target")[["n","events","AP"]].rename(columns={"AP":"backbone_AP"})
    at["DTNP_AP"]=targets[targets.label==full].set_index("target").AP
    at["difference"]=at.DTNP_AP-at.backbone_AP
    at["delta_without_target"]=(at.difference.sum()-at.difference)/(len(at)-1)
    at.to_csv(T/"target_contributions.csv")
    delta=paired(data,scores,dec)
    print(table[SCORES].round(5).to_string())
    print(delta[delta.metric=="macro_AP"].round(5).to_string(index=False))
    return table,at,delta,data
