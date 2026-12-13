"""Temporal per-threat benchmark. Only validation is available to select()."""
from pathlib import Path
from time import perf_counter
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from .analysis import F, NET, network, transitions
from .bench_models import REF, CLASSIC, DEEP, fit_one

D = Path("benchmark")
T,R,G = [D/s for s in ["tables","results","figures"]]
for folder in [T,R,G]:
    folder.mkdir(exist_ok=True,parents=True)
B = ["static_mean","static_max"]
C = NET[2:]
FIX = ["fixed_mean","fixed_max"]
BASE = ["year","age","since_prior","n_current","prior_count","ever_target","prior_share","base_rate"] + F
MODS = {"A":[], "A+B":B, "A+C":C, "A+B+C":B+C, "A+B+fixed":B+FIX}
META = ["site_id","year","next_year","target","y"]
SCORES = ["macro_AP","micro_AP","macro_AUROC","macro_F1","Brier"]
VAL, TEST = 2010,2017


def cohort(stage):
    cutoff = VAL if stage=="validation" else TEST
    panel = pd.read_csv("data/site_year.csv")
    pairs = panel[panel.eligible]
    early = pairs[pairs.year+3 < VAL]
    support = pd.DataFrame({f:early.loc[early[f]==0,"next_"+f].agg(["size","sum"]) for f in F}).T
    keep = support.index[(support["sum"]>=10)&((support["size"]-support["sum"])>=10)].tolist()
    d = pd.read_csv("data/prediction_features.csv")
    if not set(keep) <= set(d.target):
        raise ValueError("Rebuild features for the early target set")
    d = d[d.target.isin(keep)].copy()
    tr = d[d.year+3 < cutoff].copy().reset_index(drop=True)
    mask = d.year.between(VAL,TEST-4) if stage=="validation" else d.split.eq("test")
    te = d[mask].copy().reset_index(drop=True)
    assert tr.next_year.max()<te.year.min() and set(tr.target)==set(te.target)==set(keep)
    for x in [tr,te]:
        assert (x[F].to_numpy()[np.arange(len(x)),x.target.map(F.index)]==0).all()
        assert not x.duplicated(["site_id","year","target"]).any()
    # Fit rows have historical snapshots as-of their own year. B and the fixed-C
    # ablation are frozen at the forecast origin throughout each evaluation window.
    tr[B+FIX] = tr[NET].to_numpy()
    jac = np.nan_to_num(network(panel.loc[panel.labelled & (panel.year<cutoff),F].to_numpy(float))[1])
    num,den,n,pos = transitions(pairs[pairs.next_year<cutoff])
    p = (pos+1)/(n+20)
    exc = (num-den*p)/(den+20)
    for mat,cols in [(jac,B),(exc,FIX)]:
        w = mat.T[te.target.map(F.index).to_numpy()]
        active = te[F].to_numpy(bool)
        te[cols[0]] = (w*active).sum(axis=1)/active.sum(axis=1)
        te[cols[1]] = np.where(active,w,-np.inf).max(axis=1)
    for k in sorted(tr.region.unique()):
        key="region_"+k
        tr[key]=(tr.region==k).astype(int)
        te[key]=(te.region==k).astype(int)
    cols = BASE + [k for k in tr if k.startswith("region_")]
    if stage=="validation":
        support.to_csv(T/"early_support.csv",index_label="target")
    parts = []
    for split,x in [("fit",tr),("evaluate",te)]:
        a = x.groupby("target").y.agg(["size","sum"])
        a["sites"] = x.groupby("target").site_id.nunique()
        a["period"] = split
        a["first_year"],a["last_year"],a["last_outcome"] = x.year.min(),x.year.max(),x.next_year.max()
        parts.append(a)
        print(stage,split,len(x),int(x.y.sum()),x.site_id.nunique(),len(x.drop_duplicates(["site_id","year"])),flush=True)
    pd.concat(parts).to_csv(T/f"{stage}_support.csv")
    return tr,te,cols


def score(te,p,threshold):
    y = te.y.to_numpy()
    rows = []
    for target,idx in te.groupby("target").indices.items():
        yy,pp = y[idx],p[idx]
        assert len(np.unique(yy))==2
        rows.append(dict(target=target,n=len(yy),events=yy.sum(),mean_p=pp.mean(),
                         AP=average_precision_score(yy,pp),AUROC=roc_auc_score(yy,pp),
                         F1=f1_score(yy,pp>=threshold,zero_division=0),Brier=np.mean((yy-pp)**2)))
    per = pd.DataFrame(rows)
    metrics = dict(macro_AP=per.AP.mean(),micro_AP=average_precision_score(y,p),
                   macro_AUROC=per.AUROC.mean(),macro_F1=per.F1.mean(),Brier=np.mean((y-p)**2),
                   mean_prediction=p.mean(),prevalence=y.mean(),threshold=threshold)
    return metrics,per


def half_ap(te,p,mask):
    q = te[mask].assign(p=p[mask])
    aps = [average_precision_score(g.y,g.p) for _,g in q.groupby("target") if g.y.nunique()==2]
    return np.mean(aps),len(aps)


def predict(name,variant,tr,te,cols,save=False):
    keys = cols+MODS[variant]
    train_time = predict_time = 0.
    models = {}
    epochs = {}
    if name in REF:
        tic = perf_counter()
        pred = te.base_rate.to_numpy(copy=True)
        if name==REF[1]:
            pred += te.mean_transition_excess.to_numpy()
        predict_time = perf_counter()-tic
    else:
        pred = np.zeros(len(te))
        # Standard teacher forcing on fit rows. For an inapplicable previous
        # threat, zero is a structural mask with its active flag always in A.
        x,z = tr.copy(),te.copy()
        for target in sorted(tr.target.unique()):
            it = x.index[x.target==target]
            ie = z.index[z.target==target]
            X = x.loc[it,keys].to_numpy(float)
            Z = z.loc[ie,keys].to_numpy(float)
            y = x.loc[it,"y"].to_numpy(int)
            tic = perf_counter()
            est,epoch = fit_one(name,X,y,x.loc[it,["year","next_year"]])
            train_time += perf_counter()-tic
            tic = perf_counter()
            pred[ie] = est.predict_proba(Z)[:,1]
            predict_time += perf_counter()-tic
            if save:
                models[target] = (est,keys.copy())
            if epoch is not None:
                epochs[target] = int(epoch)
            if name=="Classifier chain":
                key = "chain_"+target
                for frame,idx,values in [(x,it,y),(z,ie,pred[ie])]:
                    previous = pd.Series(values,index=pd.MultiIndex.from_frame(frame.loc[idx,["site_id","year"]]))
                    frame[key] = previous.reindex(pd.MultiIndex.from_frame(frame[["site_id","year"]]),fill_value=0.).to_numpy()
                keys = keys+[key]
    assert np.isfinite(pred).all() and (pred>=0).all() and (pred<=1).all()
    if save:
        joblib.dump(dict(name=name,variant=variant,models=models,threshold=tr.y.mean()),
                    R/("DTNP.joblib" if variant=="A+B+C" else "backbone.joblib"),compress=3)
    return pred,train_time,predict_time,epochs


def selection():
    # Fixed rule. No test file is opened here. Analytical scoring rules are references.
    val = pd.read_csv(T/"validation.csv")
    candidates = val[~val.model.isin(REF)].copy()
    if not set(CLASSIC)<=set(val.model):
        raise RuntimeError("Run classical validation first")
    candidates["worst_half_AP"] = candidates[["early_AP","late_AP"]].min(axis=1)
    candidates["seconds"] = candidates.train_s + candidates.predict_s
    close = candidates[candidates.macro_AP>=candidates.macro_AP.max()-.002]
    calibrated = close[close.Brier<=close.Brier.min()+.0005]
    stable = calibrated[calibrated.worst_half_AP>=calibrated.worst_half_AP.max()-.002]
    win = stable.sort_values(["seconds","model"]).iloc[0].model
    reps = list(dict.fromkeys([win,"Logistic","XGBoost","CatBoost"]))[:3]
    decision = dict(backbone=win,representatives=reps,models=val.model.tolist(),
                    near_AP=close.model.tolist(),near_Brier=calibrated.model.tolist(),
                    near_stability=stable.model.tolist(),
                    rule="Macro AP within 0.002 of best, then Brier within 0.0005 of minimum, then weaker half AP within 0.002 of best, then lowest combined time",
                    validation="2010-2013",evaluation="2017-2023",seed=42)
    (R/"selection.json").write_text(json.dumps(decision,indent=2))
    print(decision,flush=True)
    return decision


def run(stage,names=None,fresh=False):
    test = stage=="test"
    if test:
        decision=json.loads((R/"selection.json").read_text())
        names=decision["models"]
        primary=decision["backbone"]
    tr,te,cols=cohort(stage)
    work=[(name,"A") for name in names]
    if test:
        work += [(primary,v) for v in MODS if v!="A"]
        work += [(m,"A+B+C") for m in decision["representatives"] if m!=primary]
    scores_path = T/f"{stage}.csv"
    prob_path = R/f"{stage}_probabilities.csv"
    details_path = T/f"{stage}_targets.csv"
    pred = te[META].copy()
    summaries,details = [],[]
    if scores_path.exists() and not fresh:
        summaries = pd.read_csv(scores_path).to_dict("records")
        saved = pd.read_csv(prob_path)
        assert saved[META].equals(pred)
        pred = saved
        details = [pd.read_csv(details_path)]
    for name,v in work:
        label = name if v=="A" else name+" | "+v
        if label in {r["label"] for r in summaries}:
            continue
        print("Fitting",stage,label,flush=True)
        p,fit_s,pred_s,epochs = predict(name,v,tr,te,cols,save=test and name==primary and v in ["A","A+B+C"])
        threshold = tr.y.mean()
        summary,per = score(te,p,threshold)
        summary.update(label=label,model=name,variant=v,train_s=fit_s,predict_s=pred_s,
                       epochs=json.dumps(epochs))
        if not test:
            for tag,mask in [("early",te.year<=2011),("late",te.year>=2012)]:
                summary[tag+"_AP"],summary[tag+"_k"]=half_ap(te,p,mask)
        print(label," ".join(f"{k}={summary[k]:.5f}" for k in SCORES+["train_s","predict_s"]),flush=True)
        pred[label] = p
        details.append(per.assign(label=label))
        summaries.append(summary)
        pred.to_csv(prob_path,index=False)
        pd.concat(details).to_csv(details_path,index=False)
        pd.DataFrame(summaries).to_csv(scores_path,index=False)
