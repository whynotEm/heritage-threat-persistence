"""Archive existing study inputs and additive explanations on the original CPU setup.
Run from the study root. Does not fit models or change original tables.
"""
from pathlib import Path
import sys, os, json
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
from scipy.stats import norm

H=Path(__file__).resolve().parent
P=H.parent
A=P/"autonomous_exploration"
B=P/"benchmark"
M=P/"final_manuscript_experiments"
D=H/"figure_source_data"
U=H/"data/unesco"
V=H/"data/processed"
X=D/"explainability"
sys.path[:0]=[str(P),str(A),str(M/"scripts")]
os.chdir(P)
from scripts import analysis,benchmark as bench
from scripts.sources import F,NAMES
from explain import group
import features
import heritage
heritage.DATA=P/"data"
lock=json.loads((A/"results/lock.json").read_text())
meta=["site_id","year","next_year","target","y"]
for f in [U,V,X,H/"configs",D/"associated_factors",D/"global_distribution",D/"study_design"]:
    f.mkdir(exist_ok=True,parents=True)

def save(d,f):
    d.to_csv(f,index=False)

def snapshots():
    d=pd.read_csv(P/"data/site_year.csv").sort_values(["site_id","year"]).reset_index(drop=True)
    by=d.groupby("site_id")
    d["next_id"]=by.report_ids.shift(-1).astype("Int64")
    d["third_id"]=by.report_ids.shift(-2).astype("Int64")
    d["third_year"]=by.year.shift(-2).astype("Int64")
    nxt=by.eligible.shift(-1,fill_value=False)
    d["triple"]=d.eligible&nxt
    d["pair_rule"]=np.select([~d.labelled,d.next_year.isna(),d.gap>3,~d.eligible],
                              ["missing index labels","no successor","gap >3","missing next labels"],default="included")
    cols=["site_id","year","report_ids","next_year","next_id","gap","labelled","eligible","pair_rule","split","triple"]
    save(d[cols],U/"report_link_and_eligibility.csv")
    assert d.triple.sum()==1844 and d.eligible.sum()==2265
    cols=["site_id","year","report_ids","next_year","next_id","gap","split"]+F+analysis.NEXT
    save(d.loc[d.eligible,cols],U/"pairs.csv")
    thirds=by[analysis.NEXT].shift(-1).rename(columns=lambda c:c.replace("next_","third_"))
    save(pd.concat([d[cols+["third_year","third_id"]],thirds],axis=1).loc[d.triple],U/"triples.csv")
    save(d.drop_duplicates("site_id")[["site_id","name","country","region","iso","inscribed","lon","lat"]],U/"properties.csv")
    e=pd.read_csv(B/"tables/early_support.csv").set_index("target")
    m=pd.DataFrame(dict(target=F+["F14"],short_name=NAMES+["Other (not exported)"]))
    m["observed"]=m.target.isin(F)
    m["forecast"]=m.target.isin(lock["target_codes"])
    m["rare_in_forecast"]=m.target.isin(lock["rare"])
    m["early_n"]=m.target.map(e["size"]).astype("Int64")
    m["early_events"]=m.target.map(e["sum"]).astype("Int64")
    save(m,D/"study_design/category_map.csv")
    q=pd.read_csv(P/"data/whc001.csv",keep_default_na=False)
    q=q.loc[q.category.eq("Cultural")].copy()
    q["reported"]=q.site_id.isin(d.site_id)
    q["labelled"]=q.site_id.isin(d.loc[d.labelled,"site_id"])
    q["paired"]=q.site_id.isin(d.loc[d.eligible,"site_id"])
    z=q.groupby("region").agg(listed=("site_id","size"),any_soc=("reported","sum"),labelled=("labelled","sum"),paired=("paired","sum"))
    save(z.assign(coverage=z.any_soc/z.listed).reset_index(),D/"global_distribution/current_list_coverage.csv")
    save(d.groupby("year").agg(reports=("site_id","size"),labelled=("labelled","sum"),recorded=("n_factors","sum")).join(
        d.groupby("year")[F].sum(min_count=1)).reset_index(),D/"global_distribution/annual_records.csv")
    geo=analysis.examples(d,d[d.eligible],analysis.HOLDOUT)
    c=geo.loc[geo.split.eq("train")].groupby("target").y.agg(["size","sum"])
    save(geo[geo.target.isin(c.index[(c["sum"]>=10)&(c["size"]-c["sum"]>=10)])],V/"geographic_inputs.csv.gz")
    rr=pd.read_csv(M/"associated_factors/associated_factors_results.csv")
    rr["p_two_sided_wald"]=2*norm.sf(abs(rr.log_OR/rr.cluster_se))
    save(rr,D/"associated_factors/clustered_wald.csv")
    print("Pairs and triples",d.eligible.sum(),d.triple.sum())

def models():
    import shap
    order={}
    for name in ("M1","M2"):
        original=joblib.load(P/f"results/{name}.joblib")
        order[name]=original["columns"]
    # Redirect the support-table writes performed by cohort() to the archive.
    bench.T=H/"configs"
    for stage in ["validation","test"]:
        tr,te,cols=bench.cohort(stage)
        for part,frame in [("fit",tr),("eval",te)]:
            save(frame,V/f"benchmark_{stage}_{part}.csv.gz")
    order["benchmark_base"]=cols
    order["variants"]=bench.MODS
    old=pd.read_csv(B/"results/test_probabilities.csv")
    assert old[meta].equals(te[meta])
    allgroups=[]
    for file in ("backbone","DTNP"):
        obj=joblib.load(B/f"results/{file}.joblib")
        results=[]
        order[file]={}
        for target,(model,cols) in obj["models"].items():
            order[file][target]=cols
            if file!="DTNP": continue
            block=te[te.target==target]
            x=block[cols].to_numpy(float)
            e=shap.TreeExplainer(model,feature_perturbation="tree_path_dependent")
            values=e.shap_values(x)[:,:,1]
            yhat=old.loc[block.index,obj["name"]+" | A+B+C"]
            assert np.allclose(values.sum(axis=1)+e.expected_value[1],yhat,atol=1e-6)
            a=block[meta].assign(base=e.expected_value[1],p=yhat)
            results.append(pd.concat([a,pd.DataFrame(values,index=a.index,columns=["phi__"+v for v in cols])],axis=1))
        if results:
            save(pd.concat(results).sort_index(),X/"DTNP_A_SHAP.csv.gz")
            allgroups.extend([("DTNP","A",k,group(k),"probability") for k in cols])
    q=joblib.load(A/"results/final_models.joblib")
    for t,obj in q.items():
        fit=obj["estimator"]
        cols=obj["features"]
        order["locked_"+t]=cols
        x=pd.read_csv(A/f"results/inputs_{t}.csv")
        pred=pd.read_csv(A/f"results/predictions_{t}.csv")
        base=fit[-1].intercept_[0]+obj["shift"]
        values=fit[0].transform(x[cols])*fit[-1].coef_[0]
        yhat=pred[lock["selected"]]
        assert pred[meta].equals(x[meta]) and np.allclose(expit(base+values.sum(axis=1)),yhat,atol=1e-9,rtol=0.)
        save(pd.concat([x[meta].assign(base=base,p=yhat),pd.DataFrame(values,columns=["phi__"+v for v in cols])],axis=1),X/f"locked_{t}_SHAP.csv.gz")
        allgroups.extend([(lock["selected"],t,k,group(k),"log odds") for k in cols])
    save(pd.DataFrame(allgroups,columns=["model","task","feature","group","unit"]),X/"feature_groups.csv")
    (H/"configs/feature_order.json").write_text(json.dumps(order,indent=2))
    print("All saved SHAP sums checked")

def designs():
    d=features.examples(2023)
    for t in "ABC":
        tr,ev=features.build(d,2017,2023,t)
        pred=pd.read_csv(A/f"results/predictions_{t}.csv")
        assert ev[meta].equals(pred[meta])
        save(tr,V/f"locked_fit_{t}.csv.gz")
        if t=="A":save(ev,V/"all_variants_eval_A.csv.gz")
    dev=pd.read_csv(A/"results/development_predictions.csv")
    for origin in lock["folds"]:
        tr,ev=features.build(d,origin,origin+2,"A")
        assert ev[meta].equals(dev[dev.origin==origin][meta].reset_index(drop=True))
        save(pd.concat([tr.assign(role="fit"),ev.assign(role="eval")]),V/f"rolling_{origin}.csv.gz")
    print("Development origins",lock["folds"],"test labels aligned")

if __name__=="__main__":
    snapshots()
    models()
    designs()
