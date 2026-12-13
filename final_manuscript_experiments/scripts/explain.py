from common import *
import joblib
from scipy.special import expit
from sklearn.metrics import average_precision_score

def group(k):
    if k.startswith("target_"):return "Target identity"
    if k.startswith("region_"):return "Region"
    if k in ["rate","base_rate"]:return "Category rate"
    if k in codes or k in ["current","n_current"]:return "Current list"
    if k in ["current_run","previous_hit","combo_run","last_turnover","new_last_time"]:return "Continuity / change"
    if k in ["log_years_last"]:return "Recency"
    if k in ["since_prior","prior_count","reports5","previous_observed"]: return "Reporting history"
    if k in ["age","year"]:return "Calendar / age"
    if k.startswith("static_"):return "Co-occurrence"
    if k.startswith(("shrink_","mean_transition","max_transition")):return "Transitions"
    return "Target history"

def linear():
    glob=[];categories=[];groups=[]
    models=joblib.load(A/"results/final_models.joblib")
    for task,obj in models.items():
        data=read(A/f"results/inputs_{task}.csv")
        pred=read(A/f"results/predictions_{task}.csv")
        assert data[key+["next_year","y"]].equals(pred[key+["next_year","y"]])
        cols=obj["features"];fit=obj["estimator"]
        beta=fit[-1].coef_[0]
        # Independent-background linear SHAP in log odds. The fitted scaler supplies training means.
        phi=pd.DataFrame(fit[0].transform(data[cols])*beta,columns=cols)
        lp=fit[-1].intercept_[0]+obj["shift"]+phi.sum(axis=1)
        assert np.allclose(expit(lp),pred[sel],atol=1e-9,rtol=0.)
        by=phi.T.groupby(group).sum().T
        identity=by["Target identity"]
        # Within-category centring removes constant offsets e.g. the target code.
        for j,k in enumerate(cols):
            glob.append(dict(model=sel,task=task,feature=k,group=group(k),mean_abs_SHAP=phi[k].abs().mean(),
                  unit="log odds",coefficient_SD=beta[j],n=len(data)))
        for k in by:
            groups.append(dict(model=sel,task=task,group=k,unit="log odds",mean_abs_sum=by[k].abs().mean(),
                sum_mean_abs=phi[[c for c in cols if group(c)==k]].abs().mean().sum(),
                within_target=(by[k]-by.groupby(data.target)[k].transform("mean")).abs().mean()))
        for target,sub in data.groupby("target"):
            i=sub.index
            for k in cols:
                s=phi.loc[i,k]
                categories.append(dict(model=sel,task=task,target=target,group=group(k),feature=k,n=len(i),events=sub.y.sum(),
                   mean_abs_SHAP=s.abs().mean(),mean_SHAP=s.mean(),within_target=(s-s.mean()).abs().mean(),unit="log odds"))
        print(task,by.abs().mean().sort_values(ascending=False).head(5).round(3).to_dict())
        if task=="A":
            a=data.copy();a["p"]=pred[sel];a["logit"]=lp
            # Distinct effects on ordering inside a report, on the linear predictor scale.
            centered=by-by.groupby([a.site_id,a.year]).transform("mean")
            a["target_offset"]=identity
            a["target_history"]=by["Target history"]
            a["network"]=by["Transitions"]
            save(pd.concat([a[key+["y","p"]],centered],axis=1),X/"within_report_contributions.csv")
            save(pd.DataFrame(dict(group=by.columns,mean_abs_centered=centered.abs().mean().to_numpy())),X/"ranking_groups.csv")
            w=phi.abs().mean().drop([k for k in cols if k.startswith("target_")]).nlargest(7).index
            save(pd.concat([pd.DataFrame(dict(feature=k,value=a[k],SHAP=phi[k],target=a.target)) for k in w]),
                 F/"Fig5_linear_effects.csv")
            save(by.groupby(a.target).agg(lambda s:(s-s.mean()).abs().mean()).reset_index(),X/"within_category_groups.csv")
    tree=read(B/"tables/shap_by_target.csv")
    available=read(A/"tables/per_target.csv").query('task=="A" and model==@DT').set_index("target")
    for r in tree.itertuples():
        row=available.loc[r.target]
        categories.append(dict(model=DT,task="A",target=r.target,group=group(r.feature),feature=r.feature,n=row.n,
                    events=row.events,mean_abs_SHAP=r.importance,unit="probability"))
    for r in read(B/"tables/shap.csv").itertuples():
        glob.append(dict(model=DT,task="A",feature=r.feature,group=group(r.feature),mean_abs_SHAP=r.importance,
                       unit="probability",n=len(a)))
    g=pd.DataFrame(glob)
    for k,sub in g[g.model==DT].groupby("group"):
        groups.append(dict(model=DT,task="A",group=k,unit="probability",sum_mean_abs=sub.mean_abs_SHAP.sum()))
    g["rank"]=g.groupby(["task","model"]).mean_abs_SHAP.rank(method="min",ascending=False)
    save(g.sort_values(["model","task","rank"]),X/"global_feature_importance.csv")
    save(pd.DataFrame(groups),X/"feature_group_importance.csv")
    save(pd.DataFrame(categories),X/"category_specific_explanations.csv")
    return a

def directions(a):
    prev=panel()
    prev["previous_size"]=prev.groupby("site_id").n_factors.shift(1)
    a=a.merge(prev[["site_id","year","previous_size"]],on=["site_id","year"],validate="m:1")
    a["previous_hits"]=np.rint(np.expm1(a.log_prior_hits))
    a["since_hit"]=np.rint(np.expm1(a.log_years_last)).where(a.ever_target.eq(1))
    a["since_prior"]=a.since_prior.where(a.since_prior.gt(0))
    a["prior_share"]=a.prior_share.where(a.prior_count.gt(0))
    limits={"previous_hits":[0,1,2,4],"prior_share":[0,.1,.25,.5],"since_hit":[2,3,5,10],
      "n_current":[1,2,3,4],"previous_size":[1,2,3,4],"since_prior":[1,2,3,5],"prior_count":[0,2,5,10]}
    tables=[];inter=[]
    for col in list(limits)+["shrink_avg"]:
        x=a[col]
        bins=pd.cut(x,[-np.inf]+limits[col]+[np.inf]) if col in limits else pd.qcut(x,5,duplicates="drop")
        a["bin"]=bins
        for target,b in [("All",a)]+list(a.groupby("target")):
            for j,(k,g) in enumerate(b.groupby("bin",observed=False)):
                if not len(g):continue
                tables.append(dict(feature=col,target=target,bin=j,interval=str(k),min=g[col].min(),max=g[col].max(),
                   n=len(g),sites=g.site_id.nunique(),events=g.y.sum(),observed=g.y.mean(),predicted=g.p.mean()))
    for factors in [["ever_target","since_prior"],["n_current","shrink_avg"]]:
        u,v=factors
        first=a[u] if u=="ever_target" else a[u].ge(3).astype(int)
        second=np.where(a[v].isna(),np.nan,(a[v]> (1 if v=="since_prior" else a[v].median())).astype(int))
        for (m,n),b in a.groupby([first,second]):
            inter.append(dict(factor1=u,group1=m,factor2=v,group2=n,cut2=1 if v=="since_prior" else a[v].median(),
                     n=len(b),sites=b.site_id.nunique(),events=b.y.sum(),observed=b.y.mean(),forecast=b.p.mean()))
    save(pd.DataFrame(tables),X/"observed_support.csv")
    save(pd.DataFrame(inter),X/"interactions.csv")

def monitor(a):
    pred=read(A/"results/predictions_A.csv")
    assert a[key].equals(pred[key])
    for m in [HF,RF,DT,FT,"XGBoost","TabM","TabICLv2",shared]:
        a[m]=pred[m]
    keys=["site_id","year"]
    a["rare"]=a.target.isin(rare)
    groups=a.groupby(keys)
    rank=a.sort_values(["p","target"],ascending=[False,True]).groupby(keys).cumcount().reindex(a.index)+1
    a["rank"]=rank
    cnt=read(B/"tables/test_support.csv").query("period=='fit'").set_index("target")
    rows=[];headers=[]
    for k in [1,2,3,5]:
        base=rank<=k
        # A single illustrative rule, fixed for k=3 and 5, with no tuning on observed outcomes.
        picks={sel:base}
        if k in [3,5]:
            top_rare=rank.where(a.rare).groupby([a.site_id,a.year]).transform("min")
            swap=top_rare>k
            picks["One rare slot"]=(base&~(swap&(rank==k))) | (swap&(rank==top_rare))
        for m in [HF,RF,DT,FT,shared,"XGBoost","TabM","TabICLv2"]:
            pos=a.sort_values([m,"target"],ascending=[False,True]).groupby(keys).cumcount().reindex(a.index)
            picks[m]=pos<k
        for name,pick in picks.items():
            assert pick.sum()==base.sum()
            hit=pick&a.y.eq(1)
            headers.append(dict(model=name,k=k,reviewed=pick.sum(),hits=hit.sum(),rare_hits=(hit&a.rare).sum(),
                  reports=a[hit].groupby(keys).ngroups,reallocated=(pick&~base).sum() if name=="One rare slot" else np.nan))
            for f,g in a.groupby("target"):
                i=g.index
                rows.append(dict(model=name,k=k,target=f,rare=f in rare,fit_events=cnt.loc[f,"sum"],
                 eligible=len(g),events=g.y.sum(),reviewed=pick[i].sum(),hits=hit[i].sum(),recall=hit[i].sum()/g.y.sum(),
                 selection=pick[i].mean(),mean_probability=g.p.mean() if name in [sel,"One rare slot"] else g[name].mean(),
                 original_rank=g["rank"].mean() if name in [sel,"One rare slot"] else np.nan,
                 category_offset=g.target_offset.mean() if name in [sel,"One rare slot"] else np.nan))
    h=pd.DataFrame(headers)
    old=read(A/"monitoring_utility_results.csv")
    v=h[h.model!="One rare slot"].merge(old,on=["model","k"],validate="1:1")
    assert len(v)==len(h[h.model!="One rare slot"]) and (v.hits_x==v.hits_y).all() and (v.reviewed_x==v.reviewed_y).all()
    save(pd.DataFrame(rows),X/"monitoring_factor_analysis.csv")
    save(h,X/"coverage_rule.csv")
    print(h[h.model.isin([sel,"One rare slot"])].to_string(index=False))
    corr=[]
    for f,b in [("All",a)]+list(a.groupby("target")):
        for j in ["shrink_avg","shrink_peak"]:
            for k in ["rate","prior_share","previous_hit","n_current","prior_count",shared]:
                corr.append(dict(target=f,feature=j,compared=k,n=len(b),spearman=b[j].corr(b[k],method="spearman") if b[k].nunique()>1 else np.nan))
    save(pd.DataFrame(corr),X/"network_overlap.csv")
    print("ranking",read(X/"ranking_groups.csv").round(4).to_string(index=False))
    print("network overlap",pd.DataFrame(corr).head(6).spearman.round(4).to_list())
def run():
    a=linear()
    directions(a)
    monitor(a)
if __name__=="__main__":run()
