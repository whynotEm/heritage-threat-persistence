from common import *
from scripts.analysis import network
def prepare():
    a=panel()
    v=a[a.labelled]
    pairs=a[a.eligible]
    # Audit one common vocabulary against every coded record, including pre-2008 rows.
    tags=read(P/"data/soc_reports.csv").sort_values(["site_id","year"]).reset_index(drop=True)
    assert a[["site_id","year"]].equals(tags[["site_id","year"]])
    dic=read(P/"data/factor_dictionary.csv").set_index("label").factor
    t=tags.threats.dropna().str.split(";").explode().str.strip()
    t=t[t!=""]
    mapped=t.map(dic);assert mapped.isin(codes).all()
    z=pd.crosstab(t.index,mapped).reindex(index=a.index,columns=codes,fill_value=0)
    assert np.array_equal(z.gt(0).to_numpy(),a[codes].fillna(0).to_numpy())
    rows=[]
    for yr,b in a.groupby("year"):
        terms=t[t.index.isin(b.index)]
        rows.append(dict(year=yr,n=len(b),sites=b.site_id.nunique(),coded=b.labelled.sum(),
             blank=(~b.labelled).sum(),distinct_secondary=terms.nunique(),mapped_tokens=len(terms),unknown=0,
             pairs=b.eligible.sum(),used_as_test_outcomes=((a.split=="test")&(a.next_year==yr)).sum()))
    save(pd.DataFrame(rows),T/"coding_by_year.csv")
    raw=read(P/"tables/cohort.csv")
    test=read(A/"results/predictions_A.csv")
    metrics=dict(zip(raw.measure,raw.n))
    x=pairs[codes].to_numpy();y=pairs[["next_"+k for k in codes]].to_numpy()
    metrics.update(test_sites=test.site_id.nunique(),test_opportunities=len(test),test_additions=test.y.sum(),
        triples=(a.eligible & a.groupby("site_id").eligible.shift(-1,fill_value=False)).sum(),
        any_loss=(x>y).any(1).sum(),same_set=(x==y).all(1).sum(),blank_lists=(~a.labelled).sum(),
        targets=len(keep),observed_categories=len(codes),secondary_labels=t.nunique(),
        mapped_tokens=len(t),test_positive_reports=test.groupby(key[:2]).y.max().sum(),
        sites_in_both=len(set(pairs.loc[pairs.split=="train","site_id"])&set(test.site_id)))
    save(pd.DataFrame(list(metrics.items()),columns=["measure","value"]),M/"Table1_cohort.csv")
    s=read(A/"threat_persistence_results.csv")
    save(s[["target","name","n00","n01","n10","n11","p01","p11","eligible_10x","n101","p101_given_10","p001_given_00","absent_seen","reentries","reentry_rate"]],M/"Table2_states.csv")
    full=read(A/"final_model_comparison.csv")
    assert len(full)==31
    selected=[HF,"Logistic",RF,"XGBoost",DT,FT,"TabM","TabICLv2","Separate history",shared,"History + static",sel]
    comp=full.set_index("model").loc[selected].reset_index()
    save(pretty(comp[["model","macro_AP","micro_AP","macro_AUROC","Brier","mean_p","rare_macro_AP"]]),M/"Table3_forecasts.csv")
    adj=read(C/"associated_factors_results.csv")
    save(adj[adj.term.isin(["earlier","recent","other_count","log2_prior","period_2020–26"])],M/"Table4_associations.csv")
    save(read(E/"external_validation_results.csv"),M/"Table5_replication.csv")
    for f,src in {
        "S01_all_31":A/"final_model_comparison.csv","S02_ablation":B/"tables/ablation.csv",
        "S03_backbones":B/"tables/transfer.csv","S04_paired":B/"tables/paired_differences.csv",
        "S05_development":A/"exploration_results.csv","S06_model_selection":A/"tables/development_rank.csv",
        "S07_targets":A/"tables/per_target.csv","S08_task_comparison":A/"tables/task_comparison.csv",
        "S09_drift":A/"tables/test_periods.csv","S10_review":A/"monitoring_utility_results.csv",
        "S11_leave_out_ranks":A/"tables/single_category_ranks.csv","S12_paired_sharing":A/"tables/explanatory_contrasts.csv",
        "S13_paired_locked":A/"tables/paired_intervals.csv","S14_review_intervals":A/"tables/review_intervals.csv",
        "S15_edges":A/"tables/period_edges.csv","S16_gap":A/"tables/gap_standardization.csv",
        "S17_calibration":A/"tables/calibration.csv","S18_state_strata":A/"tables/state_strata.csv",
        "S19_history":A/"tables/recurrence_standardized.csv","S20_paired_sites":P/"tables/paired_periods.csv"
    }.items():
        save(pretty(read(src)),T/f"{f}.csv")
    # Use one current NHLE-independent WHL frame for the map. Historical reports also include delisted properties.
    wh=read(P/"data/whc001.csv").query('category=="Cultural"').copy()
    wh["coded_reports"]=wh.site_id.map(v.site_id.value_counts()).fillna(0).astype(int)
    wh["any_report"]=wh.site_id.isin(a.site_id)
    save(wh[["site_id","lon","lat","region","any_report","coded_reports"]],F/"Fig2_map.csv")
    regional=wh.assign(observed=wh.coded_reports.gt(0)).groupby("region").agg(n=("site_id","size"),with_labels=("observed","sum")).reset_index()
    regional["coverage"]=regional.with_labels/regional.n
    save(regional,F/"Fig2_regions.csv")
    save(read(P/"tables/factors.csv").query("period=='all'"),F/"Fig2_factors.csv")
    evo=read(P/"tables/network_periods.csv").iloc[1:].copy()
    st=read(A/"tables/state_strata.csv").query('group=="period" and target=="All"')
    save(evo.merge(st[["stratum","p01","p11","n01","n11"]],left_on="period",right_on="stratum"),F/"Fig2_eras.csv")
    co,j,phi=network(v[codes].to_numpy(float))
    den=x.T@(1-x);num=x.T@((1-x)*y)
    d0=(1-x).sum(0)-den;a0=((1-x)*y).sum(0)-num
    edges=[]
    for i,k in enumerate(codes):
        for l,h in enumerate(codes):
            if k==h:continue
            edges.append(dict(source=k,target=h,shared=co[i,l],jaccard=j[i,l],phi=phi[i,l],exposed=den[i,l],
               added=num[i,l],reference_n=d0[i,l],reference_events=a0[i,l],difference=rates(num[i,l],den[i,l])-rates(a0[i,l],d0[i,l])))
    save(pd.DataFrame(edges),F/"Fig3_links.csv")
    # Scope: unchanged target set; periods are never reselected.
    count=read(B/"tables/test_support.csv").query('period=="fit"').set_index("target")
    diag=read(A/"tables/per_target.csv").query('task=="A"')
    diag["fit_n"]=diag.target.map(count["size"]);diag["fit_events"]=diag.target.map(count["sum"])
    diag["fit_rate"]=diag.fit_events/diag.fit_n
    save(pretty(diag),T/"S21_development_to_test.csv")
    save(pretty(read(A/"tables/single_category_AP.csv")),F/"Fig4_influence.csv")
    save(pretty(read(X/"coverage_rule.csv")),F/"Fig6_coverage.csv")
    benefit=read(X/"monitoring_factor_analysis.csv").query('model==@sel and k==3')
    aug=diag[diag.model.isin([sel,shared,RF,DT,FT])].pivot(index="target",columns="model",values="AP").rename(columns=display)
    save(pretty(benefit.merge(aug,on="target")),F/"S3_by_category.csv")
    roll=read(A/"exploration_results.csv").query('model==@sel').sort_values("origin")
    roll["period"]=roll.origin.map(lambda x:f"{x}–{str(x+2)[2:]}")
    q=read(A/"tables/test_periods.csv").query("model==@sel").copy()
    q["period"]=q.period.str[:4]+"–"+q.period.str[-2:]
    save(pd.concat([roll,q])[["period","rows","events","prevalence","mean_p","macro_AP","micro_AP","Brier","supported"]],F/"S4_temporal.csv")
    print(metrics)
    print("WHL",len(wh),wh.lon.notna().sum(),wh.coded_reports.gt(0).sum(),regional.round(3).to_dict("records"))
if __name__=="__main__":prepare()
