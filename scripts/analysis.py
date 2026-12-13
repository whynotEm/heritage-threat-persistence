"""Site-year networks, conditional transitions and a forward temporal test."""
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .sources import F, NAMES

SEED, START, HORIZON = 42, 2017, 3
HOLDOUT = "Europe and North America"
PERIODS = [(1979, 1999), (2000, 2009), (2010, 2019), (2020, 2029)]
NEXT = ["next_" + f for f in F]


def make_panel(reports, sites):
    years = reports.groupby(["site_id", "year"], sort=True)
    df = years[F].max()
    df["report_ids"] = years.report_id.agg(lambda x: "|".join(map(str,sorted(set(x)))))
    df["n_reports"] = years.size()
    df = df.reset_index().merge(sites, on="site_id", validate="m:1").sort_values(["site_id", "year"])
    if (df.year < df.inscribed).any() or df.duplicated(["site_id", "year"]).any():
        raise ValueError("Check property linkage and report dates.")
    df["labelled"] = df[F].sum(axis=1).gt(0)
    df[F] = df[F].where(df.labelled, np.nan, axis=0)
    df["n_factors"] = df[F].sum(axis=1, min_count=1)
    by = df.groupby("site_id")
    # Identify the immediate successor BEFORE removing records with unavailable labels.
    df["next_year"] = by.year.shift(-1)
    df["gap"] = df.next_year - df.year
    df["prior_labelled"] = by.labelled.cumsum().astype(int) - df.labelled.astype(int)
    df["since_prior"] = by.year.diff().fillna(0)
    prior = df[F].fillna(0).groupby(df.site_id).cumsum() - df[F].fillna(0)
    df[["prior_" + f for f in F]] = prior.to_numpy()
    df[NEXT] = by[F].shift(-1).to_numpy()
    df["eligible"] = df.labelled & df.gap.between(1, HORIZON) & df[NEXT].notna().all(axis=1)
    df["split"] = np.select(
        [~df.eligible, df.year + HORIZON < START, (df.year >= START) & (df.year + HORIZON <= df.year.max())],
        ["unobserved_or_unlabelled", "train", "test"], default="boundary")
    df.to_csv("data/site_year.csv", index=False)
    pairs = df.loc[df.eligible].copy()
    pairs["any_addition"] = (pairs[NEXT].to_numpy() > pairs[F].to_numpy()).any(axis=1)
    pairs["unchanged"] = (pairs[NEXT].to_numpy() == pairs[F].to_numpy()).all(axis=1)
    pairs[["site_id", "year", "next_year", "split", "any_addition", "unchanged"]].to_csv("results/splits.csv", index=False)
    pairs.groupby(["split","gap"]).agg(pairs=("year","size"),sites=("site_id","nunique"),
        new=("any_addition","sum"),same=("unchanged","sum")).to_csv("tables/report_intervals.csv")
    counts = dict(linked_reports=len(reports), sites=df.site_id.nunique(), site_years=len(df),
                  labelled=int(df.labelled.sum()), repeated=int((by.size() > 1).sum()),
                  followup=int(df.gap.between(1, HORIZON).sum()), eligible=len(pairs),
                  pair_sites=pairs.site_id.nunique(), any_addition=int(pairs.any_addition.sum()),
                  train=int((pairs.split == "train").sum()), test=int((pairs.split == "test").sum()),
                  first_year=int(df.year.min()), last_year=int(df.year.max()))
    print(counts, flush=True)
    pd.Series(counts, name="n").to_csv("tables/cohort.csv", index_label="measure")
    return df, pairs, counts


def divide(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den > 0)


def network(x):
    joint = x.T @ x
    a = x.sum(axis=0).astype(float)
    union = a[:, None] + a - joint
    jac = divide(joint, union)
    var = a * (len(x) - a)
    phi = divide(len(x) * joint - np.outer(a, a), np.sqrt(np.outer(var, var)))
    np.fill_diagonal(jac, np.nan)
    np.fill_diagonal(phi, np.nan)
    return joint, jac, phi


def transitions(pairs):
    x, y = pairs[F].to_numpy(float), pairs[NEXT].to_numpy(float)
    den = x.T @ (1 - x)
    num = x.T @ ((1 - x) * y)
    return num, den, (1 - x).sum(axis=0), ((1 - x) * y).sum(axis=0)


def describe(panel, pairs):
    a = panel[panel.labelled].copy()
    a["multiple"] = a.n_factors.ge(2)
    a["pattern"] = a[F].apply(lambda row: "|".join(row.index[row.eq(1)]), axis=1)
    a.pattern.value_counts().rename("site_years").to_csv("tables/combinations.csv")
    # A matched-property check separates compositional change from change within sites.
    overlap=pairs[pairs.split.isin(["train","test"])].groupby(
        ["site_id","split"])[["any_addition","unchanged"]].mean().unstack().dropna()
    rng=np.random.default_rng(SEED)
    stats=[]
    for k in ("any_addition","unchanged"):
        diff=(overlap[k].test-overlap[k].train).to_numpy()
        ci=np.quantile(rng.choice(diff,(500,len(diff))).mean(axis=1),[.025,.975])
        stats.append(dict(outcome=k,sites=len(diff),development=overlap[k].train.mean(),
                          temporal_test=overlap[k].test.mean(),change=diff.mean(),low=ci[0],high=ci[1]))
    pd.DataFrame(stats).to_csv("tables/paired_periods.csv",index=False)
    for k in ("year", "region", "country"):
        d = a if k != "country" else a.assign(country=a.country.str.split("|", regex=False)).explode("country")
        t = d.groupby(k)
        t.agg(sites=("site_id","nunique"), labelled=("site_id","size"), mean_factors=("n_factors","mean"),
              multiple=("multiple","sum")).join(t[F].sum()).to_csv(f"tables/by_{k}.csv")
    nets = {}
    central = []
    periods = []
    for key, block in [("all", a)] + [(f"{l}-{min(r,int(a.year.max()))}", a[a.year.between(l,r)])
                                     for l,r in PERIODS if l <= a.year.max()]:
        if block.empty:
            continue
        joint, jac, phi = network(block[F].to_numpy(float))
        nets[key] = jac
        periods.append(dict(period=key, labelled=len(block), sites=block.site_id.nunique(),
                            multiple=block.multiple.sum(), mean_factors=block.n_factors.mean(),
                            mean_jaccard=np.nanmean(jac), mean_phi=np.nanmean(phi),
                            development_management_jaccard=jac[0,-1], development_management_phi=phi[0,-1]))
        strength = np.nansum(jac, axis=1)
        strength[np.diag(joint) == 0] = np.nan
        central.append(pd.DataFrame(dict(period=key, factor=F, label=NAMES, denominator=len(block),
                                         recorded=np.diag(joint), fraction=np.diag(joint)/len(block),
                                         sites=block.groupby("site_id")[F].max().sum().values,
                                         strength=strength)))
        for label, m in [("joint",joint), ("jaccard",jac), ("phi",phi)]:
            pd.DataFrame(m, index=F, columns=F).to_csv(f"results/{label}_{key}.csv", index_label="source")
    pd.concat(central).to_csv("tables/factors.csv", index=False)
    pd.DataFrame(periods).to_csv("tables/network_periods.csv",index=False)
    num, den, n, pos = transitions(pairs)
    # Compare against report pairs without the source and still at risk for the target.
    prob, ref = divide(num,den), divide(pos-num,n-den)
    for mat in (prob, ref):
        np.fill_diagonal(mat, np.nan)
    pd.DataFrame(dict(source=np.repeat(F,len(F)), target=np.tile(F,len(F)), exposed=den.ravel(),
                      additions=num.ravel(), unexposed=(n-den).ravel(), other_additions=(pos-num).ravel(),
                      probability=prob.ravel(), reference=ref.ravel(), difference=(prob-ref).ravel())
                 ).query("source!=target").to_csv("tables/transitions.csv", index=False)
    return nets, prob, den


NET = ["mean_jaccard", "max_jaccard", "mean_transition_excess", "max_transition_excess"]
METRICS = ["AUROC","AP","F1","Brier"]


def examples(panel,pairs,holdout=None):
    """Each absent target is one prediction opportunity. No later report used as input."""
    data = []
    labelled = panel.loc[panel.labelled]
    history = pairs
    requested = pairs[pairs.split.isin(["train","test"])]
    if holdout is not None:
        labelled = labelled[labelled.region.ne(holdout)]
        history = pairs[pairs.region.ne(holdout)]
        requested = requested[requested.split.eq("test") == requested.region.eq(holdout)]
    for year, block in requested.groupby("year"):
        hist = labelled.loc[labelled.year < year,F].to_numpy(float)
        jac = np.nan_to_num(network(hist)[1])
        past = history[history.next_year < year]
        num,den,n,pos = transitions(past)
        freq = (pos+1)/(n+20)
        # Shrink sparse conditional rates towards the matching historical target rate.
        excess = (num - den*freq)/(den+20)
        for r in block.itertuples():
            active = np.array([getattr(r,f) for f in F],dtype=bool)
            for j in np.flatnonzero(~active):
                a,b = jac[active,j],excess[active,j]
                prior = getattr(r,"prior_"+F[j])
                data.append(dict(site_id=r.site_id, year=year, next_year=r.next_year, split=r.split,
                                 target=F[j], y=int(getattr(r,NEXT[j])), region=r.region,
                                 age=year-r.inscribed, since_prior=r.since_prior, n_current=int(active.sum()),
                                 prior_count=r.prior_labelled, ever_target=int(prior>0),
                                 prior_share=prior/max(1,r.prior_labelled), base_rate=freq[j],
                                 **dict(zip(F,active.astype(int))),
                                 mean_jaccard=a.mean(), max_jaccard=a.max(),
                                 mean_transition_excess=b.mean(), max_transition_excess=b.max()))
    return pd.DataFrame(data)


def metrics(y,p,threshold):
    return np.array([roc_auc_score(y,p), average_precision_score(y,p),
                     f1_score(y,p>=threshold,zero_division=0),brier_score_loss(y,p)])


def evaluate(panel,pairs,holdout=None):
    d=examples(panel,pairs,holdout)
    prefix="geographic_" if holdout else ""
    if d.empty:
        print("No eligible pairs in the temporal windows.")
        return None,None,None
    counts=d.groupby(["split","target"]).y.agg(["size","sum"])
    counts.to_csv(f"tables/{prefix}target_support.csv")
    if "train" not in set(d.split):
        return None,None,None
    sup=counts.loc["train"]
    keep=sup.index[(sup["sum"]>=10)&(sup["size"]-sup["sum"]>=10)]
    d=d[d.target.isin(keep)].reset_index(drop=True)
    train=d[d.split=="train"].copy()
    test=d[d.split=="test"].copy()
    print("Prediction opportunities",len(train),len(test), "targets",list(keep),flush=True)
    if train.y.nunique()!=2 or test.y.nunique()!=2:
        print("Insufficient supported categories or events. No classifier performance estimated.")
        return None,None,None
    if train.next_year.max()>=test.year.min():
        raise ValueError("Training labels must precede all test anchors.")
    if not holdout:
        d.to_csv("data/prediction_features.csv",index=False)
    # One common decision threshold fixed from the development prevalence.
    threshold=train.y.mean()
    meta=["year","age","since_prior","n_current","prior_count","ever_target","prior_share","base_rate"]+F
    def frame(df):
        return pd.get_dummies(df[meta+NET+["region","target"]],dtype=float)
    tr=frame(train)
    te=frame(test).reindex(columns=tr.columns,fill_value=0)
    test["M0"]=test.base_rate
    coefs=[]
    for name in ("M1","M2"):
        cols=[col for col in tr if name=="M2" or col not in NET]
        model=make_pipeline(StandardScaler(), LogisticRegression(C=0.1,max_iter=800,random_state=SEED))
        model.fit(tr[cols],train.y)
        test[name]=model.predict_proba(te[cols])[:,1]
        if not holdout:
            dump(dict(model=model,columns=cols,threshold=threshold,targets=list(keep)),f"results/{name}.joblib")
        coefs.append(pd.DataFrame(dict(model=name,feature=cols,standardized_log_odds=model[-1].coef_[0])))
    coefs=pd.concat(coefs,ignore_index=True)
    if not holdout:
        coefs.to_csv("tables/coefficients.csv",index=False)
    test[["site_id","year","next_year","target","region","y","M0","M1","M2"]].to_csv(f"results/{prefix}predictions.csv",index=False)
    scores=pd.DataFrame({m:metrics(test.y,test[m],threshold) for m in ["M0","M1","M2"]},index=METRICS).T
    scores["threshold"]=threshold
    scores["test_positive_fraction"]=test.y.mean()
    scores["mean_prediction"] = test[["M0","M1","M2"]].mean()
    scores["train_sites"],scores["train_n"],scores["train_events"]=train.site_id.nunique(),len(train),int(train.y.sum())
    scores["test_sites"],scores["test_n"],scores["test_events"]=test.site_id.nunique(),len(test),int(test.y.sum())
    scores.to_csv(f"tables/{prefix}performance.csv",index_label="model")
    print(scores.to_string(),flush=True)
    if holdout:
        return scores,test,coefs
    # One category per report as a hypothetical monitoring budget, evaluated retrospectively.
    top=[]
    for m in ["M0","M1","M2"]:
        first=test.sort_values([m,"target"],ascending=[False,True]).drop_duplicates(["site_id","year"])
        hit=int(first.y.sum())
        positive=int(test.groupby(["site_id","year"]).y.max().sum())
        top.append(dict(model=m,reports=len(first),positive_reports=positive,hits=hit,
                        precision=hit/len(first),recall_of_positive_reports=hit/positive))
    pd.DataFrame(top).to_csv("tables/monitoring.csv",index=False)
    # Paired property bootstrap keeps all years and target rows together. No refitting.
    rng=np.random.default_rng(SEED)
    groups=list(test.groupby("site_id").indices.values())
    arr=test[["y","M1","M2"]].to_numpy(float)
    samples=[]
    for _ in range(500):
        idx=np.concatenate([groups[k] for k in rng.integers(len(groups),size=len(groups))])
        y,p1,p2=arr[idx].T
        if y.min()!=y.max():
            samples.append(metrics(y,p2,threshold)-metrics(y,p1,threshold))
    ci=np.quantile(samples,[.025,.975],axis=0)
    delta=pd.DataFrame(dict(metric=METRICS,difference=(scores.loc["M2"]-scores.loc["M1"])[METRICS].values,
                            low=ci[0],high=ci[1],resamples=len(samples)))
    delta.to_csv("tables/increment.csv",index=False)
    print(delta.to_string(index=False),flush=True)
    return scores,test,coefs
