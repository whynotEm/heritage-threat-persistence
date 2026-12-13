"""Post-selection interpretation, paired intervals and paper plots. No refitting."""
import json
import joblib
import numpy as np
import pandas as pd
import shap
from .benchmark import cohort,R,T,B,C
from .bench_stats import summarize
from .bench_plots import rank,curves,ablation,explain,influence


def attribution(data,dec):
    obj=joblib.load(R/"DTNP.joblib")
    assert obj["name"]==dec["backbone"] and obj["variant"]=="A+B+C"
    _,te,_=cohort("test")
    assert data[["site_id","year","target"]].equals(te[["site_id","year","target"]])
    rows=[]
    for target,(model,cols) in obj["models"].items():
        block=te[te.target==target]
        X=block[cols].to_numpy(float)
        p=model.predict_proba(X)[:,1]
        assert np.allclose(p,data.loc[block.index,dec["backbone"]+" | A+B+C"])
        e=shap.TreeExplainer(model,feature_perturbation="tree_path_dependent")
        values=e.shap_values(X)
        if values.ndim==3:
            values=values[:,:,1]
            assert np.allclose(values.sum(axis=1)+e.expected_value[1],p,atol=1e-6)
        for k,v in zip(cols,np.abs(values).mean(axis=0)):
            rows.append(dict(target=target,feature=k,module="B" if k in B else "C" if k in C else "A",
                             importance=v))
    out=pd.DataFrame(rows)
    out.to_csv(T/"shap_by_target.csv",index=False)
    mean=out.groupby(["feature","module"],as_index=False).importance.mean().sort_values("importance",ascending=False)
    mean.to_csv(T/"shap.csv",index=False)
    return mean


def report():
    dec=json.loads((R/"selection.json").read_text())
    table,at,delta,data=summarize(dec)
    rank(table,dec["backbone"])
    curves(data,table,dec["backbone"])
    ablation(table,delta,dec)
    imp=attribution(data,dec)
    explain(imp,at,"Mean absolute SHAP value (probability)")
    influence(dec["backbone"])
    print(imp.head(12).to_string(index=False))
