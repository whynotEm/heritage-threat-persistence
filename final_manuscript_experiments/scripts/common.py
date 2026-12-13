from pathlib import Path
import numpy as np
import pandas as pd
import os,sys,json
if not sys.platform.startswith("linux") or "microsoft" in os.uname().release.lower():
    raise SystemExit("Use the existing remote Linux project.")
D=Path(__file__).resolve().parents[1]
P=D.parent;A=P/"autonomous_exploration";B=P/"benchmark"
E=D/"external_validation";X=D/"explainability";C=D/"associated_factors"
M=D/"tables/main";T=D/"tables/supplementary";F=D/"figure_source_data"
G=D/"figures/main";S=D/"figures/supplementary";R=D/"reports"
for folder in [E,X,C,M,T,F,G,S,R]:folder.mkdir(exist_ok=True,parents=True)
sys.path.insert(0,str(P))
from scripts.sources import F as codes,NAMES
label=dict(zip(codes,NAMES))
lock=json.loads((A/"results/lock.json").read_text())
keep=lock["target_codes"];rare=lock["rare"];sel=lock["selected"]
DT="Random Forest | A+B+C";RF="Random Forest";HF="Historical frequency";FT="FT-Transformer"
shared="Shared history"
key=["site_id","year","target"]
display={DT:"DTNP",sel:"Shared + shrinkage",shared:"Shared history",HF:"Historical frequency",
 "Copy state":"Copy current state","Locked frequency":"Training frequency","Uniform random expectation":"Uniform review"}
def save(d,file):
    d.to_csv(file,index=False,na_rep="NA",float_format="%.11g")
def read(file):
    return pd.read_csv(file)
def write(file,s):
    file.write_text(s.strip()+"\n",encoding="utf-8")
def panel():
    a=read(P/"data/site_year.csv").sort_values(["site_id","year"]).reset_index(drop=True)
    a["period"]=pd.cut(a.year,[1978,1999,2009,2019,2026],labels=["1979–99","2000–09","2010–19","2020–26"]).astype(str)
    return a
def rates(y,x):
    return y/x if x else np.nan
def pretty(d):
    return d.replace({k:v for k,v in display.items() if k!=v})
