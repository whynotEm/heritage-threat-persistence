"""Portable plotting edition. Uses frozen files only."""
from pathlib import Path
import numpy as np
import pandas as pd
import os,sys,json
D=Path(__file__).resolve().parents[2]/"final_manuscript_experiments"
P=D.parent;A=P/"autonomous_exploration";B=P/"benchmark"
E=D/"external_validation";X=D/"explainability";C=D/"associated_factors"
M=D/"tables/main";T=D/"tables/supplementary";F=D/"figure_source_data"
G=D/"figures/main";S=D/"figures/supplementary";R=D/"reports"
from scripts.sources import F as codes,NAMES
label=dict(zip(codes,NAMES))
lock=json.loads((A/"results/lock.json").read_text())
keep=lock["target_codes"];rare=lock["rare"];sel=lock["selected"]
DT="Random Forest | A+B+C";RF="Random Forest";HF="Historical frequency";FT="FT-Transformer"
shared="Shared history"
key=["site_id","year","target"]
display={DT:"DTNP",sel:"Shared + shrinkage",shared:"Shared history",HF:"Historical frequency",
 "Copy state":"Copy current state","Locked frequency":"Training frequency","Uniform random expectation":"Uniform review"}
def read(file):
    return pd.read_csv(file)
def pretty(d):
    return d.replace({k:v for k,v in display.items() if k!=v})
