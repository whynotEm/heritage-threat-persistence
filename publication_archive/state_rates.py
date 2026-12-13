"""Recalculate the four headline rates. Rows are observations, not independent people."""
from pathlib import Path
import pandas as pd
import numpy as np

P=Path(__file__).resolve().parents[1]
def rates(x,y,a,b,c):
    return [(y[x==0]).mean(),(y[x==1]).mean(),c[(a==1)&(b==0)].mean(),c[(a==0)&(b==0)].mean()]

def report():
    tab=pd.read_csv(P/"autonomous_exploration/threat_persistence_results.csv")
    f=tab.loc[tab.target!="All"].copy()
    f["add"]=f.n01/(f.n00+f.n01)
    f["persist"]=f.n11/(f.n10+f.n11)
    f["after10"]=f.n101/f.eligible_10x
    f["after00"]=f.n001/f.eligible_00x
    print(f[["target","add","persist","after10","after00"]].to_string(index=False))
    z=f.sum(numeric_only=True)
    soc=[z.n01/(z.n00+z.n01),z.n11/(z.n10+z.n11),z.n101/z.eligible_10x,z.n001/z.eligible_00x]
    local=P/"publication_archive/data/unesco"
    if (local/"pairs.csv").exists():
        pairs=pd.read_csv(local/"pairs.csv")
        triples=pd.read_csv(local/"triples.csv")
        cols=list(f.target)
        def values(d,k=""):return d[[k+col for col in cols]].values
        assert np.allclose(soc,rates(values(pairs),values(pairs,"next_"),values(triples),values(triples,"next_"),values(triples,"third_")))
        print("SOC pairs and triples agree with aggregate counts")
    E=P/"final_manuscript_experiments/external_validation"
    x=pd.read_csv(E/"registered_states.csv")[[str(y) for y in range(2016,2027)]].values
    england=rates(x[:,:-1],x[:,1:],x[:,:-2],x[:,1:-1],x[:,2:])
    assert np.allclose(england,pd.read_csv(E/"state_transitions.csv").rate)
    both=pd.DataFrame([soc,england],index=["UNESCO","Historic England"],columns=["add","persist","after10","after00"])
    print(both.to_string())
    return both
if __name__=="__main__":report()
