"""Recompose one archived figure, or one axes panel. No model or internet access."""
import os,sys,json,argparse
from pathlib import Path
HERE=Path(__file__).resolve().parent
P=HERE.parent
sys.path.insert(0,str(P))
sys.dont_write_bytecode=True
os.environ["MPLBACKEND"]="Agg"
os.environ["MPLCONFIGDIR"]=str(HERE/".plotcache")
os.environ["XDG_CACHE_HOME"]=str(HERE/".plotcache")
os.environ["TMP"]=os.environ["TEMP"]=str(HERE/".plotcache")
(HERE/".plotcache").mkdir(exist_ok=True)
import pandas as pd
import matplotlib.pyplot as plt
from plotting import output

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure",nargs="?",default="Figure7",choices=["WHL"]+
        [f"{p}{i}" for p,n in [("Fig",7),("B",5),("A",6),("Figure",7),("FigureS",4)] for i in range(1,n+1)])
    parser.add_argument("--panel",type=int,help="1-based axes creation order, excluding colour bars")
    parser.add_argument("--format",choices=["png","pdf","both"],default="both")
    parser.add_argument("--font",help="Installed family, e.g. DejaVu Sans")
    parser.add_argument("--scale",type=float,default=1)
    parser.add_argument("--dpi",type=int,default=300)
    parser.add_argument("--out",type=Path)
    opt=parser.parse_args()
    opt.out=opt.out.resolve() if opt.out else HERE/"figures"/("individual_panels" if opt.panel else "optimized")
    if opt.out in [P/"figures",P/"benchmark/figures",P/"autonomous_exploration/figures",
                   P/"final_manuscript_experiments/figures/main",P/"final_manuscript_experiments/figures/supplementary"]:
        raise SystemExit("Choose an output folder separate from the archived originals.")
    output.options=opt
    key=opt.figure
    os.chdir(P)
    read=pd.read_csv
    coords=HERE/"figure_source_data/calibration"
    if key.startswith("Figure"):
        from plotting import candidate as g
        methods=[g.first,g.second,g.third,g.fourth,g.fifth,g.sixth,g.seventh,g.supp1,g.supp2,g.supp3,g.supp4]
        methods[int(key[-1])-1+(7 if key.startswith("FigureS") else 0)]()
    elif key=="WHL":
        from plotting.map import coverage
        coverage()
    elif key.startswith("A"):
        os.chdir(P/"autonomous_exploration")
        from plotting import exploration as a
        [a.states,a.tasks,a.design,a.change,a.decisions,a.drift][int(key[-1])-1]()
    elif key.startswith("B"):
        from plotting import benchmark as b
        dec=json.loads(Path("benchmark/results/selection.json").read_text())
        name=dec["backbone"]
        tab=read(b.T/"comparison.csv",index_col="label")
        if key=="B1":b.rank(tab,name)
        if key=="B2":b.curves(read(coords/"test_A.csv.gz"),tab,name)
        if key=="B3":b.ablation(tab,read(b.T/"paired_differences.csv"),dec)
        if key=="B4":b.explain(read(b.T/"shap.csv"),read(b.T/"target_contributions.csv",index_col="target"),"Mean absolute SHAP value (probability)")
        if key=="B5":b.influence(name)
    else:
        from plotting import initial as f
        plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,"axes.spines.top":False,
            "axes.spines.right":False,"axes.labelcolor":f.INK,"text.color":f.INK,"xtick.labelsize":8,"ytick.labelsize":8})
        counts=read("tables/cohort.csv").set_index("measure").n.to_dict()
        scores=read("tables/performance.csv",index_col="model")
        if key=="Fig1":f.flow(None,None,counts,scores.iloc[0])
        if key=="Fig2":
            d=read("data/site_year.csv")
            f.distribution(d[d.labelled])
        if key in ["Fig3","Fig4"]:
            nets={k:read(f"results/jaccard_{k}.csv",index_col=0).values for k in ["all","1979-1999","2000-2009","2010-2019","2020-2026"]}
            den=read("tables/transitions.csv").pivot(index="source",columns="target",values="exposed").loc[f.F,f.F].values
            f.joint_figures(counts["labelled"],(nets,None,den))
        if key=="Fig5":f.performance(scores,read(coords/"predictions.csv.gz"))
        if key in ["Fig6","Fig7"]:f.explain(None,read("tables/coefficients.csv"))

if __name__=="__main__":main()
