"""Portable plotting edition. Uses frozen files only."""
"""Publication figures for the temporal comparison. Inputs are saved held-out probabilities."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve,precision_recall_curve
from sklearn.calibration import calibration_curve
from pathlib import Path
T=Path('benchmark/tables')
from .output import save, coordinates
from scripts.sources import F,NAMES

INK,TEAL,BLUE,RUST,GREY = "#173146","#00756f","#3869ac","#ba4e26","#647888"
LIGHT="#e3eaee"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelcolor":INK,
                     "text.color":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#b3c2ca",
                     "axes.titleweight":"bold","axes.titlesize":10,"legend.frameon":False})


def head(ax,label):
    ax.set_title(label,loc="left",pad=12)


def rank(table,name):
    full=name+" | A+B+C"
    frame=table[(table.variant=="A")|(table.index==full)]
    fig,ax=plt.subplots(1,4,figsize=(10.8,6.1),sharey=True,
                        gridspec_kw={"width_ratios":[1.25,1.15,.88,.92],"wspace":.18})
    y=np.arange(len(frame))
    display=["DTNP ("+name+")" if m==full else m for m in frame.index]
    color=[RUST if m==full else BLUE if m==name else TEAL if m=="First-order transition" else GREY
           for m in frame.index]
    for j,(key,label) in enumerate([("macro_AP","a   Test macro AP"),("val_macro_AP","b   Validation macro AP"),
                                    ("micro_AP","c   Test micro AP"),("Brier","d   Test Brier ↓")]):
        a=ax[j]
        head(a,label)
        values=frame[key].to_numpy()
        upper=np.nanmax(values)
        a.set_xlim(0,upper*1.41)
        for i,v in enumerate(values):
            if np.isfinite(v):
                a.barh(i,v,height=.48,color=color[i],zorder=2)
                a.text(v+.028*upper,i,f"{v:.4f}",ha="left",va="center",fontsize=8)
            else:
                a.text(.03*upper,i,"Post-selection",color=RUST,va="center",fontsize=8)
        a.set_xticks([])
        a.tick_params(axis="both",length=0,pad=6)
        a.set_yticks(y,display)
        a.spines["bottom"].set_visible(False)
        a.set_ylim(len(frame)-.45,-.55)
        for i in y[::2]:
            a.axhspan(i-.48,i+.48,color="#f2f6f7",zorder=-1)
    for tick,c in zip(ax[0].get_yticklabels(),color):
        if c!=GREY:
            tick.set_color(c)
            tick.set_weight("bold")
    save(fig,"B1_ranking")


def curves(data,table,name):
    full=name+" | A+B+C"
    best=table[table.variant=="A"].index[0]
    keys=list(dict.fromkeys([full,name,"First-order transition","Historical frequency","TabICLv2",best]))
    lines=[(RUST,"-"),(BLUE,"-"),(TEAL,"-"),(GREY,"--"),("#855099","-"),("#9a780d",":")]
    fig,axes=plt.subplots(1,3,figsize=(11.1,3.8))
    fig.subplots_adjust(bottom=.27,wspace=.31)
    ax,b,c=axes
    head(ax,"a   Pooled ROC")
    head(b,"b   Pooled precision–recall")
    head(c,"c   Calibration by risk decile")
    ax.plot([0,1],[0,1],color="#a4b3b9",ls=":",lw=1)
    b.axhline(table.prevalence.iloc[0],color="#a4b3b9",ls=":",lw=1)
    handles=[]
    max_val=0
    max_precision=0
    for i,k in enumerate(keys):
        color,ls=lines[i]
        fpr,tpr,recall,precision,pred,frac=coordinates(data,k)
        max_val=max(max_val,max(frac),max(pred))
        kw=dict(color=color,ls=ls,lw=1.65 if i==0 else 1.12,zorder=8-i)
        ax.plot(fpr,tpr,**kw)
        # Drop only the artificial (recall=0, precision=1) endpoint with no threshold.
        max_precision=max(max_precision,precision[:-1].max())
        b.step(recall[:-1],precision[:-1],where="post",**kw)
        c.plot(pred,frac,marker="o",ms=3.1,**kw)
        handles.append(Line2D([],[],label="DTNP" if i==0 else k,**kw))
    lim=np.ceil(max_val*20)/20
    c.plot([0,lim],[0,lim],color="#a4b3b9",ls=":",lw=1)
    ax.set(xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.01))
    b.set(xlabel="Recall",ylabel="Precision",xlim=(0,1),ylim=(0,max_precision*1.07))
    c.set(xlabel="Mean predicted probability",ylabel="Observed proportion",xlim=(0,lim),ylim=(0,lim))
    for a in axes:
        a.grid(color=LIGHT,lw=.55)
        a.set_axisbelow(True)
    fig.legend(handles=handles,ncol=3,loc="lower center",bbox_to_anchor=(.5,-.025))
    save(fig,"B2_curves")


def ablation(table,delta,dec):
    name=dec["backbone"]
    full=name+" | A+B+C"
    d=delta[delta.metric=="macro_AP"].set_index(["model","comparator"])
    fig,(a,b)=plt.subplots(1,2,figsize=(10.8,4.35),gridspec_kw={"width_ratios":[.82,1.15]})
    fig.subplots_adjust(wspace=.84)
    head(a,"a   Network ablation")
    head(b,"b   Paired changes in macro AP")
    keys=[name,name+" | A+B",name+" | A+C",name+" | A+B+fixed",full]
    vals=table.loc[keys,"macro_AP"]
    y=np.arange(5)
    a.set_yticks(y,["A alone","A + static","A + temporal","A + static + frozen","DTNP"])
    a.set_ylim(4.65,-.65)
    a.set_xlabel("Test macro AP")
    a.set_xlim(0,vals.max()*1.34)
    for i,v in enumerate(vals):
        a.barh(i,v,color=[BLUE,TEAL,TEAL,GREY,RUST][i],height=.47)
        a.text(v+.025*vals.max(),i,f"{v:.4f}",va="center",fontsize=8)
    pairs=[(name+" | A+B",name),(name+" | A+C",name),(full,name),
           (full,name+" | A+B"),(full,name+" | A+C"),(full,name+" | A+B+fixed")]
    labels=["Static vs A","Temporal vs A","DTNP vs A","DTNP vs static","DTNP vs temporal","Updating vs frozen"]
    for m in dec["representatives"][1:]:
        pairs.append((m+" | A+B+C",m))
        labels.append(m+" + B + C vs A")
    b.set_yticks(np.arange(len(pairs)),labels)
    b.set_ylim(len(pairs)-.4,-.6)
    b.axvline(0,color=INK,lw=.8,ls="--")
    b.axhline(5.5,color="#9baeb9",lw=.8)
    for i,k in enumerate(pairs):
        row=d.loc[k]
        color=RUST if i==2 else BLUE if i>=6 else TEAL
        b.plot([row.low,row.high],[i,i],color=color,lw=1.6)
        b.scatter(row.difference,i,c=color,s=31,zorder=3,edgecolor="white",lw=.5)
    b.set_xlabel("Difference and 95% property-weighted interval")
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=LIGHT,lw=.55)
        ax.tick_params(axis="y",length=0,pad=6)
    save(fig,"B3_ablation")


def explain(importance,at,method):
    names=dict(zip(F,NAMES))
    labels={"year":"Report year","age":"Years since inscription","since_prior":"Previous report gap",
            "prior_count":"Earlier labelled reports","prior_share":"Earlier target share","ever_target":"Any earlier target",
            "n_current":"Current factor count","base_rate":"Historical target rate",
            "static_mean":"Mean Jaccard","static_max":"Maximum Jaccard",
            "mean_transition_excess":"Mean transition excess","max_transition_excess":"Max. transition excess"}
    labels.update({k:"Current "+v.lower() for k,v in names.items()})
    fig,(a,b)=plt.subplots(1,2,figsize=(11,4.9),gridspec_kw={"width_ratios":[1.,1.05]})
    fig.subplots_adjust(wspace=.97)
    imp=importance.nlargest(10,"importance")
    head(a,"a   DTNP feature contributions")
    head(b,"b   Change by threat category")
    colors=[RUST if "transition" in k else TEAL if "static" in k else BLUE for k in imp.feature]
    a.barh(np.arange(len(imp)),imp.importance,height=.57,color=colors)
    a.set_yticks(np.arange(len(imp)),[labels.get(k,k.replace("region_","")) for k in imp.feature])
    a.set_xlabel(method)
    a.invert_yaxis()
    b.axvline(0,color=INK,lw=.8)
    at=at.sort_values("difference",ascending=False)
    for j,(k,r) in enumerate(at.iterrows()):
        val=r.difference
        b.barh(j,val,height=.55,color=TEAL if val>=0 else RUST)
    b.set_yticks(np.arange(len(at)),[f"{names[k]} ({int(r.events)})" for k,r in at.iterrows()])
    b.set_xlabel("AP for DTNP minus AP for backbone")
    b.invert_yaxis()
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=LIGHT,lw=.55)
        ax.tick_params(axis="y",length=0,pad=6)
    save(fig,"B4_explanation")


def influence(name):
    full=name+" | A+B+C"
    tab=pd.read_csv(T/"leave_one_target_out.csv",index_col="label")
    monitor=pd.read_csv(T/"monitoring.csv",index_col="label")
    labels=dict(zip(F,NAMES))
    fig,(a,b)=plt.subplots(1,2,figsize=(11.2,5.25),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(wspace=.76)
    head(a,"a   Influence of omitting one category")
    head(b,"b   One category reviewed per report")
    y=np.arange(len(tab.columns))
    a.axvline(0,color=INK,lw=.8,ls="--")
    a.axhspan(-.48,.48,color="#eaf0f3")
    a.axhspan(3.52,4.48,color="#fcf1e8")
    bounds=[0.]
    for k,color,title in [(full,RUST,"DTNP"),("FT-Transformer",BLUE,"FT-Transformer")]:
        gap=(tab.loc[k]-tab.loc[name]).to_numpy()
        bounds.extend(gap)
        a.scatter(gap,y,color=color,label=title,s=29,zorder=3)
        a.axvline(gap[0],color=color,lw=1,ls=":",alpha=.7)
    a.set_yticks(y,["All eleven"]+["Omit "+labels[c[5:]] for c in tab.columns[1:]])
    a.set_ylim(len(y)-.45,-.55)
    a.set_xlim(min(bounds)-.004,max(bounds)+.004)
    a.set_xlabel("Macro AP difference from random forest")
    a.legend(loc="lower center",bbox_to_anchor=(.5,-.29),ncol=2)
    selected=["Historical frequency","SVM","First-order transition",full,"FT-Transformer","TabICLv2",name]
    den=int(monitor.reports_with_addition.iloc[0])
    for i,k in enumerate(selected):
        hits=int(monitor.loc[k,"hits"])
        color=RUST if k==full else BLUE if k==name else TEAL if k in ["Historical frequency","First-order transition"] else GREY
        b.barh(i,100*hits/den,height=.5,color=color)
        b.text(100*hits/den+1.1,i,f"{hits}/{den}",va="center",fontsize=8)
    b.set_yticks(range(len(selected)),["DTNP" if k==full else k for k in selected])
    b.set_xlim(0,61)
    b.invert_yaxis()
    b.set_xlabel("Reports with an addition identified (%)")
    for ax in [a,b]:
        ax.set_axisbelow(True)
        ax.grid(axis="x",color=LIGHT,lw=.55)
        ax.tick_params(axis="y",length=0,pad=6)
    save(fig,"B5_influence")
