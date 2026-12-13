"""Portable plotting edition. Uses frozen files only."""
"""Publication plots made only from completed tables and the locked design."""
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter,MaxNLocator
import numpy as np
import pandas as pd
from pathlib import Path
from .paths import label as LABEL
from .output import save
T,R=Path('tables'),Path('results')
import json

INK,BLUE,TEAL,RUST,GRAY,GOLD="#173146","#376aab","#00786f","#bc4f29","#697b8c","#a7811f"
LIGHT="#e3eaee"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"axes.labelcolor":INK,
 "text.color":INK,"xtick.color":INK,"ytick.color":INK,"pdf.fonttype":42,"axes.titleweight":"bold",
 "axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#b3c2ca","axes.titlesize":10,
 "legend.frameon":False,"axes.titlepad":10})
S=json.loads((R/"lock.json").read_text())["selected"]
H="Historical frequency"
DT="Random Forest | A+B+C"

def head(ax,t):
    ax.set_title(t,loc="left")
    ax.set_axisbelow(True)

def percent(ax):
    ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    ax.grid(axis="x",color=LIGHT,lw=.6)
    ax.xaxis.set_major_locator(MaxNLocator(4))

def states():
    data=pd.read_csv("threat_persistence_results.csv")
    d=data[data.target!="All"].sort_values("p11",ascending=False)
    fig,axes=plt.subplots(1,3,figsize=(11.3,5.7),sharey=True,gridspec_kw={"width_ratios":[.9,.85,1.3]})
    fig.subplots_adjust(wspace=.16,bottom=.18)
    y=np.arange(len(d))
    axes[0].set_yticks(y,d.name)
    for i,(ax,v,title,n,shade) in enumerate(zip(axes,["p11","p01","p101_given_10"],
            ["a   Persistence after 1","b   Addition after 0","c   Return after 1 → 0"],
            [d.n10+d.n11,d.n00+d.n01,d.eligible_10x],[BLUE,TEAL,RUST])):
        head(ax,title);percent(ax)
        if i==0:ax.set_xlim(.7,1.01)
        if i==1:ax.set_xlim(-.01,d[v].max()*1.14)
        if i==2:ax.set_xlim(-.02,.52)
        for j,(value,den) in enumerate(zip(d[v],n)):
            ax.scatter(value,j,s=36,edgecolor=shade,facecolor=shade if den>=20 else "white",zorder=4)
            if i==2:
                ref=d.p001_given_00.iloc[j]
                ax.plot([ref,value],[j,j],color="#bdcbd3",lw=1.5)
                ax.scatter(ref,j,s=22,color=GRAY,zorder=3,marker="s")
                ax.text(.51,j,f"{int(d.n101.iloc[j])}/{int(den)}",ha="right",va="center",fontsize=8)
        ax.tick_params(axis="y",length=0,pad=5)
        ax.set_ylim(len(d)-.55,-.5)
        ax.set_xlabel(["P(1 | 1)","P(1 | 0)","P(1 | 10) and P(1 | 00)"][i])
    fig.text(.124,.035,"Open circles indicate fewer than 20 opportunities. Grey squares show the reference after two omissions.",color=GRAY,fontsize=8)
    save(fig,"A1_states")

def tasks():
    t=pd.read_csv(T/"task_comparison.csv")
    fig,axes=plt.subplots(1,3,figsize=(11.2,3.8),sharey=True)
    fig.subplots_adjust(bottom=.25,wspace=.16)
    y=np.arange(3)
    f=t[t.model==S].set_index("task").loc[list("ABC")]
    axes[0].set_yticks(y,[f"{s}\n{p:.1%} positive" for s,p in zip(["A    Addition","B    Next state","C    Persistence"],f.prevalence)])
    for ax,v,title,ref in zip(axes,["macro_AUROC","micro_AP_lift","BSS"],
           ["a   Macro AUROC","b   Micro AP / prevalence","c   Brier skill score"],[.5,1,0]):
        head(ax,title)
        ax.axvline(ref,ls="--",color=GRAY,lw=.9)
        for j,(name,desc,col) in enumerate([(S,"Selected model",RUST),("Copy state","Copy current state",BLUE),
                                            ("Locked frequency","Training frequency",TEAL)]):
            vals=t[t.model==name].set_index("task").loc[list("ABC"),v]
            ax.scatter(vals,y+(j-1)*.19,s=37,label=desc,marker=["o","s","^"][j],color=col,zorder=4)
        ax.set_ylim(2.5,-.5)
        ax.grid(axis="x",color=LIGHT,lw=.6)
        ax.tick_params(axis="y",length=0)
        ax.margins(x=.12)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3)
    save(fig,"A2_tasks")

def design():
    coef=pd.read_csv(T/"coefficients.csv").query('task=="A"')
    focus=["log_prior_hits","previous_hit","prior_count","new_last_time","last_turnover","combo_run",
            "log_years_last","last3_share","shrink_avg","shrink_peak"]
    co=coef.set_index("feature").loc[focus].sort_values("log_odds_per_SD")
    names=dict(zip(focus,["Prior target count (log)","Previous target flag","Prior report count","New current categories",
        "Set turnover","Same-set run","Years since target (log)","Last-three share","Mean shrunk excess","Max. shrunk excess"]))
    fig,(a,b)=plt.subplots(1,2,figsize=(11.5,4.8),gridspec_kw={"width_ratios":[1.25,1]})
    fig.subplots_adjust(wspace=.57)
    head(a,"a   Fitted design for new records");a.set(xlim=(0,10),ylim=(0,10));a.axis("off")
    def box(y,title,sub,fill):
        a.add_patch(FancyBboxPatch((.08,y),9.78,1.78,boxstyle="round,pad=.035,rounding_size=.09",
                                    edgecolor="none",facecolor=fill))
        a.text(.34,y+1.24,title,weight="bold",fontsize=9)
        a.text(.34,y+.52,sub,fontsize=8.3)
    box(8.06,"1    One row per absent category","Current report, region and earlier property history","#e9eff7")
    box(5.45,"2    Historical transition scores","Recent effects shrink towards training history","#e0f2ed")
    box(2.84,"3    Shared regularised logistic regression","Target indicators and shared predictor coefficients","#f9eee6")
    box(.23,"4    Score eligible targets within each report","Rank for review at budgets of 1, 2, 3 or 5 categories","#edf2f4")
    for h in [8,5.39,2.78]:
        a.annotate("",xy=(5,h-.72),xytext=(5,h),arrowprops=dict(arrowstyle="-|>",color=GRAY))
    head(b,"b   History and network coefficients")
    b.barh(np.arange(len(co)),co.log_odds_per_SD,color=[RUST if k.startswith("shrink") else BLUE for k in co.index],height=.52)
    b.set_yticks(np.arange(len(co)),[names[i] for i in co.index])
    b.axvline(0,color=INK,lw=.9);b.grid(axis="x",color=LIGHT,lw=.6)
    b.set_xlabel("Log odds per training standard deviation")
    save(fig,"A3_design")

def change():
    agg=pd.read_csv(T/"development_rank.csv").set_index("model")
    score=pd.read_csv("final_model_comparison.csv").set_index("model")
    tab=pd.read_csv(T/"single_category_AP.csv").set_index("model")
    models=["Separate base","Shared base","Separate history","Shared history","History + static",
            "History + fixed","History + window","History + shrunk"]
    other=["FT-Transformer","Random Forest","CatBoost","TabM","TabICLv2","Shared history","History + static",S]
    fig,(a,b)=plt.subplots(1,2,figsize=(11.6,4.7))
    fig.subplots_adjust(wspace=.78,bottom=.24)
    head(a,"a   Temporal transfer and ablation")
    head(b,"b   Sensitivity to the single pollution case")
    for ax,keys,l,r,leg in [(a,models,agg.mean_AP,score.macro_AP,["Rolling mean","Temporal test"]),
                             (b,other,tab.full,tab.F04,["All 11 categories","Omit pollution"])]:
        for i,k in enumerate(keys):
            ax.plot([l[k],r[k]],[i,i],color="#b7c8d1",lw=1.5)
            ax.scatter(l[k],i,s=35,color=BLUE,label=leg[0] if not i else None,zorder=4)
            ax.scatter(r[k],i,s=30,marker="D",color=RUST,label=leg[1] if not i else None,zorder=5)
        ax.set_yticks(np.arange(len(keys)),keys)
        ax.invert_yaxis()
        ax.tick_params(axis="y",length=0,pad=5)
        ax.set_xlabel("Macro average precision")
        ax.grid(axis="x",color=LIGHT,lw=.6)
        ax.legend(loc="lower center",ncol=2,bbox_to_anchor=(.47,-.37),fontsize=8)
    save(fig,"A4_ablation")

def decisions():
    util=pd.read_csv("monitoring_utility_results.csv")
    fig,axes=plt.subplots(1,3,figsize=(11.6,4.0))
    fig.subplots_adjust(wspace=.3,bottom=.32)
    for ax,col,lab in zip(axes,["recall","precision","rare_recall"],
                         ["a   All additions recovered","b   Precision per review","c   Rare additions recovered"]):
        head(ax,lab)
        for j,(m,k,cl,mark) in enumerate([(S,"Selected model",RUST,"o"),(H,H,BLUE,"s"),
               ("History + static","History + static",TEAL,"^"),(DT,"Original DTNP","#875092","D"),
               ("FT-Transformer","FT-Transformer",GOLD,"v"),("Uniform random expectation","Uniform expectation",GRAY,"")]):
            q=util[util.model==m]
            ax.plot(q.k,q[col],color=cl,marker=mark,lw=1.8 if j==0 else 1.15,
                ls="--" if j==5 else "-",ms=4,label=k,zorder=9-j)
        ax.set_xticks([1,2,3,5])
        ax.set_xlabel("Maximum reviews per report")
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",color=LIGHT,lw=.65)
        ax.set_ylim(bottom=-.002 if col=="precision" else -.04)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="lower center",ncol=3)
    save(fig,"A5_review")

def drift():
    dev=pd.read_csv("exploration_results.csv").query('model==@S').sort_values("origin")
    test=pd.read_csv(T/"test_periods.csv").query('model==@S').sort_values("period")
    data=pd.concat([dev,test],ignore_index=True)
    labels=[str(k)+"–"+str(k+2)[2:] for k in dev.origin]+[s[:4]+"–"+s[-2:] for s in test.period]
    gap=pd.read_csv(T/"gap_standardization.csv")
    bins=pd.read_csv(T/"calibration.csv").query('task=="A"')
    fig,(a,b,c)=plt.subplots(1,3,figsize=(11.65,4.35),gridspec_kw={"width_ratios":[1.36,.91,1.08]})
    fig.subplots_adjust(wspace=.36,bottom=.28,top=.88)
    head(a,"a   Addition forecasts by index year")
    head(b,"b   Observed by report gap")
    head(c,"c   Test calibration")
    pos=np.arange(len(data))
    a.axvspan(2.5,4.5,color="#eef3f8")
    a.vlines(pos,data.prevalence,data.mean_p,lw=1.5,color="#aec2cc")
    a.scatter(pos,data.prevalence,s=34,color=TEAL,label="Observed",zorder=3)
    a.scatter(pos,data.mean_p,s=32,color=RUST,label="Selected forecast",marker="D",zorder=4)
    a.set_xticks(pos,labels,rotation=27,ha="right",fontsize=8)
    a.set(xlim=(-.5,4.5),ylim=(0,.102))
    a.text(3.5,.092,"Temporal test",color=GRAY,ha="center",fontsize=8)
    for k,color,title,dx in [("train",BLUE,"Development",-.17),("test",TEAL,"Test",.17)]:
        g=gap[gap.split==k]
        b.bar(g.gap+dx,g.rate,width=.32,color=color,label=title,zorder=3)
    b.set_xticks([1,2,3],["1 year","2 years","3 years"])
    b.set_ylim(0,.074)
    c.plot([0,.18],[0,.18],ls="--",color=GRAY,lw=.9)
    for name,color,marker,title in [(H,BLUE,"s","Historical frequency"),(S,RUST,"D","Selected model")]:
        h=bins[bins.model==name]
        c.scatter(h.mean_p,h.observed,s=28,color=color,marker=marker,edgecolor="white",lw=.4,label=title,zorder=4)
    c.set(xlim=(0,.176),ylim=(0,.176),xlabel="Mean forecast",ylabel="Observed fraction")
    c.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    for ax in [a,b,c]:
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.grid(axis="y",color=LIGHT,lw=.65)
        ax.legend(loc="upper center",bbox_to_anchor=(.5,-.29),ncol=1 if ax!=a else 2,fontsize=8)
    save(fig,"A6_drift")
