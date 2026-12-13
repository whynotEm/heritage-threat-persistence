"""Paper figures on the observed SOC series and the prospective-style test."""
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import PercentFormatter, MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve

from .analysis import F, NAMES, NET, METRICS
from .coverage import base, save

INK, TEAL, BLUE, RUST, GREY = "#173146", "#00756f", "#3869ac", "#c15226", "#657889"
COL = {"M0":GREY, "M1":BLUE, "M2":RUST}
CM = LinearSegmentedColormap.from_list("assoc", ["#325e9e","#bbd1e4","#f6f7f6","#efbea1","#b34720"])
CM.set_bad("#dbe1e4")
LABEL = dict(zip(F,NAMES))


def title(ax, s):
    ax.set_title(s,loc="left",fontweight="bold",fontsize=10,color=INK,pad=10)


def flow(panel, pairs, c, test):
    fig,ax=plt.subplots(figsize=(10.2,5.25))
    ax.set(xlim=(0,10),ylim=(0,5.55))
    ax.axis("off")
    def box(x,y,w,head,line,tint="#e8f0f3"):
        ax.add_patch(FancyBboxPatch((x,y),w,.91,boxstyle="round,pad=0.025,rounding_size=0.05",
                                    facecolor=tint,edgecolor="none"))
        ax.text(x+.14,y+.62,head,va="center",weight="bold",fontsize=9.6)
        ax.text(x+.14,y+.265,line,va="center",fontsize=8.6)
    def arrow(p,q):
        ax.annotate("",q,p,arrowprops=dict(arrowstyle="-|>",color=GREY,lw=1.1))
    box(.08,4.52,4.60,"UNESCO State of Conservation",
        f"{c['linked_reports']:,} cultural reports  ·  {c['sites']} properties  ·  {c['first_year']}–{c['last_year']}")
    box(5.32,4.52,4.60,"World Heritage List and historical records",
        "Property ID, inscription year, region and location")
    arrow((2.4,4.51),(3.0,4.02))
    arrow((7.6,4.51),(4.5,4.02))
    box(.08,3.04,5.2,"Report-level co-occurrence and time trends",
        f"{c['labelled']:,} labelled reports  ·  {len(F)} observable primary factors", "#dcefe9")
    arrow((5.3,3.52),(5.72,3.52))
    box(5.75,3.04,4.17,"Missing factor lists",
        f"{len(panel)-c['labelled']} reports retained in the chronology", "#f7e9de")
    arrow((2.65,3.03),(2.65,2.52))
    box(.08,1.55,5.2,"Consecutive reports within three years",
        f"{len(pairs):,} consecutive pairs  ·  {c['pair_sites']} properties", "#dcefe9")
    box(5.75,1.55,4.17,"Excluded from fitting and testing",
        f"{(pairs.split=='boundary').sum()} pairs near observation boundaries", "#f7e9de")
    arrow((5.3,2.01),(5.72,2.01))
    arrow((2.2,1.53),(2.2,1.02))
    arrow((3.5,1.53),(7.5,1.02))
    box(.08,.06,4.6,"Development  ·  outcomes through 2016",
        f"{c['train']:,} pairs  ·  target eligibility set in training")
    box(5.32,.06,4.6,"Temporal test  ·  index reports in 2017–2023",
        f"{c['test']} pairs  ·  {len(test):,} candidate rows  ·  {test.y.sum()} additions")
    save(fig,"Fig1_design")


def distribution(a):
    fig=plt.figure(figsize=(11.4,7.3),layout="constrained")
    gs=fig.add_gridspec(2,2,width_ratios=(1.34,1),height_ratios=(1.2,1))
    ax=fig.add_subplot(gs[0,0])
    base(ax)
    loc=a.groupby("site_id").agg(lon=("lon","first"),lat=("lat","first"),n=("n_factors","mean")).dropna()
    pts=ax.scatter(loc.lon,loc.lat,c=loc.n,cmap="viridis",vmin=1,vmax=6,s=14,edgecolor="white",linewidth=.32)
    title(ax,f"a   Mean factors per labelled report at {len(loc)} mapped properties")
    fig.colorbar(pts,ax=ax,orientation="horizontal",shrink=.62,pad=.02,aspect=35,extend="max",ticks=range(1,7))
    ax=fig.add_subplot(gs[0,1])
    freq=a[F].mean().rename(index=LABEL).sort_values()
    bars=ax.barh(freq.index,freq,color=TEAL,height=.70)
    ax.bar_label(bars,labels=[f"{v:.1%}" for v in freq],fontsize=7.8,padding=3)
    ax.set_xlim(0,.92)
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    title(ax,"b   Share of labelled reports")
    ax=fig.add_subplot(gs[1,0])
    tab=pd.crosstab(a.year, a.n_factors.clip(upper=4).astype(int))
    running=np.zeros(len(tab))
    for k,color in zip(range(1,5),["#cbdce5","#76abae","#137775","#213c57"]):
        ax.bar(tab.index,tab[k],bottom=running,width=.88,label=str(k) if k<4 else "4+",color=color)
        running+=tab[k].to_numpy()
    ax.set(xlabel="Examination year", ylabel="Labelled reports")
    ax.legend(ncol=4,frameon=False,loc="upper left",handlelength=1, columnspacing=.9)
    title(ax,"c   Reports by number of recorded factors")
    ax=fig.add_subplot(gs[1,1])
    tab=pd.crosstab(a.region, a.n_factors.clip(upper=4).astype(int),normalize="index")
    tab.index=["Africa","Arab States","Asia & Pacific","Europe & N. America","Latin America\n& Caribbean"]
    left=np.zeros(len(tab))
    for k,color in zip(range(1,5),["#cbdce5","#76abae","#137775","#213c57"]):
        ax.barh(tab.index,tab[k],left=left,color=color,height=.65)
        left+=tab[k].to_numpy()
    ax.invert_yaxis()
    ax.set(xlim=(0,1),xlabel="Share within region")
    ax.xaxis.set_major_formatter(PercentFormatter(1,0))
    title(ax,"d   Number of factors by UNESCO region")
    save(fig,"Fig2_distribution")

def joint_figures(a, networks):
    nets,prob,den=networks
    joint=pd.read_csv("results/joint_all.csv",index_col=0).values
    phi=pd.read_csv("results/phi_all.csv",index_col=0).values
    J=nets["all"]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.5,5.25),layout="constrained",
                              gridspec_kw={"width_ratios":[.9,1.14]})
    title(ax,"a   Co-occurrence network")
    angles=np.pi/2-np.arange(len(F))*2*np.pi/len(F)
    pos=np.c_[np.cos(angles),np.sin(angles)]
    for i,k in zip(*np.triu_indices(len(F),1)):
        if J[i,k]>=.10:
            ax.plot(*pos[[i,k]].T,color="#327d7c",alpha=min(1,.17+1.6*J[i,k]),linewidth=J[i,k]*10,zorder=1)
    sizes=280+1050*np.diag(joint)/len(a)
    ax.scatter(*pos.T,s=sizes,color=INK,zorder=2,edgecolor="white",linewidth=1)
    for (x,y),f in zip(pos,F):
        ax.text(x,y,f[1:],color="white",weight="bold",ha="center",va="center",fontsize=8)
    ax.set(aspect="equal",xlim=(-1.23,1.23),ylim=(-1.26,1.25))
    ax.axis("off")
    ax.text(.5,-.025,"Node size tracks frequency. Edge width tracks Jaccard similarity ≥ 0.10.",
            transform=ax.transAxes,ha="center",fontsize=7.6)
    title(bx,"b   Pairwise association (φ)")
    im=bx.imshow(phi,cmap=CM,vmin=-.25,vmax=.25)
    bx.set_xticks(range(len(F)),[f[1:] for f in F])
    bx.set_yticks(range(len(F)),[f"{i[1:]}  {n}" for i,n in LABEL.items()])
    for i,k in zip(*np.tril_indices(len(F),-1)):
        bx.text(k,i,f"{phi[i,k]:z.2f}",ha="center",va="center",fontsize=6.2,
                color=INK)
    fig.colorbar(im,ax=bx,shrink=.72,pad=.02)
    save(fig,"Fig3_network")

    fig,(ax,bx)=plt.subplots(1,2,figsize=(11.7,5.35),layout="constrained",
                              gridspec_kw={"width_ratios":[.92,1.18]})
    title(ax,"a   Weighted degree by period")
    tab=pd.read_csv("tables/factors.csv")
    blocks=[k for k in nets if k!="all"]
    z=tab.pivot(index="factor",columns="period",values="strength").loc[F,blocks]
    im=ax.imshow(z,aspect="auto",cmap="YlGnBu",vmin=0)
    ax.set_yticks(range(len(F)),[f"{i[1:]}  {n}" for i,n in LABEL.items()])
    ax.set_xticks(range(len(blocks)),[s.replace("-","–") for s in blocks])
    for i,k in np.ndindex(z.shape):
        v=z.iat[i,k]
        ax.text(k,i,f"{v:.2f}" if np.isfinite(v) else "–",ha="center",va="center",fontsize=8,
                color="white" if v>z.max().max()*.57 else INK)
    ax.set_xlabel("Sum of Jaccard similarities")
    title(bx,"b   Additions in the next report")
    m=pd.read_csv("tables/transitions.csv")
    diff=m.pivot(index="source",columns="target",values="difference").loc[F,F].values*100
    others=m.pivot(index="source",columns="target",values="unexposed").loc[F,F].values
    diff[(den<30)|(others<30)]=np.nan
    vmax=max(1,np.ceil(np.nanmax(abs(diff))))
    im=bx.imshow(diff,cmap=CM,vmin=-vmax,vmax=vmax)
    for i,k in zip(*np.where(np.abs(diff)>=3)):
        bx.text(k,i,f"{diff[i,k]:+.1f}",fontsize=6.7,ha="center",va="center",
                color="white" if abs(diff[i,k])>.75*vmax else INK)
    bx.set_xticks(range(len(F)),[f[1:] for f in F])
    bx.set_yticks(range(len(F)),[f[1:] for f in F])
    bx.set(xlabel="Target absent from the index report",ylabel="Source recorded at index")
    cb=fig.colorbar(im,ax=bx,shrink=.8,pad=.025)
    cb.set_label("Difference in addition rate (percentage points)")
    bx.text(.5,-.16,"Grey cells mark the diagonal or fewer than 30 pairs in either group.",
            transform=bx.transAxes,ha="center",fontsize=7.6)
    save(fig,"Fig4_evolution")


def performance(scores,test):
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    y=test.y
    zoom=axes[1].inset_axes([.21,.29,.73,.39])
    for m,c in COL.items():
        fp,tp,_=roc_curve(y,test[m])
        p,r,_=precision_recall_curve(y,test[m])
        obs,hat=calibration_curve(y,test[m],n_bins=8,strategy="quantile")
        axes[0].plot(fp,tp,color=c,lw=1.65,label=f"{m}   {scores.loc[m,'AUROC']:.3f}")
        axes[1].step(r,p,where="post",color=c,lw=1.35,label=f"{m}   {scores.loc[m,'AP']:.3f}")
        zoom.step(r,p,where="post",color=c,lw=1.2)
        axes[2].plot(hat,obs,"o-",ms=4,color=c,lw=1.35,label=m)
    for ax,t in zip(axes,["a   ROC and AUROC","b   Precision–recall and AP","c   Calibration by score quantile"]):
        title(ax,t)
        ax.set_box_aspect(1)
        ax.legend(frameon=False,loc="lower right" if ax is axes[0] else "upper right",fontsize=8)
    axes[0].plot([0,1],[0,1],"--",color="#a7adb3",lw=1,zorder=0)
    axes[0].set(xlim=(0,1),ylim=(0,1),xlabel="False positive rate",ylabel="True positive rate")
    axes[1].axhline(y.mean(),ls="--",color="#a7adb3",lw=1)
    zoom.axhline(y.mean(),ls="--",color="#a7adb3",lw=.8)
    zoom.set(xlim=(0,1),ylim=(0,.16),xticks=[0,.5,1],yticks=[0,.05,.10,.15])
    zoom.set_title("Precision below 0.16",fontsize=7.6,pad=3)
    zoom.tick_params(labelsize=7)
    axes[1].set(xlim=(0,1),ylim=(0,1.01),xlabel="Recall",ylabel="Precision")
    lim=max(axes[2].get_xlim()[1],axes[2].get_ylim()[1])
    axes[2].plot([0,lim],[0,lim],"--",color="#a7adb3",lw=1,zorder=0)
    axes[2].set(xlim=(0,lim),ylim=(0,lim),xlabel="Mean predicted probability",ylabel="Observed proportion")
    axes[2].legend(frameon=False,loc="upper left",fontsize=8)
    save(fig,"Fig5_performance")

def explain(test,effects):
    fig=plt.figure(figsize=(11.2,4.7),layout="constrained")
    gs=fig.add_gridspec(4,2,width_ratios=[1.15,1])
    ax=fig.add_subplot(gs[:,0])
    title(ax,"a   M2 regression coefficients")
    co=effects[effects.model=="M2"].set_index("feature").standardized_log_odds
    chosen=co.drop(NET).abs().nlargest(8).index.tolist()+NET
    co=co.loc[chosen].sort_values()
    pretty=dict(zip(NET,["Mean Jaccard","Maximum Jaccard","Mean excess transition rate","Maximum excess transition rate"]))
    pretty.update({"ever_target":"Previously recorded target","base_rate":"Historical target rate",
                   "since_prior":"Years since previous report","n_current":"Current factor count",
                   "prior_count":"No. of previous reports","prior_share":"Prior target proportion"})
    pretty.update({f:"Current · "+n for f,n in LABEL.items()})
    pretty.update({"target_"+f:"Target · "+n for f,n in LABEL.items()})
    ax.barh([pretty.get(k,k) for k in co.index],co,color=[RUST if k in NET else BLUE for k in co.index],height=.62)
    ax.axvline(0,color=INK,lw=.8)
    ax.set_xlabel("Log odds per standard deviation")
    delta=pd.read_csv("tables/increment.csv").set_index("metric")
    for j,k in enumerate(METRICS):
        ax=fig.add_subplot(gs[j,1])
        if j==0:
            title(ax,"b   M2 minus M1 with 95% intervals")
        v,lo,hi=delta.loc[k,["difference","low","high"]]
        ax.axvline(0,ls="--",lw=1,color=GREY)
        ax.plot([lo,hi],[0,0],lw=2.2,color=TEAL)
        ax.scatter(v,0,s=36,zorder=3,color=TEAL)
        ax.set_yticks([0],[k if k!="AP" else "AP (AUPRC)"])
        mx=max(abs(lo),abs(hi))*1.12
        ax.set(xlim=(-mx,mx),ylim=(-.5,.5))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="both",labelsize=8)
        ax.tick_params(axis="y",length=0)
        if j==3:
            ax.set_xlabel("Metric-specific scale  ·  lower is better for Brier")
    save(fig,"Fig6_interpretation")

    fig,(ax,bx)=plt.subplots(1,2,figsize=(10.2,3.8),layout="constrained")
    tab=test.groupby("year")[["y"]+list(COL)].mean()
    tab.to_csv("tables/test_years.csv")
    title(ax,"a   Predictions and observed additions over time")
    for j,(k,c) in enumerate({"y":INK,**COL}.items()):
        ax.scatter(tab.index+(j-1.5)*.11,100*tab[k],color=c,s=32,label="Observed" if k=="y" else k,
                   marker="D" if k=="y" else "o")
    ax.set(ylim=(0,5.4),xlabel="Index year",ylabel="Candidate categories (%)")
    ax.set_xticks(tab.index)
    ax.legend(ncol=4,frameon=False,loc="upper center",fontsize=8,columnspacing=.65,handletextpad=.1)
    title(bx,"b   Temporal and geographic tests")
    geo=pd.read_csv("tables/geographic_performance.csv",index_col=0)
    main=pd.read_csv("tables/performance.csv",index_col=0)
    for j,(m,c) in enumerate(COL.items()):
        bars=bx.bar(np.arange(2)+(j-1)*.24,[main.loc[m,"AP"],geo.loc[m,"AP"]],width=.22,color=c,label=m)
        bx.bar_label(bars,fmt="%.3f",fontsize=7.8,padding=2)
    bx.set_xticks([0,1],[f"Temporal test\n{int(main.test_events.iloc[0])} positives",
                        f"Europe & North America held out\n{int(geo.test_events.iloc[0])} positives"])
    bx.set(ylabel="Average precision",ylim=(0,.137))
    bx.legend(ncol=3,loc="upper left",frameon=False,fontsize=8,handlelength=1)
    save(fig,"Fig7_validation")


def draw(panel,pairs,counts,networks,scores,test,effects):
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
                         "axes.spines.right":False,"axes.spines.top":False,"axes.labelcolor":INK,
                         "axes.edgecolor":INK,"xtick.color":INK,"ytick.color":INK,"text.color":INK,
                         "xtick.labelsize":8,"ytick.labelsize":8,"axes.linewidth":.8})
    a=panel[panel.labelled]
    if test is not None:
        flow(panel,pairs,counts,test)
    distribution(a)
    joint_figures(a,networks)
    if test is not None:
        performance(scores,test)
        explain(test,effects)
