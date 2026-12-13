from common import *
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter,MaxNLocator
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
from PIL import Image,ImageDraw
blue,teal,rust,purple,dark,grey,gold="#35659B","#007F72","#B74823","#845C9C","#203248","#687B89","#A77912"
light="#E3E9ED"
locked=display[sel]
copy="Copy current state"
frequency="Training frequency"
colors={HF:blue,RF:teal,FT:gold,locked:rust,"DTNP":purple,shared:"#52799B","Logistic":"#446B54",
 "XGBoost":"#A34F7A","TabM":"#567267","TabICLv2":"#705752",frequency:blue,copy:teal,"Uniform review":grey,"One rare slot":"#076B88"}
mpl.rcParams.update({"font.family":"DejaVu Sans","font.size":8,"figure.facecolor":"white","text.color":dark,
 "axes.labelcolor":dark,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#9AABB5",
 "axes.titleweight":"bold","axes.titlesize":8.4,"axes.titlepad":7,"axes.axisbelow":True,
 "xtick.labelsize":7.3,"ytick.labelsize":7.3,"xtick.color":dark,"ytick.color":dark,
 "xtick.major.size":2.4,"ytick.major.size":0,"legend.frameon":False,"legend.fontsize":7.1,
 "axes.linewidth":.6,"lines.linewidth":1.25,"lines.markersize":4,"pdf.fonttype":42,"savefig.dpi":300})
def fig(h):
    x=plt.figure(figsize=(7.16,h),layout="constrained")
    x.get_layout_engine().set(w_pad=.065,h_pad=.07,wspace=.06,hspace=.079)
    return x
def finish(z,name,supp=False):
    for fmt in ["png","pdf"]:
        z.savefig((S if supp else G)/f"{name}.{fmt}",facecolor="white",dpi=300)
    plt.close(z)
def head(a,title):a.set_title(title,loc="left")
def grid(a,axis="y",pct=False):
    a.grid(axis=axis,lw=.5,c=light)
    if pct:getattr(a,axis+"axis").set_major_formatter(PercentFormatter(1,decimals=0))
def keys(a,cols=2,dy=-.24):
    a.legend(loc="upper center",bbox_to_anchor=(.5,dy),ncol=cols,columnspacing=1.1,handletextpad=.45,borderaxespad=0)
def index(a,names):
    a.set_yticks(range(len(names)),names);a.set_ylim(len(names)-.45,-.58)
    a.tick_params(axis="y",pad=4)
def heat(a,data,low,high,mapname="Blues",fontsize=6.9):
    c=mpl.colormaps[mapname].copy();c.set_bad("#eeeeee")
    im=a.imshow(data.astype(float),vmin=low,vmax=high,cmap=c,aspect="auto",interpolation="nearest")
    a.set_yticks(range(len(data)),data.index,fontsize=fontsize)
    a.set_xticks(range(len(data.columns)),data.columns,rotation=90,fontsize=fontsize)
    a.tick_params(length=0)
    for s in a.spines.values():s.set_visible(False)
    return im
def first():
    info=read(M/"Table1_cohort.csv").set_index("measure").value
    ext=read(E/"linkage.csv").iloc[0];tt=read(T/"S08_task_comparison.csv").query('model==@locked').set_index("task")
    z=fig(4.86);gs=z.add_gridspec(2,2,height_ratios=[1,1.08])
    for i,(title,lines) in enumerate([
      ("a   Observation frame",[
         ("Cultural World Heritage",f"{info.sites:,} properties  •  {info.linked_reports:,} reports from {info.first_year}–{info.last_year}"),
         ("Coded factor lists",f"{info.labelled:,} observed  •  {info.blank_lists} blank lists left unknown"),
         ("Immediate follow-up in 1–3 years",f"{info.eligible:,} pairs at {info.pair_sites} properties  •  {info.triples:,} triples")]),
      ("b   Recorded states",[
         ("0 → 1     Addition","Absent at index, listed at the next report"),
         ("1 → 1     Persistence","Listed on both consecutive reports"),
         ("1 → 0 → 1     Return","Listed again after one intervening omission")]),
      ("c   Temporal comparison",[
         ("Model fitting",f"{info.train:,} index reports through 2013  •  outcomes ≤2016"),
         ("Temporal evaluation",f"{info.test} indices in 2017–23  •  outcomes through 2026"),
         ("Within-report triage",f"{info.test_additions} additions among {info.test_opportunities:,} candidates  •  k = 1, 2, 3, 5")]),
      ("d   Distinct questions",[
         ("Forecasting in the UNESCO register",f"{int(tt.loc['B','rows']):,} states  =  {int(tt.loc['A','rows']):,} omitted + {int(tt.loc['C','rows']):,} listed"),
         ("Independent replication in England",f"{int(ext.cohort):,} scheduled monuments  •  2016–26"),
         ("Scope of inference","Documentation and review of recorded concerns")])]):
        a=z.add_subplot(gs[i//2,i%2]);head(a,title)
        a.axis("off");a.set(xlim=(0,1),ylim=(0,3))
        for j,(h,sub) in enumerate(lines):
            y=2.95-j
            a.plot([0,1],[y,y],color=light,lw=.75)
            a.text(.01,y-.34,h,va="center",weight="bold",color=teal if j==0 else dark,fontsize=8)
            a.text(.01,y-.72,sub,va="center",fontsize=7.15)
    finish(z,"Figure1")
def second():
    m=read(F/"Fig2_map.csv").dropna(subset=["lon","lat"])
    z=fig(6.7);gs=z.add_gridspec(3,2,height_ratios=[2.6,1.17,1.15])
    a=z.add_subplot(gs[0,:]);head(a,"a   Cultural properties on the current World Heritage List")
    polys=[]
    for f in json.loads((P/"data/land.geojson").read_bytes())["features"]:
        g=f["geometry"]
        for p in (g["coordinates"] if g["type"]=="MultiPolygon" else [g["coordinates"]]):polys.append(Polygon(p[0]))
    a.add_collection(PatchCollection(polys,facecolor="#E4E9ED",edgecolor="none"))
    for ok,c,title,mk in [(False,"#8897A1","No coded report","x"),(True,teal,"Coded SOC report","o")]:
        b=m[m.coded_reports.gt(0)==ok]
        a.scatter(b.lon,b.lat,color=c,s=7,linewidths=.6 if not ok else 0,marker=mk,label=f"{title}  (n = {len(b)})")
    a.set(xlim=(-180,180),ylim=(-58,83));a.axis("off");a.set_aspect("equal")
    keys(a,2,-.01)
    b=z.add_subplot(gs[1:,0]);d=read(F/"Fig2_factors.csv").sort_values("fraction",ascending=False)
    head(b,"b   Share of coded reports")
    index(b,[f"{r.factor}  {r.label}" for r in d.itertuples()])
    b.barh(np.arange(len(d)),d.fraction,color=teal,height=.58);grid(b,"x",True);b.set_xlim(0,1)
    c=z.add_subplot(gs[1,1]);head(c,"c   List coverage by region")
    g=read(F/"Fig2_regions.csv");index(c,["Africa","Arab States","Asia–Pacific","Europe / N. America","L. America / Carib."])
    c.barh(range(5),g.coverage,color=blue,height=.57)
    for i,r in g.iterrows(): c.text(r.coverage+.014,i,f"{r.with_labels}/{r.n}",va="center",fontsize=6.75)
    c.set_xlim(0,1.1);grid(c,"x",True)
    h=z.add_subplot(gs[2,1]);head(h,"d   Mean categories per report")
    e=read(F/"Fig2_eras.csv")
    h.bar(np.arange(4),e.mean_factors,color=blue,width=.64)
    h.set_xticks(range(4),["1979–99","2000–09","2010–19","2020–26"],fontsize=6.8);h.set_ylim(0,4)
    for i,r in e.iterrows():h.text(i,r.mean_factors+.12,f"{r.mean_factors:.2f}",ha="center",fontsize=7)
    grid(h);finish(z,"Figure2")
def third():
    d=read(F/"Fig3_links.csv")
    z=fig(6.7);gs=z.add_gridspec(2,2,height_ratios=[1.05,1])
    for j,(col,title,limit) in enumerate([("phi","a   Within-report association (φ)",.4),
           ("difference","b   Difference in addition rates",.2)]):
        a=z.add_subplot(gs[0,j]);head(a,title)
        mat=d.pivot(index="source",columns="target",values=col)
        if j:mat=mat.where(d.pivot(index="source",columns="target",values="exposed")>=20)
        im=heat(a,mat,-limit,limit,"PuOr_r")
        c=z.colorbar(im,ax=a,orientation="horizontal",fraction=.06,pad=.035,extend="both")
        c.set_ticks([-limit,-limit/2,0,limit/2,limit])
        if j:c.ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    u=read(M/"Table2_states.csv").query("target!='All'").sort_values("p11",ascending=False).reset_index(drop=True)
    lo=gs[1,:].subgridspec(1,3,width_ratios=[.95,.87,1.2])
    for j,(var,tit,up) in enumerate([("p11","c   Persistence",1.045),("p01","d   Addition",.265),
                 ("p101_given_10","e   Return after 10",.54)]):
        a=z.add_subplot(lo[0,j]);head(a,tit)
        index(a,[r.target+"  "+r["name"] if j==0 else r.target for _,r in u.iterrows()])
        grid(a,"x",True);a.set_xlim(-up*.04,up)
        a.xaxis.set_major_locator(MaxNLocator(4))
        for i,row in u.iterrows():
            if j==2:
                a.plot([row.p001_given_00,row[var]],[i,i],color="#ADBAC5",lw=1)
                a.scatter(row.p001_given_00,i,s=11,c=grey,marker="s",zorder=3)
                a.text(.535,i,f"{int(row.n101)}/{int(row.eligible_10x)}",ha="right",va="center",fontsize=6.6)
            a.scatter(row[var],i,s=17,edgecolor=[blue,teal,rust][j],facecolor="white" if j==2 and row.eligible_10x<20 else [blue,teal,rust][j],zorder=4)
    finish(z,"Figure3")
def fourth():
    z=fig(5.85);gs=z.add_gridspec(2,2,height_ratios=[1,1.27])
    d=read(T/"S08_task_comparison.csv")
    f=d[d.model==locked].set_index("task").loc[list("ABC")]
    for j,(metric,title) in enumerate([("macro_AUROC","a   Macro AUROC"),("micro_AP_lift","b   Micro AP / prevalence")]):
        a=z.add_subplot(gs[0,j]);head(a,title);grid(a,"x")
        index(a,[f"{t}   {p:.1%}" for t,p in zip(["Add","State","Persist"],f.prevalence)] if j==0 else list("ABC"))
        for i,name in enumerate([locked,copy,frequency]):
            q=d[d.model==name].set_index("task").loc[list("ABC")]
            a.scatter(q[metric],np.arange(3)+.2*(i-1),s=22,color=colors[name],marker=["o","s","^"][i],label=name,zorder=3)
        a.axvline(.5 if not j else 1,color=grey,ls="--",lw=.8);a.set_xlim(0,1.03 if not j else 3.65)
        if j==1:keys(a,1,-.17)
    m=read(F/"Fig4_influence.csv").set_index("model").loc[[FT,locked,shared,"DTNP",RF,"XGBoost","TabM","TabICLv2",HF]]
    a=z.add_subplot(gs[1,0]);head(a,"c   Addition AP and pollution sensitivity")
    index(a,m.index);grid(a,"x")
    for i,(name,r) in enumerate(m.iterrows()):
        a.plot([r.full,r.F04],[i,i],c=grey,lw=.9)
        a.scatter(r.full,i,c=colors[name],s=22,marker="o",zorder=3)
        a.scatter(r.F04,i,edgecolors=colors[name],facecolors="white",marker="D",s=13,zorder=4)
    a.set(xlim=(0,.12),xlabel="Macro AP")
    a.legend(handles=[Line2D([],[],marker=m,ls="",mfc=fill,mec=dark,label=t) for m,fill,t in [("o",dark,"All 11"),("D","white","Omit F04")]],
       loc="upper center",bbox_to_anchor=(.5,-.17),ncol=2)
    a=z.add_subplot(gs[1,1]);head(a,"d   Increment in macro AP")
    q=read(T/"S04_paired.csv");q=q[(q.metric=="macro_AP")&q.comparator.isin(["Logistic",RF,"XGBoost"])&q.model.isin(["Logistic | A+B+C","XGBoost | A+B+C","DTNP"])]
    l=read(T/"S13_paired_locked.csv").query('metric=="macro_AP" and reference=="Shared history"')
    e=pd.concat([q,l]).reset_index(drop=True);index(a,["Forest","Logistic","XGBoost","Shared"])
    a.axvline(0,color=grey,ls="--",lw=.8)
    for i,r in e.iterrows():
        a.plot([r.low,r.high],[i,i],color=dark)
        a.scatter(r.difference,i,c=colors[["DTNP","Logistic","XGBoost",locked][i]],s=23,zorder=4)
    grid(a,"x");a.set_xlabel("Network minus base");a.set_xlim(-.027,.058)
    finish(z,"Figure4")
# Interpretability panels
def fifth():
    z=fig(7.5);gs=z.add_gridspec(3,2,height_ratios=[1,1.08,1.78],width_ratios=[1,1.13])
    a=z.add_subplot(gs[0,0]);head(a,"a   Global contribution to additions")
    groups=read(X/"feature_group_importance.csv").query('task=="A" and unit=="log odds"').sort_values("mean_abs_sum",ascending=False)
    index(a,groups.group);grid(a,"x")
    a.barh(np.arange(len(groups)),groups.mean_abs_sum,height=.57,color=[grey if s=="Target identity" else blue for s in groups.group])
    a.set_xlabel("Mean |group SHAP| (log odds)")
    a=z.add_subplot(gs[0,1]);head(a,"b   Direction by feature value")
    pts=read(F/"Fig5_linear_effects.csv");names={"prior_count":"Earlier reports","year":"Year","log_prior_hits":"Prior hits (log)","region_Europe and North America":"Europe / N. America"}
    a.axvline(0,color=grey,lw=.75)
    rng=np.random.default_rng(42)
    for i,(k,b) in enumerate(pts.groupby("feature",sort=False)):
        sampled=b.sample(frac=1,random_state=42)
        col=sampled.value
        q=a.scatter(sampled.SHAP,i+rng.uniform(-.24,.24,len(b)),s=2.1,marker="o",linewidths=0,
                 c=(col-col.min())/max(1e-8,col.max()-col.min()),alpha=.55,cmap="coolwarm",vmin=0,vmax=1,rasterized=True)
    index(a,[names.get(k,label.get(k,k)) for k in pts.feature.unique()]);grid(a,"x")
    a.set_xlabel("SHAP (log odds)")
    cb=z.colorbar(q,ax=a,aspect=21,pad=.02);cb.set_ticks([0,1],labels=["Low","High"]);cb.set_label("Value")
    a=z.add_subplot(gs[1,0]);head(a,"c   Previous target records")
    d=read(X/"observed_support.csv").query('feature=="previous_hits" and target=="All"')
    a.plot(range(5),d.predicted,"o-",c=rust,label="Forecast")
    a.plot(range(5),d.observed,"s--",c=teal,label="Observed")
    a.set_xticks(range(5),[f"{i}\n({int(n)})" for i,n in zip(["0","1","2","3–4","5+"],d.n)])
    a.set_ylim(0,.17);grid(a,"y",True);a.legend(loc="upper left")
    a.set_xlabel("Earlier records (opportunities)")
    a=z.add_subplot(gs[1,1]);head(a,"d   Adjusted associations")
    rr=read(M/"Table4_associations.csv").query("term in ['earlier','recent','other_count']").reset_index(drop=True)
    index(a,["Add · earlier","Add · count","Persist · earlier","Persist · count","Return · recent","Return · count"])
    a.axvline(1,c=grey,ls="--",lw=.8);a.set_xscale("log")
    for j,r in rr.iterrows():
        a.plot([r.lower,r.upper],[j,j],color=blue);a.scatter(r.OR,j,c=blue,s=18,zorder=3)
    a.set_xlim(.5,4.35);a.set_xticks([.5,1,2,4],["0.5","1","2","4"]);a.minorticks_off()
    grid(a,"x");a.set_xlabel("Odds ratio (95% CI)")
    a=z.add_subplot(gs[2,:]);head(a,"e   Variation within each target category")
    q=read(X/"within_category_groups.csv").set_index("target").drop(columns=["Target identity","Category rate"])
    ev=read(F/"S3_by_category.csv").set_index("target")
    q=q[["Target history","Recency","Continuity / change","Current list","Reporting history","Calendar / age","Region","Transitions"]]
    q.index=[f"{label[t]} ({int(ev.loc[t,'events'])})" for t in q.index]
    q.columns=["Own\nhistory","Time since\nrecord","List\nchange","Current\nlist","Reporting\nhistory","Year /\nage","Region","Network"]
    im=heat(a,q,0,q.max().max(),"Blues",7)
    a.tick_params(axis="x",labelrotation=0,pad=4)
    for i in range(len(q)):
        for j,v in enumerate(q.iloc[i]):
            a.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=6.9,color="white" if v>q.max().max()*.57 else dark)
    z.colorbar(im,ax=a,pad=.012,fraction=.04,label="Mean |centred SHAP|")
    finish(z,"Figure5")
def sixth():
    z=fig(5.85);gs=z.add_gridspec(2,2,height_ratios=[.95,1.05])
    d=read(T/"S10_review.csv")
    methods=[HF,RF,"DTNP",FT,locked,"Uniform review"]
    for j,(k,title) in enumerate([("recall","a   All additions recovered"),("rare_recall","b   Low-frequency additions recovered")]):
        a=z.add_subplot(gs[0,j]);head(a,title)
        for i,m in enumerate(methods):
            b=d[d.model==m]
            a.plot(b.k,b[k],marker=["s","^","P","v","o",None][i],ls="--" if i==5 else "-",
                   color=colors[m],label=m,ms=4.2,lw=1,markerfacecolor="white" if i==4 else colors[m])
        a.set_xticks([1,2,3,5]);a.set_ylim(-.03,1);grid(a,"y",True)
        a.set_xlabel("Maximum reviews per report")
        a.legend(*[x[j*3:j*3+3] for x in a.get_legend_handles_labels()],loc="upper left",fontsize=6.9)
    a=z.add_subplot(gs[1,0]);head(a,"c   What orders the candidates?")
    o=read(X/"ranking_groups.csv").sort_values("mean_abs_centered",ascending=False).head(6)
    index(a,o.group);a.barh(range(len(o)),o.mean_abs_centered,color=[grey]+[blue]*5,height=.55)
    a.set_xlabel("Within-report spread\n(mean absolute log odds)");grid(a,"x")
    a=z.add_subplot(gs[1,1]);head(a,"d   Reserving one of three slots")
    u=read(F/"Fig6_coverage.csv").query("k==3").set_index("model")
    for j,name in enumerate([locked,"One rare slot"]):
        v=u.loc[name,["hits","rare_hits"]].to_numpy(float)
        pos=np.arange(2)+.32*(j-.5)
        a.bar(pos,v,width=.31,color=colors[name],label=name)
        for j1,j2 in zip(pos,v):a.text(j1,j2+2,f"{j2:.0f}",ha="center",fontsize=7)
    a.set_xticks([0,1],["All","Low frequency"]);a.set_ylabel("Additions recovered")
    a.set_ylim(0,max(u.hits)*1.48);grid(a);a.legend(loc="upper right",fontsize=6.8)
    finish(z,"Figure6")
def seventh():
    z=fig(5.56);gs=z.add_gridspec(2,2)
    a=z.add_subplot(gs[0,0]);head(a,"a   Scheduled monuments in England")
    b=read(E/"linkage.csv")
    a.bar(b.year,b.in_frame/b.cohort,color=blue,width=.72)
    a.set_xticks([2016,2019,2022,2026]);a.set_ylim(0,.15);grid(a,"y",True)
    a.set_ylabel("On the register");a.set_xlabel("Register year")
    a=z.add_subplot(gs[0,1]);head(a,"b   Next-year registration")
    s=read(E/"state_transitions.csv").set_index("history")
    index(a,["After 1","After 0","After 10","After 00"])
    for i,k in enumerate([1,0,10,0]):
        r=s.iloc[[1,0,2,3][i]]
        a.scatter(r.rate,i,color=blue,s=19,zorder=3)
        a.text(.52,i,f"{int(r.events):,} / {int(r.opportunities):,}",ha="center",va="center",fontsize=7.1)
    a.set_xlim(-.045,1.04);grid(a,"x",True);a.set_xlabel("Registered next year")
    d=read(E/"external_validation_results.csv")
    for j,(k,tit) in enumerate([("AUROC","c   Discrimination"),("AP_lift","d   AP relative to prevalence")]):
        a=z.add_subplot(gs[1,j]);head(a,tit)
        f=d[d.model=="Logistic"].set_index("task").loc[list("ABC")]
        index(a,[f"{s}  {p:.2%}" for s,p in zip(["Add","State","Persist"],f.prevalence)] if j==0 else ["Add","State","Persist"])
        for i,name in enumerate([frequency,copy,"Logistic"]):
            q=d[d.model==name].set_index("task").loc[list("ABC")]
            a.scatter(q[k],np.arange(3)+.2*(i-1),s=21,marker=["^","s","o"][i],color=colors[name],label=name,zorder=3)
        a.axvline(.5 if not j else 1,c=grey,ls="--",lw=.8)
        grid(a,"x");a.set_xlim(0,1.05 if not j else 10)
        a.set_xlabel("AUROC" if not j else "AP / prevalence")
        if j:keys(a,1,-.28)
    finish(z,"Figure7")
# Supplementary panels
def supp1():
    z=fig(5.85);gs=z.add_gridspec(2,2)
    a=z.add_subplot(gs[0,0]);head(a,"a   Strongest co-occurrences")
    d=read(F/"Fig3_links.csv")
    v=d[d.source<d.target].nlargest(12,"jaccard")
    theta=np.arange(13)*2*np.pi/13
    xy=dict(zip(codes,np.c_[np.sin(theta),np.cos(theta)]))
    for r in v.itertuples():a.plot(*np.array([xy[r.source],xy[r.target]]).T,c=blue,lw=.4+4*r.jaccard,alpha=.72)
    for k,j in xy.items():
        a.text(*j,k,fontsize=7.1,weight="bold",ha="center",va="center",bbox=dict(boxstyle="round,pad=.15",fc="white",ec=teal,lw=.65))
    a.set(xlim=(-1.21,1.21),ylim=(-1.15,1.15));a.set_aspect("equal");a.axis("off")
    e=read(F/"Fig2_eras.csv")
    for j,(vars,names,title) in enumerate([(["mean_jaccard","mean_phi"],["Mean Jaccard","Mean φ"],"b   Report-level associations"),
              (["p11","p01"],["Retention","Addition"],"c   State transitions")]):
        a=z.add_subplot(gs[(j+1)//2,(j+1)%2]);head(a,title)
        for k,name,color,m in zip(vars,names,[blue,teal],["o","s"]):
            a.plot(range(4),e[k],c=color,label=name,marker=m)
        a.set_xticks(range(4),["1979–99","2000–09","2010–19","2020–26"],fontsize=6.9)
        a.set_ylim(0,1.04 if j else .15);grid(a,"y",bool(j));a.legend(loc="center" if j else "upper left")
    a=z.add_subplot(gs[1,1]);head(a,"d   Previous labels and later additions")
    edges=read(T/"S15_edges.csv")
    ok=edges.groupby(["source","target"]).filter(lambda g:g.exposed.min()>=20 and g.unexposed.min()>=20)
    m=ok.groupby(["source","target"]).difference.mean().abs().nlargest(8).index
    tab=ok.pivot(index=["source","target"],columns="period",values="difference").loc[m]
    tab.index=[k+" → "+v for k,v in m];tab.columns=["1979–99","2000–09","2010–19","2020–26"]
    scale=max(abs(tab.to_numpy().ravel()))
    im=heat(a,tab,-scale,scale,"PuOr_r",6.9);a.tick_params(axis="x",labelrotation=25)
    z.colorbar(im,ax=a,pad=.02,format=PercentFormatter(1,decimals=0))
    finish(z,"FigureS1",True)
def supp2():
    z=fig(8.15);axes=z.subplots(4,2).ravel()
    dd=read(X/"observed_support.csv").query('target=="All"')
    for i,(k,title,ticks) in enumerate([
     ("previous_hits","Earlier records",["0","1","2","3–4","5+"]),
     ("prior_share","Earlier share (%)",["0","≤10","≤25","≤50",">50"]),
     ("since_hit","Years since last record",["≤2","3","4–5","6–10","11+"]),
     ("n_current","Categories at index",["1","2","3","4","5+"]),
     ("previous_size","Categories in preceding report",["1","2","3","4","5+"]),
     ("since_prior","Years since preceding report",["1","2","3","4–5","6+"]),
     ("prior_count","Earlier coded reports",["0","1–2","3–5","6–10","11+"]),
     ("shrink_avg","Mean transition score quintile",["Q1","Q2","Q3","Q4","Q5"])]):
        a=axes[i];head(a,chr(97+i)+"   "+title)
        q=dd[dd.feature==k]
        for name,c,m,t in [("predicted",rust,"o","Forecast"),("observed",teal,"s","Observed")]:
            a.plot(range(5),q[name],marker=m,color=c,label=t,ls="--" if m=="s" else "-")
        a.set_xticks(range(5),[f"{u}\n{int(e)}/{int(n)}" for u,e,n in zip(ticks,q.events,q.n)],fontsize=6.35)
        a.margins(x=.1);grid(a,"y",True);a.set_ylim(0,max(q.predicted.max(),q.observed.max())*1.25)
        if not i:a.legend(loc="upper left")
    finish(z,"FigureS2",True)
def supp3():
    z=fig(5.85);gs=z.add_gridspec(1,3,width_ratios=[1,1,1])
    q=read(F/"S3_by_category.csv")
    d=read(T/"S21_development_to_test.csv").query('model==@locked').set_index("target").loc[q.target]
    for j,title in enumerate(["a   Addition rate","b   Average precision","c   Top-three review"]):
        a=z.add_subplot(gs[0,j]);head(a,title)
        index(a,[f"{r.target}  {label[r.target]} ({r.events})" if not j else r.target for r in q.itertuples()])
        if j==0:groups=[(d.fit_rate,blue,"Fit"),(d.prevalence,teal,"Test")]
        elif j==1:groups=[(q[m],colors[m],m) for m in [locked,"DTNP",FT]]
        else:groups=[(q.selection,grey,"Selected"),(q.recall,rust,"Recall")]
        for i,(v,c,k) in enumerate(groups):
            a.scatter(v,np.arange(len(q))+(i-(len(groups)-1)/2)*.21,c=c,marker=["s","o","^"][i],label=k,s=18,zorder=3)
        grid(a,"x",j!=1);a.set_xlim(-.025 if j==2 else -.009,1.08 if j==2 else max(max(v) for v,_,_ in groups)*1.12)
        a.xaxis.set_major_locator(MaxNLocator(3));keys(a,1,-.08)
    finish(z,"FigureS3",True)
def supp4():
    z=fig(5.75);axes=z.subplots(2,2).ravel();a=axes[0]
    head(a,"a   Average forecast and observed rate")
    q=read(F/"S4_temporal.csv")
    a.axvspan(2.5,4.5,color="#eff3f5")
    for f,c,k,v in [("mean_p",rust,"o","Forecast"),("prevalence",teal,"s","Observed")]:
        a.scatter(range(len(q)),q[f],color=c,marker=k,label=v,zorder=3)
    a.set_xticks(range(len(q)),q.period,rotation=25);a.set_ylim(0,.116);grid(a,"y",True);a.legend(ncol=2,loc="upper center")
    a=axes[1];head(a,"b   Temporal calibration")
    d=read(T/"S17_calibration.csv").query('task=="A"')
    a.plot([0,.18],[0,.18],ls="--",color=grey,lw=.8)
    for i,k in enumerate([HF,locked,FT]):
        b=d[d.model==k];a.scatter(b.mean_p,b.observed,color=colors[k],marker=["s","o","^"][i],label=k,s=16)
    a.set(xlim=(0,.18),ylim=(0,.18),xlabel="Forecast",ylabel="Observed");grid(a,"y",True)
    a.xaxis.set_major_formatter(PercentFormatter(1,decimals=0));a.legend(loc="upper left",fontsize=6.6)
    d=read(X/"global_feature_importance.csv").query("unit=='probability'").head(8)
    a=axes[2];head(a,"c   DTNP attribution")
    labels={"year":"Year","age":"Age","prior_count":"Past reports","static_mean":"Mean overlap","static_max":"Max. overlap",
           "n_current":"Current count","since_prior":"Previous gap","mean_transition_excess":"Mean excess",
           "max_transition_excess":"Max. excess","base_rate":"Category rate","prior_share":"Prior share"}
    index(a,[labels.get(k,label.get(k,k)) for k in d.feature])
    a.barh(range(len(d)),d.mean_abs_SHAP,color=purple,height=.56);grid(a,"x");a.set_xlabel("Mean |TreeSHAP| (probability)")
    a=axes[3];head(a,"d   Group contributions by task")
    d=read(X/"feature_group_importance.csv").query('unit=="log odds"').pivot(index="group",columns="task",values="mean_abs_sum")
    d.columns=["Addition","State","Persist"]
    im=heat(a,d,0,d.max().max(),"Blues",6.7);a.tick_params(axis="x",labelrotation=0)
    z.colorbar(im,ax=a,fraction=.048,pad=.02)
    finish(z,"FigureS4",True)
def overview():
    pics=sorted(G.glob("*.png"))+sorted(S.glob("*.png"))
    sheet=Image.new("RGB",(1512,((len(pics)+2)//3)*516),"#dae1e6")
    pen=ImageDraw.Draw(sheet)
    for j,p in enumerate(pics):
        im=Image.open(p).convert("RGB");im.thumbnail((501,494))
        x=j%3*504;y=j//3*516
        sheet.paste(im,(x+(504-im.width)//2,y+(494-im.height)//2))
        pen.text((x+8,y+495),p.stem,fill="#0b2936")
    sheet.save(R/"final_figure_index.jpg",quality=89)
def run():
    for fun in [first,second,third,fourth,fifth,sixth,seventh,supp1,supp2,supp3,supp4]:fun()
    overview()
if __name__=="__main__":run()
