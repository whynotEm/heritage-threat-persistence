"""One output policy for all saved plotting recipes."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

def coordinates(d,name):
    x=d[d.model.eq(name)]
    return [v for k in ("ROC","PR","calibration") for v in x[x.curve.eq(k)][["x","y"]].values.T]

def save(fig,key,supp=False):
    if not key.startswith(options.figure+"_") and key!=options.figure:
        plt.close(fig)
        return
    if options.scale!=1:
        fig.set_size_inches(fig.get_size_inches()*options.scale)
    if options.font:
        from matplotlib.text import Text
        for item in fig.findobj(Text):
            item.set_fontfamily(options.font)
    fig.canvas.draw()
    axes=[a for a in fig.axes if a.get_label()!="<colorbar>"]
    directory=options.out
    directory.mkdir(parents=True,exist_ok=True)
    tag=key
    box="tight"
    if options.panel:
        index=options.panel-1
        if not 0<=index<len(axes):raise SystemExit(f"Use --panel 1 to {len(axes)} in axes creation order")
        keep=[axes[index]]
        for a in fig.axes:
            parents=getattr(a,"_colorbar_info",{}).get("parents",[])
            if axes[index] in parents:keep.append(a)
        fig.set_layout_engine("none")
        for a in fig.axes:a.set_visible(a in keep)
        for obj in [*fig.texts,*fig.legends]:obj.set_visible(False)
        fig.canvas.draw()
        r=fig.canvas.get_renderer()
        box=Bbox.union([a.get_tightbbox(r) for a in keep]).transformed(fig.dpi_scale_trans.inverted()).padded(.075)
        tag+=f"_panel{index+1}"
    for ext in (["pdf","png"] if options.format=="both" else [options.format]):
        dest=directory/(tag+"."+ext)
        fig.savefig(dest,bbox_inches=box,pad_inches=.1,dpi=options.dpi,facecolor="white")
        print(dest)
    print("Axes",len(axes))
    plt.close(fig)
