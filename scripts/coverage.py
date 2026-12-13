"""Describe the WHL sampling frame independently of SOC availability."""
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from matplotlib.collections import PatchCollection
import pandas as pd

from .sources import DATA, fetch, world_list, factors

LAND = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson"
COLORS = ["#31776f", "#BC602D", "#3B72AB", "#704B90", "#A63858"]


def base(ax):
    p = DATA / "land.geojson"
    if not p.exists():
        r = fetch(LAND)
        if r.json().get("features"):
            p.write_bytes(r.content)
    land = json.loads(p.read_bytes())["features"]
    patches = []
    for item in land:
        geom = item["geometry"]
        polygons = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
        patches.extend(Polygon(rings[0]) for rings in polygons)
    ax.add_collection(PatchCollection(patches, facecolor="#e2e8ea", linewidth=0))
    ax.set(xlim=(-180,180), ylim=(-57,84))
    ax.set_aspect("equal")
    ax.axis("off")


def save(fig, name):
    for ext in ("pdf","png"):
        fig.savefig(f"figures/{name}.{ext}", dpi=320, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def coverage():
    sites = world_list()
    c = sites.loc[sites.category == "Cultural"].copy()
    c["mapped"] = c.lon.notna() & c.lat.notna()
    c["shared"] = c.country.str.contains("|", regex=False)
    totals = c.groupby("region").agg(properties=("site_id","nunique"), geocoded=("mapped","sum"),
                                      multinational=("shared","sum"), earliest=("inscribed","min"),
                                      latest=("inscribed","max"))
    totals["share"] = totals.properties / len(c)
    totals.to_csv("tables/whl_frame.csv")
    print(totals.to_string(), flush=True)
    counts = pd.crosstab(c.inscribed,c.region).reindex(range(c.inscribed.min(),c.inscribed.max()+1),fill_value=0)
    counts.to_csv("tables/whl_inscriptions.csv")
    factors()
    plt.rcParams.update({"font.size":9,"pdf.fonttype":42,"axes.spines.top":False,
                         "axes.spines.right":False,"axes.labelcolor":"#183248","text.color":"#183248"})
    fig = plt.figure(figsize=(10.2,7.6))
    gs = fig.add_gridspec(2,2,height_ratios=(1.68,1),wspace=.37,hspace=.38)
    ax=fig.add_subplot(gs[0,:])
    base(ax)
    for (region,g),color in zip(c.groupby("region"), COLORS):
        ax.scatter(g.lon,g.lat,s=11,alpha=.84,color=color,label=region,edgecolor="white",linewidth=.25)
    ax.legend(loc="upper center", bbox_to_anchor=(.5,0), frameon=False, ncol=3, fontsize=8)
    ax.set_title(f"a   Locations of cultural properties with representative points  ({c.mapped.sum():,} of {len(c):,})",
                 loc="left",fontweight="bold")
    bars = fig.add_subplot(gs[1,0])
    labels = ["Africa","Arab States","Asia & Pacific","Europe & N. America","Latin America\n& Caribbean"]
    pos = list(range(len(totals)))
    rects=bars.barh(pos,totals.properties,color=COLORS,height=.65)
    bars.set_yticks(pos,labels)
    bars.invert_yaxis()
    bars.bar_label(rects,labels=[f"{v}  ({p:.1%})" for v,p in zip(totals.properties,totals.share)],padding=3,fontsize=8)
    bars.set_xlim(0,totals.properties.max()*1.35)
    bars.set_title("b   Properties by UNESCO region",loc="left",fontweight="bold")
    bars.set_xlabel("Properties")
    line=fig.add_subplot(gs[1,1])
    line.stackplot(counts.index,counts.cumsum().T.values,colors=COLORS,alpha=.9)
    line.set(xlim=(counts.index.min(),counts.index.max()),xlabel="Inscription year",ylabel="Cumulative properties")
    line.set_title("c   Inscription years of listed properties",loc="left",fontweight="bold")
    fig.text(.10,-.01,"UNESCO World Heritage List (whc001)  •  Cultural properties only  •  Base map from Natural Earth", fontsize=8)
    fig.text(.10,-.035,"Coverage of the current list. SOC reporting and threat frequency are not shown.",fontsize=8)
    save(fig,"WHL_sampling_frame")


if __name__ == "__main__":
    coverage()
