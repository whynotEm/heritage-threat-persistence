"""Use the cultural SOC export and UNESCO's World Heritage List. Never label narratives."""
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

SOC = "https://whc.unesco.org/en/soc/"
XLS = SOC + "?action=list&mode=xls&sitescategory=1"
WHL = "https://data.unesco.org/api/explore/v2.1/catalog/datasets/whc001/exports/json"
DATA = Path("data")
NAMES = ["Development", "Transport", "Utilities", "Pollution", "Biological use",
         "Extraction", "Physical fabric", "Social uses", "Human activities",
         "Climate & weather", "Sudden events", "Invasive species", "Management"]
F = [f"F{i:02}" for i in range(1, 14)]
# The official label dictionary is supplied locally under the source terms.

def fetch(url, **params):
    r = requests.get(url, params=params, timeout=(10, 70))
    if r.status_code in (401, 403, 429) or r.headers.get("cf-mitigated") == "challenge":
        raise RuntimeError(f"Access restricted at {r.url} ({r.status_code}). Stopping.")
    r.raise_for_status()
    with open("results/sources.tsv", "a", encoding="utf-8") as f:
        print(datetime.now(timezone.utc).isoformat(timespec="seconds"), r.url, sep="\t", file=f)
    return r


def world_list():
    path = DATA / "whc001.csv"
    if not path.exists():
        cols = "id_no,name_en,states_names,iso_codes,region,category,date_inscribed,geo_point_2d"
        rows = fetch(WHL, select=cols, lang="en").json()
        def join(v):
            return "|".join(v) if isinstance(v, list) else v
        sites = pd.DataFrame([dict(site_id=int(x["id_no"]), name=x["name_en"],
                                   country=join(x["states_names"]), iso=join(x["iso_codes"]),
                                   region=join(x["region"]), category=x["category"],
                                   inscribed=int(str(x["date_inscribed"])[:4]),
                                   **(x["geo_point_2d"] or {})) for x in rows])
        if not sites.site_id.is_unique or "Cultural" not in set(sites.category):
            raise ValueError("Check WHL identifiers and categories.")
        sites.to_csv(path, index=False)
    return pd.read_csv(path, keep_default_na=False, dtype={"iso": str}, na_values={"lon":[""], "lat":[""]})


def factors():
    path = DATA / "factor_dictionary.csv"
    if not path.exists():
        raise FileNotFoundError("Place the authorised label crosswalk at data/factor_dictionary.csv. See README.")
    return pd.read_csv(path, keep_default_na=False)


def load_reports():
    path = DATA / "WH-SOC-20261213-16-49.xlsx"
    if not path.exists():
        r = fetch(XLS)
        if not r.content.startswith(b"PK"):
            raise ValueError("Expected the UNESCO XLSX export.")
        path.write_bytes(r.content)
    src = pd.read_excel(path, keep_default_na=False, engine="openpyxl")
    src = src.loc[src.Category.eq("C")].copy()
    raw = src.rename(columns={"id_soc":"report_id","id_site":"site_id","Years":"year","Threats":"threats"})
    assert raw.report_id.is_unique and raw.year.notna().all()
    # Historical WHC metadata, from whc.unesco.org/en/list/{1150,1156}/.
    # Both were inscribed in 2004 and later delisted. No threat labels are added.
    sites = world_list()
    for i, iso, lat, lon in [(1150,"GB",53+24/60+24/3600,-(2+59/60+40/3600)),
                             (1156,"DE",51+2/60+24/3600,13+49/60+16/3600)]:
        if i not in set(sites.site_id) and i in set(raw.site_id):
            row = raw.loc[raw.site_id.eq(i)].iloc[0]
            sites.loc[len(sites)] = dict(site_id=i, name=row.Properties, country=row["States Parties"],
                                         iso=iso, region="Europe and North America", category="Cultural",
                                         inscribed=2004, lon=lon, lat=lat)
    if not raw.site_id.isin(sites.loc[sites.category=="Cultural","site_id"]).all():
        raise ValueError("Check unmatched property IDs.")
    vocab = factors()
    lookup = vocab[vocab.factor.isin(F)].set_index("label").factor.to_dict()
    tags = raw.threats.str.split(";").explode().str.strip()
    tags = tags[tags.ne("")]
    if not tags.isin(lookup).all():
        raise ValueError(f"Unknown official labels: {set(tags)-set(lookup)}")
    x = pd.crosstab(tags.index, tags.map(lookup)).reindex(index=raw.index,columns=F,fill_value=0)
    raw[F] = x.gt(0).astype(int).where(x.sum(axis=1).gt(0),axis=0).to_numpy()
    tags.value_counts().rename("occurrences").to_csv("tables/secondary.csv",index_label="label")
    reports = raw[["site_id","year","report_id","threats"]+F].copy()
    reports.to_csv(DATA/"soc_reports.csv",index=False)
    return reports, sites
