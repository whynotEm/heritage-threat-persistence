"""Download attributes only from Historic England open GIS services."""
import pandas as pd
import requests,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
BASE="https://services-eu1.arcgis.com/ZOdPfBS3aqqDYPUQ/arcgis/rest/services/"
NAMES=["Heritage_at_Risk_2016","HeritageAtRiskRegister_2017","Heritage_at_Risk_Register_2018","Historic_England_Heritage_at_Risk_Register_2019","Historic_England_Heritage_at_Risk_Register_2020","HAR_2021_OTHR","Historic_England_Heritage_at_Risk_Register_2022","Historic_England_Heritage_at_Risk_Register_2023","Historic_England_Heritage_at_Risk_Register_2024","HAR_2025_OTHR_WGS84","HAR_2026_OTHR_WGS84"]
ROOT=Path(__file__).resolve().parents[1]/"external_validation"
RAW=ROOT/"raw"
RAW.mkdir(exist_ok=True,parents=True)

def query(url,**kwargs):
    for i in range(2):
        try:
            r=requests.get(url+"/query",params=dict(f="json",where="1=1",returnGeometry="false",**kwargs),timeout=40)
            r.raise_for_status()
            d=r.json()
            if "error" in d: raise ValueError(d['error'])
            return d
        except (ValueError,requests.RequestException):
            if i:raise
            time.sleep(2)

def get(y):
    name=NAMES[y-2016] if y else "National_Heritage_List_for_England_NHLE_v02_VIEW"
    url=BASE+name+"/FeatureServer/"+("0" if y else "6")
    oid="FID" if y else "OBJECTID"
    fields=(["Assessment","ArticleA_1","Assessme_2"] if y in [2019,2020] else
           ["List_Entry","HeritageCa","Risk_Metho"]) if y else ["ListEntry","SchedDate"]
    dest=RAW/(f"HAR_{y}.csv" if y else "NHLE_scheduled.csv")
    if not dest.exists():
        n=query(url,returnCountOnly="true")["count"]
        rows=[]
        while len(rows)<n:
            r=query(url,outFields=",".join([oid]+fields),orderByFields=oid,
                    resultOffset=len(rows),resultRecordCount=2000)
            if not r.get("features"): raise ValueError((y,len(rows),n))
            rows.extend(e["attributes"] for e in r["features"])
        b=pd.DataFrame(rows)
        assert len(b)==n and b[oid].is_unique
        b=b[fields]
        b.columns=["id","category","assessment"] if y else ["id","date"]
        b.to_csv(dest,index=False)
    b=pd.read_csv(dest)
    print(y,len(b),b.id.nunique(),b.category.value_counts().head(5).to_dict() if y else b.date.isna().sum(),flush=True)
    return dict(year=y or "current",file=dest.name,rows=len(b),source=url,fields=",".join(fields))
if __name__=="__main__":
    with ThreadPoolExecutor(4) as pool:
        info=list(pool.map(get,list(range(2016,2027))+[0]))
    pd.DataFrame(info).to_csv(ROOT/"official_sources.csv",index=False)
