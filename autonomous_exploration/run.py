"""Execute in the existing remote Linux project, from this subdirectory."""
import os,sys,time,json,resource
from pathlib import Path
if not sys.platform.startswith("linux") or "microsoft" in os.uname().release.lower():
    raise SystemExit("Use the designated remote Linux host")
os.chdir(Path(__file__).resolve().parent)
sys.path.insert(0,str(Path.cwd().parent))
for var in ["OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"]:
    os.environ[var]="1"
os.environ.update(CUDA_VISIBLE_DEVICES="",MPLBACKEND="Agg",PYTHONDONTWRITEBYTECODE="1")
sys.dont_write_bytecode=True
for var,rel in {"TMPDIR":"tmp","XDG_CACHE_HOME":"cache","MPLCONFIGDIR":"cache/matplotlib"}.items():
    loc=Path("../.runtime").resolve()/rel
    loc.mkdir(exist_ok=True,parents=True)
    os.environ[var]=str(loc)
for d in ["tables","results","figures"]:
    Path(d).mkdir(exist_ok=True)

def execute(stage):
    start=time.perf_counter()
    cpu=time.process_time()
    if stage=="describe":
        from heritage import describe
        describe()
    elif stage=="develop":
        from forecast import develop
        develop()
    elif stage=="evaluate":
        from evaluate_locked import evaluate
        evaluate()
    elif stage=="report":
        from diagnostics import diagnostics
        from visuals import figures
        diagnostics()
        figures()
    else:
        raise ValueError(stage)
    rec=dict(elapsed_s=round(time.perf_counter()-start,3),cpu_s=round(time.process_time()-cpu,3),
             peak_process_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,2))
    Path(f"tables/{stage}_resources.json").write_text(json.dumps(rec))
    print(stage,rec,flush=True)

if __name__=="__main__":
    stages=sys.argv[1:] or ["describe","develop","evaluate","report"]
    for s in stages:
        if s!="report" and Path(f"tables/{s}_resources.json").exists():
            print(s,"already completed");continue
        execute(s)
