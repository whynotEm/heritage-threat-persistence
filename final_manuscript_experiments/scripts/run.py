"""Run in the existing Linux project. Existing stages are reused."""
from pathlib import Path
import os,subprocess,sys
if not sys.platform.startswith("linux") or "microsoft" in os.uname().release.lower():
    raise SystemExit("Use the designated remote Linux CPU host")
d=Path(__file__).resolve().parents[1]
os.chdir(d)
rt=d.parent/".runtime"
os.environ.update(CUDA_VISIBLE_DEVICES="",MPLBACKEND="Agg",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  OMP_NUM_THREADS="1",TMPDIR=str(rt/"tmp"),MPLCONFIGDIR=str(rt/"cache/matplotlib"),
                  XDG_CACHE_HOME=str(rt/"cache"),PYTHONDONTWRITEBYTECODE="1")
stages={"fetch":"external_validation/official_sources.csv","external":"external_validation/external_validation_results.csv",
 "associations":"associated_factors/history_strata.csv","explain":"explainability/network_overlap.csv",
 "tables":"figure_source_data/S4_temporal.csv","draw":"reports/final_figure_index.jpg"}
for name in (sys.argv[1:] or stages):
    mark=stages[name]
    if mark and (d/mark).exists() and len(sys.argv)==1:
        print("Reusing",name,flush=True)
        continue
    subprocess.run([sys.executable,"-u",str(d/"scripts"/(name+".py"))],check=True)
print("Completed.")
