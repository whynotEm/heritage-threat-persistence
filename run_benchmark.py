"""Execute the supplemental temporal benchmark on a remote Linux CPU."""
import argparse
import os
from pathlib import Path
import sys
from importlib.metadata import version

ROOT=Path(__file__).resolve().parent


def main():
    if not sys.platform.startswith("linux") or "microsoft" in os.uname().release.lower():
        raise SystemExit("Run this project on the remote Linux server.")
    os.chdir(ROOT)
    runtime=ROOT/".runtime"
    if runtime.is_symlink() and not runtime.is_dir():
        runtime=ROOT/".benchmark_runtime"
    for folder in ["cache/huggingface","tmp","cache/matplotlib"]:
        (runtime/folder).mkdir(exist_ok=True,parents=True)
    for var,rel in {"TMPDIR":"tmp","XDG_CACHE_HOME":"cache","HF_HOME":"cache/huggingface",
                    "TORCH_HOME":"cache/torch","MPLCONFIGDIR":"cache/matplotlib",
                    "NUMBA_CACHE_DIR":"cache/numba"}.items():
        os.environ[var]=str(runtime/rel)
    os.environ.update(CUDA_VISIBLE_DEVICES="",MPLBACKEND="Agg",OPENBLAS_NUM_THREADS="1",
                      OMP_NUM_THREADS="1",MKL_NUM_THREADS="1")
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=["classic","deep","select","test","report","all"],default="all")
    ap.add_argument("--fresh",action="store_true",help="Recompute all scores using the same fixed design")
    args=ap.parse_args()
    if args.fresh and args.stage!="all":
        ap.error("Use --fresh only for a complete rerun")
    if not Path("data/prediction_features.csv").exists():
        raise SystemExit("Run python run_all.py first to build the UNESCO longitudinal data.")
    from scripts.benchmark import CLASSIC,DEEP,run,selection,R
    if args.stage in ["all","classic"]:
        run("validation",CLASSIC,fresh=args.fresh)
    if args.stage in ["all","deep"]:
        run("validation",DEEP)
    if args.stage in ["all","select"]:
        selection()
    if args.stage in ["all","test"]:
        run("test",fresh=args.fresh)
    if args.stage in ["all","report"]:
        from scripts.bench_report import report
        pkgs=["numpy","pandas","scipy","scikit-learn","joblib","xgboost-cpu","lightgbm",
              "catboost","matplotlib","torch","tabm","rtdl_num_embeddings","rtdl_revisiting_models",
              "tabicl","huggingface-hub","shap","numba"]
        (R/"versions.txt").write_text("Python "+sys.version+"\n"+"".join(f"{p}=={version(p)}\n" for p in pkgs))
        report()


if __name__=="__main__":
    main()
