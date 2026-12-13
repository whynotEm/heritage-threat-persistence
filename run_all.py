"""Run from a virtual environment on the remote Linux server."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

if __name__ == "__main__":
    if not sys.platform.startswith("linux") or "microsoft" in os.uname().release.lower():
        raise SystemExit("Run this project on the remote Linux server.")
    os.chdir(ROOT)
    for folder in ("data", "results", "figures", "tables", "reports", ".cache"):
        Path(folder).mkdir(exist_ok=True)
    os.environ["MPLCONFIGDIR"] = str(ROOT / ".cache/matplotlib")
    os.environ["XDG_CACHE_HOME"] = str(ROOT / ".cache")
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["OPENBLAS_NUM_THREADS"] = os.environ["OMP_NUM_THREADS"] = "1"
    from importlib.metadata import version
    from scripts.sources import load_reports
    from scripts.analysis import make_panel, describe, evaluate, HOLDOUT
    from scripts.coverage import coverage

    packages = [s.split(">=")[0] for s in Path("requirements.txt").read_text().splitlines() if s]
    Path("results/versions.txt").write_text(
        "Python " + sys.version + "\n" + "".join(f"{p}=={version(p)}\n" for p in packages))
    coverage()
    reports, sites = load_reports()
    panel, pairs, counts = make_panel(reports, sites)
    networks = describe(panel, pairs)
    scores, test, effects = evaluate(panel, pairs)
    evaluate(panel, pairs, HOLDOUT)
    from scripts.plots import draw
    draw(panel, pairs, counts, networks, scores, test, effects)
