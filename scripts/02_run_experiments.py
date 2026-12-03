"""Step 2: train models and log each run to MLflow.

    python scripts/02_run_experiments.py --first-three   # milestone 1
    python scripts/02_run_experiments.py --grid          # all 12 honest runs
    python scripts/02_run_experiments.py --leakage       # the deliberate leakage run
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from observatory.experiments import BASELINE, FIRST_THREE, GRID, LEAKAGE_RUN  # noqa: E402
from observatory.train import run_experiment  # noqa: E402

p = argparse.ArgumentParser()
g = p.add_mutually_exclusive_group(required=True)
g.add_argument("--first-three", action="store_true")
g.add_argument("--grid", action="store_true")
g.add_argument("--leakage", action="store_true")
args = p.parse_args()

if args.leakage:
    algo, params = LEAKAGE_RUN
    run_experiment(algo, params, include_leaky=True, note="deliberate leakage run: includes call duration", role="leakage")
else:
    results = [
        run_experiment(algo, params, role="baseline" if (algo, params) == BASELINE else "candidate")
        for algo, params in (FIRST_THREE if args.first_three else GRID)
    ]
    failed = sum(r["failed"] for r in results)
    print(f"\n{len(results)} runs, {failed} failed (failed run rate {failed / len(results):.0%}).")
