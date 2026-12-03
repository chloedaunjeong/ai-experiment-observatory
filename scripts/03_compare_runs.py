"""Step 3: pull every run back out of MLflow and summarise the experiment.

Prints, in this order: the experiment status (AI/ML layer), the run table,
and the compute summary (compute layer). Writes outputs/runs.csv,
outputs/experiment_status.json, outputs/compute_summary.json, and refreshes the
status block at the top of README.md (skip that with --no-readme).
Costs are ESTIMATES priced on the reference instance in observatory/config.py.
"""
import argparse
import json
import sys
from pathlib import Path

import mlflow
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from observatory import config  # noqa: E402
from observatory.costs import compute_summary  # noqa: E402
from observatory.status import as_markdown, experiment_status, update_readme  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--no-readme", action="store_true", help="do not rewrite the README status block")
args = p.parse_args()

mlflow.set_tracking_uri(config.tracking_uri())
runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME])
if runs.empty:
    sys.exit("No runs yet. Run scripts/02_run_experiments.py first.")

cols = {
    "tags.observatory_run_id": "run",
    "tags.algorithm": "algorithm",
    "tags.role": "role",
    "tags.config_key": "config_key",
    "status": "status",
    "metrics.val_recall": "recall",
    "metrics.val_precision": "precision",
    "metrics.val_f1": "f1",
    "metrics.val_roc_auc": "roc_auc",
    "metrics.val_accuracy": "accuracy",
    "metrics.leakage_flag": "leak",
    "metrics.train_duration_s": "train_s",
    "metrics.inference_duration_s": "infer_s",
    "metrics.cpu_time_s": "cpu_s",
    "metrics.cpu_percent_avg": "cpu_pct",
    "metrics.memory_rss_peak_mb": "peak_mb",
    "metrics.model_size_mb": "model_mb",
    "metrics.est_cost_usd": "est_cost_usd",
    "metrics.run_failed": "failed",
}
table = runs[[c for c in cols if c in runs]].rename(columns=cols)
for col in cols.values():  # older runs may lack the newer columns
    if col not in table:
        table[col] = pd.NA
table["failed"] = table["failed"].fillna((table["status"] == "FAILED").astype(int))
table = table.sort_values("roc_auc", ascending=False)

summary = compute_summary(table)
status = experiment_status(table, summary)
block = as_markdown(status, summary)
config.OUTPUT_DIR.mkdir(exist_ok=True)
table.to_csv(config.OUTPUT_DIR / "runs.csv", index=False)
(config.OUTPUT_DIR / "compute_summary.json").write_text(json.dumps(summary, indent=2))
(config.OUTPUT_DIR / "experiment_status.json").write_text(json.dumps(status, indent=2))
(config.OUTPUT_DIR / "experiment_status.md").write_text(block + "\n")

print("Experiment status (AI/ML layer)\n")
print(block)
print()
pd.set_option("display.width", 200)
print(table.drop(columns=["status", "config_key"]).to_string(index=False))
print("\nCompute summary (costs are ESTIMATES on " + summary["cost_reference"] + f" at ${summary['usd_per_hour']}/h)")
print(f"  runs: {summary['runs_total']}, failed: {summary['runs_failed']} (failed run rate {summary['failed_run_rate']:.0%})")
print(f"  training time: {summary['train_time_total_s']} s, CPU time: {summary['cpu_time_total_s']} s, peak memory: {summary['peak_memory_max_mb']} MB")
print(f"  model storage: {summary['model_size_total_mb']} MB")
print(f"  estimated cost: ${summary['est_cost_total_usd']:.6f} of ${summary['budget_usd']} budget ({summary['budget_consumed_pct']}% consumed)")

if not args.no_readme and update_readme(config.ROOT / "README.md", block):
    print("\nREADME.md status block updated.")
