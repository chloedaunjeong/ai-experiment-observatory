"""Step 3: pull every run back out of MLflow into one table (outputs/runs.csv)."""
import sys
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from observatory import config  # noqa: E402

mlflow.set_tracking_uri(config.tracking_uri())
runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME])
if runs.empty:
    sys.exit("No runs yet. Run scripts/02_run_experiments.py first.")

cols = {
    "tags.observatory_run_id": "run",
    "tags.algorithm": "algorithm",
    "metrics.val_recall": "recall",
    "metrics.val_precision": "precision",
    "metrics.val_f1": "f1",
    "metrics.val_roc_auc": "roc_auc",
    "metrics.val_accuracy": "accuracy",
    "metrics.train_duration_s": "train_s",
    "metrics.memory_rss_peak_mb": "peak_mb",
    "metrics.leakage_flag": "leak",
}
table = runs[[c for c in cols if c in runs]].rename(columns=cols).sort_values("roc_auc", ascending=False)
config.OUTPUT_DIR.mkdir(exist_ok=True)
table.to_csv(config.OUTPUT_DIR / "runs.csv", index=False)
print(table.to_string(index=False))
