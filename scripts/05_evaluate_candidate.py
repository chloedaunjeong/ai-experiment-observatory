"""Select a validation-qualified candidate and write analysis/gate artifacts."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from observatory import config
from observatory.data import load_splits
from observatory.features import split_xy


def main() -> None:
    mlflow.set_tracking_uri(config.tracking_uri())
    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME])

    if runs.empty:
        raise SystemExit("No MLflow runs found. Run the experiments first.")

    candidates = runs[
        (runs["tags.role"] == "candidate")
        & (runs["status"] == "FINISHED")
        & (runs["metrics.leakage_flag"].fillna(1) == 0)
    ].copy()

    if candidates.empty:
        raise SystemExit("No completed, non-leaky candidate runs found.")

    threshold = config.MIN_VALIDATION_RECALL
    qualified = candidates[candidates["metrics.val_recall"] >= threshold]

    if not qualified.empty:
        selected = qualified.sort_values(
            ["metrics.val_f1", "metrics.val_recall"], ascending=False
        ).iloc[0]
        passed = True
        rule = "Highest validation F1 among non-leaky candidates meeting the recall gate."
    else:
        selected = candidates.sort_values(
            ["metrics.val_f1", "metrics.val_recall"], ascending=False
        ).iloc[0]
        passed = False
        rule = "No candidate met the recall gate; highest-F1 candidate shown for diagnosis."

    model = mlflow.sklearn.load_model(f"runs:/{selected['run_id']}/model")

    parts, manifest = load_splits()
    X_val, y_val = split_xy(parts["validation"], include_leaky=False)
    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)
    y_true = y_val.astype(int).to_numpy()

    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    )
    recall = float(recall_score(y_true, predictions, zero_division=0))
    precision = float(precision_score(y_true, predictions, zero_division=0))
    f1 = float(f1_score(y_true, predictions, zero_division=0))

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    obs_run_id = str(selected["tags.observatory_run_id"])
    algorithm = str(selected["tags.algorithm"])

    analysis = {
        "evaluation_split": "validation",
        "test_split_used": False,
        "dataset_sha256": manifest["sha256"],
        "split_sha256": manifest["split_sha256"],
        "observatory_run_id": obs_run_id,
        "mlflow_run_id": str(selected["run_id"]),
        "algorithm": algorithm,
        "threshold": 0.5,
        "metrics": {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
        },
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "errors": {
            "false_positives": fp,
            "false_negatives": fn,
            "total_misclassified": fp + fn,
        },
        "selection_rule": rule,
        "interpretation": (
            "False negatives are positive cases the model missed; "
            "false positives are negative cases the model flagged."
        ),
    }

    gate = {
        "run_id": obs_run_id,
        "mlflow_run_id": str(selected["run_id"]),
        "metric": "val_recall",
        "threshold": float(threshold),
        "value": round(recall, 4),
        "passed": bool(passed and recall >= threshold),
        "algorithm": algorithm,
        "selection_rule": rule,
        "decided_at": datetime.now(timezone.utc).isoformat(),
    }

    (config.OUTPUT_DIR / "error_analysis.json").write_text(
        json.dumps(analysis, indent=2) + "\n"
    )
    (config.OUTPUT_DIR / "quality_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n"
    )

    print(f"Selected: {algorithm} · run {obs_run_id}")
    print(f"Validation recall: {recall:.4f} (gate: {threshold:.2f})")
    print(f"Gate passed: {gate['passed']}")
    print("Wrote outputs/error_analysis.json and outputs/quality_gate.json")


if __name__ == "__main__":
    main()