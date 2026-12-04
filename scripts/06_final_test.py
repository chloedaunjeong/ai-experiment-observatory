"""One-time final evaluation of the selected model on the held-out test split."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import sys

import mlflow
import mlflow.sklearn
from sklearn.metrics import confusion_matrix

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from observatory import config
from observatory.data import load_splits
from observatory.features import split_xy
from observatory.train import classification_metrics


def main() -> None:
    gate_path = config.OUTPUT_DIR / "quality_gate.json"
    report_path = config.OUTPUT_DIR / "final_test_metrics.json"

    if report_path.exists():
        raise SystemExit(
            "Final test report already exists. Review it instead of rerunning "
            "the held-out evaluation."
        )
    if not gate_path.exists():
        raise SystemExit("Run model selection first; quality_gate.json is missing.")

    gate = json.loads(gate_path.read_text())
    if not gate.get("passed"):
        raise SystemExit("The validation quality gate did not pass.")

    mlflow.set_tracking_uri(config.tracking_uri())
    model_uri = f"runs:/{gate['mlflow_run_id']}/model"
    model = mlflow.sklearn.load_model(model_uri)

    parts, manifest = load_splits()
    X_test, y_test = split_xy(parts["test"], include_leaky=False)
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = (
        int(value)
        for value in confusion_matrix(
            y_test.astype(int), predictions, labels=[0, 1]
        ).ravel()
    )
    metrics = {
        name: round(float(value), 4)
        for name, value in classification_metrics(y_test, probabilities).items()
    }

    report = {
        "evaluation_split": "test",
        "test_split_used": True,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_sha256": manifest["sha256"],
        "split_sha256": manifest["split_sha256"],
        "observatory_run_id": gate["run_id"],
        "mlflow_run_id": gate["mlflow_run_id"],
        "algorithm": gate["algorithm"],
        "decision_threshold": 0.5,
        "validation_gate": {
            "metric": gate["metric"],
            "threshold": gate["threshold"],
            "value": gate["value"],
            "passed": gate["passed"],
        },
        "metrics": metrics,
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
        "note": "Final holdout result; do not use it to tune or select models.",
    }

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n")

    print(f"Final test metrics: {metrics}")
    print(f"Confusion matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")
    print(f"Saved {report_path}")


if __name__ == "__main__":
    main()