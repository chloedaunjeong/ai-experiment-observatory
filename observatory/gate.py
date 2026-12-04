"""Model selection, quality gate and error analysis.

Reads finished runs from MLflow, recommends one candidate, checks it against the
agreed gate, and explains where it fails. Writes:

  outputs/gate_candidates.csv   every honest run, and whether it would pass the gate
  outputs/error_analysis.json   confusion matrix and recall by segment for the pick
  outputs/quality_gate.json     the gate result that AI DeliveryGuard reads
  outputs/events/gate.jsonl     the same result as a Splunk event

Validation split only. The test split is scored once, separately, for the
final pick. A pass is evidence that the model meets the agreed bar, not a
release decision.
"""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd

from . import config
from .data import load_splits
from .features import split_xy

SEGMENT_COLUMNS = ["contact", "poutcome", "month", "job", "age_band"]


def honest_runs(runs: pd.DataFrame) -> pd.DataFrame:
    """MLflow search_runs frame -> finished runs that are not the leakage run."""
    if runs.empty:
        return runs
    df = runs.copy()
    finished = df["status"] == "FINISHED"
    failed = df.get("metrics.run_failed", pd.Series(0, index=df.index)).fillna(0) == 1
    leak = df.get("metrics.leakage_flag", pd.Series(0, index=df.index)).fillna(0) == 1
    role = df.get("tags.role", pd.Series("", index=df.index)).fillna("")
    return df[finished & ~failed & ~leak & (role != "leakage")]


def candidate_table(runs: pd.DataFrame, gate: dict | None = None) -> pd.DataFrame:
    gate = gate or config.QUALITY_GATE
    df = honest_runs(runs)
    metric_col = f"metrics.{gate['metric']}"
    out = pd.DataFrame(
        {
            "observatory_run_id": df["tags.observatory_run_id"],
            "mlflow_run_id": df["run_id"],
            "role": df.get("tags.role"),
            "algorithm": df["tags.algorithm"],
            "config_key": df.get("tags.config_key"),
            "val_recall": df["metrics.val_recall"],
            "val_precision": df["metrics.val_precision"],
            "val_f1": df["metrics.val_f1"],
            "val_pr_auc": df.get("metrics.val_pr_auc"),
            gate["metric"] + "_vs_gate": df[metric_col] - gate["threshold"],
        }
    )
    out["passes_gate"] = df[metric_col] >= gate["threshold"]
    return out.sort_values("val_f1", ascending=False).reset_index(drop=True)


def _age_band(age: pd.Series) -> pd.Series:
    return pd.cut(age, [0, 29, 39, 49, 59, 200], labels=["<30", "30-39", "40-49", "50-59", "60+"]).astype(str)


def error_analysis(mlflow_run_id: str, threshold: float = 0.5) -> dict:
    """Confusion matrix and recall by segment on the validation split for one run."""
    parts, manifest = load_splits()
    val = parts["validation"].copy()
    X, y = split_xy(val)  # honest runs never use the leaky features
    model = mlflow.sklearn.load_model(f"runs:/{mlflow_run_id}/model")
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= threshold).astype(int)
    y = y.to_numpy()
    tp, fn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 1)).sum())
    fp, tn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 0)).sum())

    val["age_band"] = _age_band(val["age"]) if "age" in val else "n/a"
    val["_y"], val["_pred"] = y, pred
    segments = []
    for col in SEGMENT_COLUMNS:
        if col not in val:
            continue
        pos = val[val["_y"] == 1]
        for value, g in pos.groupby(col, observed=True):
            if len(g) < 20:  # too few "yes" clients to say anything
                continue
            segments.append(
                {
                    "feature": col,
                    "value": str(value),
                    "yes_clients": int(len(g)),
                    "missed": int((g["_pred"] == 0).sum()),
                    "recall": round(float((g["_pred"] == 1).mean()), 4),
                }
            )
    overall_recall = tp / (tp + fn) if (tp + fn) else 0.0
    weakest = sorted(segments, key=lambda s: s["recall"])[:5]
    return {
        "mlflow_run_id": mlflow_run_id,
        "split": "validation",
        "decision_threshold": threshold,
        "dataset_sha256": manifest["sha256"],
        "confusion_matrix": {"tp": tp, "fn": fn, "fp": fp, "tn": tn},
        "recall": round(overall_recall, 4),
        "precision": round(tp / (tp + fp), 4) if (tp + fp) else 0.0,
        "calls_per_subscriber_found": round((tp + fp) / tp, 2) if tp else None,
        "segments_min_yes_clients": 20,
        "recall_by_segment": segments,
        "weakest_segments": weakest,
    }


def decide(table: pd.DataFrame, manifest: dict, gate: dict | None = None) -> dict:
    """Pick the recommended candidate and build the quality_gate.json record."""
    gate = gate or config.QUALITY_GATE
    if table.empty:
        raise ValueError("No finished runs without leakage. Run scripts/02_run_experiments.py first.")
    # Rule A (decision D6): the gate is a requirement. Among runs that reach it,
    # pick the best validation F1. If none reach it, report the best-F1 run as a
    # failed gate so the result is never hidden.
    passing = table[table["passes_gate"]]
    pick = passing.iloc[0] if not passing.empty else table.iloc[0]  # both sorted by F1
    value = float(pick[gate["metric"]]) if gate["metric"] in pick else float(pick["val_recall"])
    return {
        # Contract read by AI DeliveryGuard: run_id, metric, threshold, value, passed, decided_at
        "run_id": str(pick["observatory_run_id"]),
        "metric": gate["metric"],
        "threshold": gate["threshold"],
        "value": round(value, 4),
        "passed": bool(value >= gate["threshold"]),
        "decided_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # Extra context (DeliveryGuard may ignore these)
        "event_id": uuid.uuid4().hex,
        "mlflow_run_id": str(pick["mlflow_run_id"]),
        "algorithm": str(pick["algorithm"]),
        "config_key": str(pick["config_key"]),
        "precision": round(float(pick["val_precision"]), 4),
        "f1": round(float(pick["val_f1"]), 4),
        "split": "validation",
        "selection_rule": gate["selection_rule"],
        "threshold_status": gate["threshold_status"],
        "candidates_evaluated": int(len(table)),
        "runs_passing_gate": int(table["passes_gate"].sum()),
        "dataset_sha256": manifest["sha256"],
        "data_source": data_source(manifest),
    }


def data_source(manifest: dict) -> str:
    """"uci" only when the snapshot's SHA-256 matches the known UCI file. Row count
    and file name are not enough: another file could share them. Anything else is
    labelled so that DeliveryGuard never shows it as a real result."""
    source = str(manifest.get("source", "")).lower()
    if "synthetic" in source:
        return "synthetic"
    if str(manifest.get("sha256", "")).lower() == config.UCI_SHA256:
        return "uci"
    return "unverified"


def write_outputs(gate_rec: dict, table: pd.DataFrame, errors: dict | None, output_dir: Path | None = None) -> Path:
    out = Path(output_dir or config.OUTPUT_DIR)
    (out / "events").mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "gate_candidates.csv", index=False)
    if errors is not None:
        (out / "error_analysis.json").write_text(json.dumps(errors, indent=2, default=_jsonable))
    path = out / "quality_gate.json"
    path.write_text(json.dumps(gate_rec, indent=2))
    with open(out / "events" / "gate.jsonl", "a") as f:
        f.write(json.dumps(gate_rec) + "\n")
    return path


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    return str(x)
