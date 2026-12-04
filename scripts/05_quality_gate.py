"""Step 5: recommend a candidate, check the quality gate, explain the errors.

Reads the finished runs in MLflow (from step 2), so run it on your own machine
after real runs. Prints the candidate table and the gate result, and writes
outputs/gate_candidates.csv, outputs/error_analysis.json,
outputs/quality_gate.json (read by AI DeliveryGuard) and outputs/events/gate.jsonl.

The threshold is set in observatory/config.py (QUALITY_GATE). 0.60 is an
illustrative draft until you set it and record why in DECISIONS.md (D6).
"""
import json
import sys
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from observatory import config, gate  # noqa: E402
from observatory.data import load_splits  # noqa: E402

mlflow.set_tracking_uri(config.tracking_uri())
runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME])
if runs.empty:
    sys.exit("No runs yet. Run scripts/02_run_experiments.py first.")

_, manifest = load_splits()
g = config.QUALITY_GATE
table = gate.candidate_table(runs, g)
rec = gate.decide(table, manifest, g)
errors = gate.error_analysis(rec["mlflow_run_id"])
path = gate.write_outputs(rec, table, errors)

print(f"Gate: {g['metric']} >= {g['threshold']}  ({g['threshold_status']})")
print(f"Selection rule: {g['selection_rule']}\n")
print(table[["observatory_run_id", "algorithm", "val_recall", "val_precision", "val_f1", "passes_gate"]].to_string(index=False))
print(
    f"\nRecommended candidate: {rec['algorithm']} (run {rec['run_id']}), "
    f"{g['metric']} {rec['value']} vs threshold {rec['threshold']}: gate {'PASSED' if rec['passed'] else 'FAILED'}."
)
print(f"{rec['runs_passing_gate']} of {rec['candidates_evaluated']} honest runs would pass the gate.")
cm = errors["confusion_matrix"]
print(f"Validation: {cm['tp']} yes-clients found, {cm['fn']} missed, {cm['fp']} false alarms; "
      f"calls per subscriber found: {errors['calls_per_subscriber_found'] or 'n/a (none found)'}.")
print("Weakest segments (recall on yes-clients):")
for s in errors["weakest_segments"]:
    print(f"  {s['feature']}={s['value']}: recall {s['recall']} ({s['missed']} of {s['yes_clients']} missed)")
print(f"\nWrote {path}. Data source: {rec['data_source']}.")
