"""Gate and error analysis on the SYNTHETIC fixture: checks the code, not results."""
import json

import mlflow

from observatory import config, gate
from observatory.data import load_splits
from observatory.train import run_experiment


def _runs():
    mlflow.set_tracking_uri(config.tracking_uri())
    return mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME])


def test_gate_contract_and_outputs(project):
    run_experiment("logistic_regression", {"C": 1.0}, role="baseline")
    run_experiment("logistic_regression", {"C": 1.0, "class_weight": "balanced"})
    run_experiment("logistic_regression", {"C": 1.0}, include_leaky=True, role="leakage")
    runs = _runs()
    table = gate.candidate_table(runs)
    assert len(table) == 2  # the leakage run is excluded
    _, manifest = load_splits()
    rec = gate.decide(table, manifest)
    for key, typ in [("run_id", str), ("metric", str), ("threshold", float), ("value", float),
                     ("passed", bool), ("decided_at", str)]:
        assert isinstance(rec[key], typ), key
    assert rec["passed"] == (rec["value"] >= rec["threshold"])
    assert rec["data_source"] == "synthetic"
    passing = table[table["passes_gate"]]
    expected = (passing if not passing.empty else table).iloc[0]["observatory_run_id"]
    assert rec["run_id"] == expected
    errors = gate.error_analysis(rec["mlflow_run_id"])
    cm = errors["confusion_matrix"]
    assert cm["tp"] + cm["fn"] + cm["fp"] + cm["tn"] == len(load_splits()[0]["validation"])
    path = gate.write_outputs(rec, table, errors, output_dir=project / "outputs")
    assert json.loads(path.read_text())["run_id"] == rec["run_id"]
    assert (project / "outputs" / "error_analysis.json").exists()
    assert (project / "outputs" / "events" / "gate.jsonl").read_text().count("\n") == 1


def test_failed_gate_when_threshold_not_met(project):
    run_experiment("logistic_regression", {"C": 1.0}, role="baseline")
    strict = {**config.QUALITY_GATE, "threshold": 1.01}
    table = gate.candidate_table(_runs(), strict)
    rec = gate.decide(table, load_splits()[1], strict)
    assert rec["passed"] is False and rec["runs_passing_gate"] == 0


def test_data_source_label():
    assert gate.data_source({"source": "synthetic test fixture"}) == "synthetic"
    real = {"source": "/x.csv", "rows": 41188, "file": config.CSV_NAME}
    assert gate.data_source({**real, "sha256": config.UCI_SHA256}) == "uci"
    # Same row count and file name, different contents: not the UCI file.
    assert gate.data_source({**real, "sha256": "0" * 64}) == "unverified"
    assert gate.data_source(real) == "unverified"  # no hash recorded


def test_rule_a_prefers_best_f1_among_runs_that_pass():
    import pandas as pd
    table = pd.DataFrame({
        "observatory_run_id": ["hi_f1_fails", "passes_lower_f1", "passes_lowest_f1"],
        "mlflow_run_id": ["m1", "m2", "m3"], "algorithm": ["rf", "rf", "lr"], "config_key": ["a", "b", "c"],
        "val_recall": [0.57, 0.60, 0.61], "val_precision": [0.42, 0.35, 0.34], "val_f1": [0.48, 0.44, 0.43],
        "passes_gate": [False, True, True],
    })
    rec = gate.decide(table, {"sha256": "x", "source": "synthetic"})
    assert rec["run_id"] == "passes_lower_f1" and rec["passed"] is True
    assert rec["runs_passing_gate"] == 2
