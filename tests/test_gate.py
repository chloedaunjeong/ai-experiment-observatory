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
    assert rec["run_id"] == table.iloc[0]["observatory_run_id"]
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
    assert gate.data_source({"source": "/x.csv", "rows": 41188, "file": config.CSV_NAME}) == "uci"
    assert gate.data_source({"source": "/x.csv", "rows": 1200, "file": config.CSV_NAME}) == "unverified"
