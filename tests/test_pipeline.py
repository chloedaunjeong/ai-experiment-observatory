import json

import pandas as pd
import pytest


def test_split_is_stratified_and_complete(project):
    from observatory import data

    parts, manifest = data.load_splits()
    total = sum(len(p) for p in parts.values())
    assert total == manifest["rows"]
    assert set(parts["train"].index).isdisjoint(parts["test"].index)
    rates = [(p["y"] == "yes").mean() for p in parts.values()]
    assert max(rates) - min(rates) < 0.03


def test_split_is_reproducible(project):
    from observatory import data

    first = json.loads(data.MANIFEST_PATH.read_text())["split_sha256"]
    data.make_split()
    assert json.loads(data.MANIFEST_PATH.read_text())["split_sha256"] == first


def test_changed_snapshot_is_refused(project):
    from observatory import data

    with open(data.SNAPSHOT_CSV, "a") as f:
        f.write("tampered\n")
    with pytest.raises(RuntimeError, match="Snapshot changed"):
        data.load_splits()


def test_honest_run_is_not_flagged_and_leaky_run_is(project):
    from observatory.train import run_experiment

    honest = run_experiment("logistic_regression", {"C": 1.0})
    leaky = run_experiment("hist_gradient_boosting", {"max_iter": 50}, include_leaky=True)
    assert honest["leakage_flag"] is False
    assert leaky["leakage_flag"] is True
    assert "duration" in leaky["leakage_reasons"]
    for key in ("val_recall", "val_roc_auc", "train_duration_s", "memory_rss_peak_mb"):
        assert key in honest


def test_preprocessing_ignores_validation_rows(project):
    """The scaler must be fit on training rows only."""
    from observatory import data
    from observatory.features import build_preprocessor, split_xy

    parts, _ = data.load_splits()
    X_tr, _ = split_xy(parts["train"])
    prep = build_preprocessor(X_tr).fit(X_tr)
    scaler = prep.named_transformers_["num"]
    assert scaler.mean_[0] == pytest.approx(X_tr["age"].mean())


def test_run_logs_compute_storage_and_cost(project):
    from observatory.train import run_experiment

    r = run_experiment("logistic_regression", {"C": 1.0})
    assert r["failed"] is False
    assert r["cpu_time_s"] >= 0 and r["train_duration_s"] > 0
    assert r["model_size_mb"] > 0 and r["dataset_size_mb"] > 0
    assert r["inference_rows"] > 0
    assert r["est_cost_usd"] == pytest.approx(r["est_train_cost_usd"] + r["est_inference_cost_usd"], abs=1e-7)


def test_failed_run_is_recorded_not_raised(project):
    import mlflow

    from observatory import config
    from observatory.train import run_experiment

    bad = run_experiment("logistic_regression", {"C": -1.0})  # invalid: C must be > 0
    good = run_experiment("logistic_regression", {"C": 1.0})
    assert bad["failed"] is True and "C" in bad["error"]
    assert good["failed"] is False
    mlflow.set_tracking_uri(config.tracking_uri())
    runs = mlflow.search_runs(experiment_names=[config.EXPERIMENT_NAME])
    assert sorted(runs["status"]) == ["FAILED", "FINISHED"]
    assert runs["metrics.run_failed"].sum() == 1
