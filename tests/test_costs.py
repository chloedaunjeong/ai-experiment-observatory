import pandas as pd
import pytest

from observatory import config
from observatory.costs import compute_summary, estimate_cost_usd


def test_cost_is_time_times_hourly_rate():
    assert estimate_cost_usd(3600, usd_per_hour=0.096) == pytest.approx(0.096)
    assert estimate_cost_usd(0) == 0
    assert estimate_cost_usd(1800) == pytest.approx(config.COST_REFERENCE["usd_per_hour"] / 2)


def test_summary_counts_failures_and_budget():
    runs = pd.DataFrame(
        {
            "failed": [0, 0, 1, 0],
            "train_s": [10.0, 20.0, 1.0, 9.0],
            "infer_s": [0.1, 0.2, None, 0.1],
            "cpu_s": [15.0, 30.0, 1.0, 12.0],
            "peak_mb": [300.0, 450.0, None, 320.0],
            "model_mb": [0.1, 5.0, None, 0.2],
            "est_cost_usd": [0.01, 0.02, 0.001, 0.009],
        }
    )
    s = compute_summary(runs, budget_usd=0.08)
    assert s["runs_total"] == 4 and s["runs_failed"] == 1
    assert s["failed_run_rate"] == 0.25
    assert s["est_cost_total_usd"] == pytest.approx(0.04)
    assert s["budget_consumed_pct"] == pytest.approx(50.0)
    assert s["peak_memory_max_mb"] == 450.0
    assert s["cost_label"] == "estimate"


def test_status_is_computed_from_runs(tmp_path):
    from observatory.experiments import BASELINE, CANDIDATES
    from observatory.status import as_markdown, experiment_status, update_readme
    from observatory.train import config_key

    c1, c2 = CANDIDATES[0], CANDIDATES[1]
    runs = pd.DataFrame(
        {
            "run": ["b", "c1", "c1again", "c2", "leak", "boom"],
            "config_key": [config_key(*BASELINE), config_key(*c1), config_key(*c1), config_key(*c2), config_key(*c2), config_key(*c2)],
            "role": ["baseline", "candidate", "candidate", "candidate", "leakage", "candidate"],
            "failed": [0, 0, 0, 0, 0, 1],
            "f1": [0.30, 0.45, 0.44, 0.50, 0.90, None],
            "recall": [0.20, 0.60, 0.58, 0.65, 0.95, None],
            "leak": [0, 0, 0, 0, 1, None],
        }
    )
    compute = {"cpu_time_total_s": 12.0, "peak_memory_max_mb": 400.0, "budget_consumed_pct": 3.1,
               "cost_reference": "ref", "usd_per_hour": 0.096, "budget_usd": 0.05}
    s = experiment_status(runs, compute, output_dir=tmp_path)
    assert s["baseline_model"] == "Complete"
    assert s["candidate_models"] == f"2 of {len(CANDIDATES)} tested"
    assert s["best_validation_f1"] == 0.5  # the leakage run is excluded
    assert s["positive_class_recall_of_best"] == 0.65
    assert s["training_runs_completed"] == 5 and s["failed_runs"] == 1
    assert s["error_analysis"] == "Not started" and s["model_selection"] == "Pending"

    readme = tmp_path / "README.md"
    readme.write_text("# T\n<!-- experiment-status:start -->\nold\n<!-- experiment-status:end -->\nrest\n")
    assert update_readme(readme, as_markdown(s, compute))
    text = readme.read_text()
    assert "old" not in text and "2 of" in text and text.endswith("rest\n")
