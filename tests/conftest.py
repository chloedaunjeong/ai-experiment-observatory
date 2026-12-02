"""Tests use a small SYNTHETIC table with the same columns as the UCI file.
It only checks that the code works. It is never used for reported results."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture
def synthetic_csv(tmp_path) -> Path:
    rng = np.random.default_rng(0)
    n = 1200
    y = rng.random(n) < 0.12
    df = pd.DataFrame(
        {
            "age": rng.integers(18, 90, n),
            "job": rng.choice(["admin.", "technician", "unknown"], n),
            "marital": rng.choice(["married", "single"], n),
            "education": rng.choice(["university.degree", "basic.9y", "unknown"], n),
            "default": rng.choice(["no", "unknown"], n),
            "housing": rng.choice(["yes", "no"], n),
            "loan": rng.choice(["yes", "no"], n),
            "contact": rng.choice(["cellular", "telephone"], n),
            "month": rng.choice(["may", "jun", "jul"], n),
            "day_of_week": rng.choice(["mon", "tue", "wed"], n),
            # Post-call feature: strongly tied to the outcome, like the real "duration".
            "duration": np.where(y, rng.integers(400, 1500, n), rng.integers(0, 450, n)),
            "campaign": rng.integers(1, 10, n),
            "pdays": np.full(n, 999),
            "previous": rng.integers(0, 3, n),
            "poutcome": rng.choice(["nonexistent", "failure", "success"], n),
            "emp.var.rate": rng.normal(0, 1.5, n).round(1),
            "cons.price.idx": rng.normal(93.5, 0.5, n).round(3),
            "cons.conf.idx": rng.normal(-40, 4, n).round(1),
            "euribor3m": rng.normal(3.5, 1.7, n).round(3),
            "nr.employed": rng.normal(5167, 70, n).round(1),
            "y": np.where(y, "yes", "no"),
        }
    )
    path = tmp_path / "bank-additional-full.csv"
    df.to_csv(path, sep=";", index=False)
    return path


@pytest.fixture
def project(tmp_path, monkeypatch, synthetic_csv):
    """Point every path and the MLflow store at a temp folder."""
    from observatory import config, data

    monkeypatch.setattr(config, "SNAPSHOT_DIR", tmp_path / "snapshot")
    monkeypatch.setattr(data, "MANIFEST_PATH", tmp_path / "snapshot" / "manifest.json")
    monkeypatch.setattr(data, "SNAPSHOT_CSV", tmp_path / "snapshot" / config.CSV_NAME)
    monkeypatch.setattr(data, "SPLIT_CSV", tmp_path / "snapshot" / "split.csv")
    monkeypatch.chdir(tmp_path)  # MLflow writes model files under ./mlruns
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'mlflow.db'}")
    data.freeze_snapshot(synthetic_csv, source="synthetic test fixture")
    data.make_split()
    return tmp_path
