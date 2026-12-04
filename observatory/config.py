"""Settings shared by every step. Change them here, not inside scripts."""
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
SNAPSHOT_DIR = DATA_DIR / "snapshot"
OUTPUT_DIR = ROOT / "outputs"

# Official source: UCI Machine Learning Repository, dataset 222 (CC BY 4.0).
UCI_ZIP_URL = "https://archive.ics.uci.edu/static/public/222/bank+marketing.zip"
CSV_NAME = "bank-additional-full.csv"  # 41,188 rows, 20 inputs, target "y"
# SHA-256 of bank-additional-full.csv as downloaded from the UCI page on Dec 4, 2026
# (also in data/snapshot/manifest.json). A file is labelled "uci" only if it matches.
UCI_SHA256 = "74adfc578bf77a7ff4bb1ba4a9f8709d9e3c6907342959c2c8416847e0afb4d8"

TARGET = "y"
POSITIVE_LABEL = "yes"

# "duration" is the length of the sales call. It is only known AFTER the call,
# and the UCI page says it should be dropped for a realistic model.
# The deliberate leakage run adds it back.
LEAKY_FEATURES = ["duration"]

SEED = 42
SPLIT = {"train": 0.70, "validation": 0.15, "test": 0.15}
SPLIT_POLICY = "stratified-random-70-15-15-seed42"

EXPERIMENT_NAME = "bank-marketing-call-campaign"


def tracking_uri() -> str:
    """MLflow store. Defaults to a local SQLite file so runs survive restarts."""
    return os.environ.get("MLFLOW_TRACKING_URI") or f"sqlite:///{ROOT / 'mlflow.db'}"


# --- Compute cost estimate -------------------------------------------------
# This project runs on a laptop, so there is no real cloud bill. To talk about
# cost the way a customer would, every run is priced AS IF it ran on one
# reference cloud instance. These are ESTIMATES, labelled as such everywhere.
# Check the current price on the AWS EC2 on-demand pricing page and update it here.
COST_REFERENCE = {
    "instance": "AWS m5.large (2 vCPU, 8 GiB), Linux, on-demand, us-east-1",
    "usd_per_hour": 0.096,
    "price_checked": "2026-12-03",
    "label": "estimate",
}
# Compute budget for the whole experiment set (estimate, USD).
COMPUTE_BUDGET_USD = 0.05

# --- Quality gate ------------------------------------------------------------
# Selection rule A: the gate is a requirement. Among honest runs that reach it,
# the one with the best validation F1 is recommended; if none do, the best-F1 run
# is reported with a failed gate. 0.60 is an ILLUSTRATIVE DRAFT: set the real value
# after the first validation runs and record why in DECISIONS.md (D6).
QUALITY_GATE = {
    "metric": "val_recall",
    "threshold": 0.60,
    "threshold_status": "illustrative draft (decision D6 pending)",
    "selection_rule": "highest validation F1 among finished runs without leakage that meet the gate (baseline included); if none meet it, the best-F1 run, reported as failed",
}
