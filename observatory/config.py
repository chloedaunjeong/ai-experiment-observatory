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
