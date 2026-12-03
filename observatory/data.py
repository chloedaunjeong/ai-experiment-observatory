"""Data layer: download once, freeze a snapshot with a hash and manifest, and split it.

Every run records the snapshot hash and split policy, so anyone can tell
whether two runs used exactly the same data.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config, nettiming

MANIFEST_PATH = config.SNAPSHOT_DIR / "manifest.json"
SNAPSHOT_CSV = config.SNAPSHOT_DIR / config.CSV_NAME
SPLIT_CSV = config.SNAPSHOT_DIR / "split.csv"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _find_csv_in_zip(blob: bytes, name: str) -> bytes | None:
    """The UCI download is a zip that contains more zips. Search all levels."""
    with zipfile.ZipFile(io.BytesIO(blob)) as zf:
        for member in zf.namelist():
            if member.endswith("/" + name) or member == name:
                return zf.read(member)
        for member in zf.namelist():
            if member.endswith(".zip"):
                found = _find_csv_in_zip(zf.read(member), name)
                if found is not None:
                    return found
    return None


def download(url: str = config.UCI_ZIP_URL) -> Path:
    """Download the UCI archive and extract bank-additional-full.csv into data/raw/."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RAW_DIR / config.CSV_NAME
    if out.exists():
        print(f"Already downloaded: {out}")
        return out
    print(f"Downloading {url}")
    timing, blob = nettiming.timed_request(url, purpose="dataset download", timeout=120)
    nettiming.log_event(timing)
    if timing["error"] or timing["status_code"] != 200:
        raise RuntimeError(f"Download failed: status {timing['status_code']}, {timing['error']}")
    print(
        "Network: "
        + ", ".join(f"{p} {timing[p]}" for p in nettiming.PHASES if timing[p] is not None)
        + f", {timing['bytes'] / 2**20:.2f} MB at {timing.get('throughput_mbps')} Mbit/s"
    )
    csv_bytes = _find_csv_in_zip(blob, config.CSV_NAME)
    if csv_bytes is None:
        raise FileNotFoundError(f"{config.CSV_NAME} not found inside {url}")
    out.write_bytes(csv_bytes)
    return out


def load_raw(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep=";")


def freeze_snapshot(raw_path: Path, source: str = config.UCI_ZIP_URL) -> dict:
    """Copy the raw file into data/snapshot/ and write a manifest with its hash."""
    config.SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    SNAPSHOT_CSV.write_bytes(raw_path.read_bytes())
    df = load_raw(SNAPSHOT_CSV)
    manifest = {
        "dataset": "UCI Bank Marketing (bank-additional-full)",
        "source": source,
        "license": "CC BY 4.0",
        "citation": "Moro, S., Rita, P., & Cortez, P. (2014). Bank Marketing. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306",
        "file": config.CSV_NAME,
        "sha256": sha256_of(SNAPSHOT_CSV),
        "rows": int(len(df)),
        "columns": list(df.columns),
        "target": config.TARGET,
        "positive_rate": round(float((df[config.TARGET] == config.POSITIVE_LABEL).mean()), 4),
        "leaky_features": config.LEAKY_FEATURES,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return manifest


def make_split(seed: int = config.SEED) -> pd.DataFrame:
    """Stratified 70/15/15 split on the target, saved as row_id -> split name."""
    df = load_raw(SNAPSHOT_CSV)
    y = df[config.TARGET]
    idx = df.index.to_numpy()
    test_size = config.SPLIT["test"]
    val_share_of_rest = config.SPLIT["validation"] / (1 - test_size)
    rest_idx, test_idx = train_test_split(idx, test_size=test_size, stratify=y, random_state=seed)
    train_idx, val_idx = train_test_split(
        rest_idx, test_size=val_share_of_rest, stratify=y.loc[rest_idx], random_state=seed
    )
    split = pd.Series("train", index=idx, name="split")
    split.loc[val_idx] = "validation"
    split.loc[test_idx] = "test"
    out = split.rename_axis("row_id").reset_index()
    out.to_csv(SPLIT_CSV, index=False)

    manifest = json.loads(MANIFEST_PATH.read_text())
    manifest["split_policy"] = config.SPLIT_POLICY
    manifest["split_counts"] = out["split"].value_counts().to_dict()
    manifest["split_sha256"] = sha256_of(SPLIT_CSV)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2))
    return out


def load_splits() -> tuple[dict[str, pd.DataFrame], dict]:
    """Return {"train": df, "validation": df, "test": df} and the manifest.

    Refuses to run if the snapshot no longer matches its recorded hash.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    actual = sha256_of(SNAPSHOT_CSV)
    if actual != manifest["sha256"]:
        raise RuntimeError(
            f"Snapshot changed: manifest says {manifest['sha256'][:12]}, file is {actual[:12]}. "
            "Re-run scripts/01_get_data.py deliberately if this is a new data version."
        )
    df = load_raw(SNAPSHOT_CSV)
    split = pd.read_csv(SPLIT_CSV).set_index("row_id")["split"]
    parts = {name: df.loc[split[split == name].index] for name in ("train", "validation", "test")}
    return parts, manifest
