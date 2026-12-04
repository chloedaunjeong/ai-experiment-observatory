"""Local API for the selected Observatory model."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any
from uuid import uuid4

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from observatory import config  # noqa: E402
from observatory.data import load_splits  # noqa: E402
from observatory.features import split_xy  # noqa: E402

gate_path = config.OUTPUT_DIR / "quality_gate.json"
if not gate_path.exists():
    raise RuntimeError("quality_gate.json is missing; select a model first.")

gate = json.loads(gate_path.read_text())
if not gate.get("passed"):
    raise RuntimeError("The validation quality gate did not pass.")

mlflow.set_tracking_uri(config.tracking_uri())
model = mlflow.sklearn.load_model(f"runs:/{gate['mlflow_run_id']}/model")

parts, _ = load_splits()
train_X, _ = split_xy(parts["train"], include_leaky=False)
EXPECTED_FEATURES = list(train_X.columns)

app = FastAPI(title="AI Experiment Observatory", version="0.1.0")


class PredictionRequest(BaseModel):
    features: dict[str, Any]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_run_id": gate["run_id"]}


@app.get("/schema")
def schema() -> dict:
    return {"required_features": EXPECTED_FEATURES}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    started = time.perf_counter()
    missing = sorted(set(EXPECTED_FEATURES) - set(request.features))
    extra = sorted(set(request.features) - set(EXPECTED_FEATURES))

    if missing or extra:
        raise HTTPException(
            status_code=422,
            detail={"missing_features": missing, "unexpected_features": extra},
        )

    row = {name: request.features[name] for name in EXPECTED_FEATURES}
    X = pd.DataFrame([row], columns=EXPECTED_FEATURES)

    try:
        probability = float(model.predict_proba(X)[0, 1])
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail="Feature values have invalid types.") from exc

    decision_threshold = 0.5
    prediction = "yes" if probability >= decision_threshold else "no"
    latency_ms = round((time.perf_counter() - started) * 1000, 3)

    events_dir = config.OUTPUT_DIR / "events"
    events_dir.mkdir(parents=True, exist_ok=True)
    event = {
        "event_id": str(uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event_type": "prediction",
        "observatory_run_id": gate["run_id"],
        "latency_ms": latency_ms,
        "status_code": 200,
        "prediction": prediction,
        "probability_yes": round(probability, 6),
    }
    with (events_dir / "inference.jsonl").open("a") as f:
        f.write(json.dumps(event) + "\n")

    return {
        "prediction": prediction,
        "probability_yes": round(probability, 6),
        "decision_threshold": decision_threshold,
        "model_run_id": gate["run_id"],
        "latency_ms": latency_ms,
    }