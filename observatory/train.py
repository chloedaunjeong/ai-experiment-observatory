"""AI/ML layer: train one model and log everything about the run to MLflow."""
from __future__ import annotations

import json
import platform
import time
import uuid

import cloudpickle

import mlflow
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from . import config, costs, data, leakage
from .data import load_splits
from .features import build_preprocessor, split_xy
from .sysmetrics import ResourceSampler

ALGORITHMS = {
    "logistic_regression": lambda p: LogisticRegression(max_iter=2000, random_state=config.SEED, **p),
    "random_forest": lambda p: RandomForestClassifier(n_jobs=-1, random_state=config.SEED, **p),
    "hist_gradient_boosting": lambda p: HistGradientBoostingClassifier(random_state=config.SEED, **p),
}


def config_key(algorithm: str, params: dict) -> str:
    """Stable name for one model configuration, so re-runs count once."""
    return algorithm + json.dumps(params, sort_keys=True)


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
    }


def run_experiment(
    algorithm: str, params: dict, include_leaky: bool = False, note: str = "", role: str = "candidate"
) -> dict:
    """Train on train, score on validation. The test split is not touched here:
    it is used once, for the model we finally recommend.

    A run that raises an error is still logged (status FAILED, run_failed=1,
    the time and estimated cost it used), so the failed run rate is real.
    """
    parts, manifest = load_splits()
    X_tr, y_tr = split_xy(parts["train"], include_leaky)
    X_va, y_va = split_xy(parts["validation"], include_leaky)

    run_id_obs = uuid.uuid4().hex[:12]  # our own ID, reused later in Splunk events
    dataset_mb = round(data.SNAPSHOT_CSV.stat().st_size / 2**20, 3)

    mlflow.set_tracking_uri(config.tracking_uri())
    mlflow.set_experiment(config.EXPERIMENT_NAME)
    with mlflow.start_run(run_name=f"{algorithm}-{run_id_obs}") as run:
        mlflow.set_tags(
            {
                "observatory_run_id": run_id_obs,
                "algorithm": algorithm,
                "dataset_sha256": manifest["sha256"],
                "split_policy": manifest.get("split_policy", "unknown"),
                "split_sha256": manifest.get("split_sha256", "unknown"),
                "includes_leaky_features": str(include_leaky),
                "python": platform.python_version(),
                "sklearn": sklearn.__version__,
                "cost_reference": config.COST_REFERENCE["instance"],
                "cost_label": "estimate",
                "note": note,
                # baseline / candidate / leakage: used by the experiment status summary
                "role": role,
                "config_key": config_key(algorithm, params),
            }
        )
        mlflow.log_params({**params, "seed": config.SEED, "n_features": X_tr.shape[1]})

        sampler = ResourceSampler()
        try:
            model = Pipeline([("prep", build_preprocessor(X_tr)), ("clf", ALGORITHMS[algorithm](params))])
            with sampler:
                model.fit(X_tr, y_tr)
        except Exception as exc:  # record the failure, then move on to the next run
            compute = sampler.summary() if hasattr(sampler, "duration_s") else {}
            train_s = compute.get("train_duration_s", 0.0)
            mlflow.log_metrics(
                {**compute, "run_failed": 1, "est_cost_usd": costs.estimate_cost_usd(train_s), "dataset_size_mb": dataset_mb}
            )
            mlflow.set_tags({"error": f"{type(exc).__name__}: {exc}"[:500]})
            mlflow.end_run(status="FAILED")
            print(f"{algorithm:<24} {str(params):<55} FAILED: {type(exc).__name__}: {exc}")
            return {
                "observatory_run_id": run_id_obs,
                "mlflow_run_id": run.info.run_id,
                "algorithm": algorithm,
                "params": params,
                "failed": True,
                "error": f"{type(exc).__name__}: {exc}",
                **compute,
            }
        compute = sampler.summary()

        t0 = time.perf_counter()
        proba = model.predict_proba(X_va)[:, 1]
        infer_s = time.perf_counter() - t0
        val = {f"val_{k}": round(float(v), 4) for k, v in classification_metrics(y_va, proba).items()}
        leak = leakage.check(X_tr, y_tr)

        # Storage: size of the trained pipeline as it is saved (cloudpickle).
        model_mb = round(len(cloudpickle.dumps(model)) / 2**20, 3)
        cost = {
            "est_cost_usd": costs.estimate_cost_usd(compute["train_duration_s"] + infer_s),
            "est_train_cost_usd": costs.estimate_cost_usd(compute["train_duration_s"]),
            "est_inference_cost_usd": costs.estimate_cost_usd(infer_s),
        }
        usage = {
            "inference_duration_s": round(infer_s, 4),
            "inference_rows": int(len(X_va)),
            "model_size_mb": model_mb,
            "dataset_size_mb": dataset_mb,
            "run_failed": 0,
        }

        mlflow.log_metrics({**val, **compute, **usage, **cost, "leakage_flag": int(leak["leakage_flag"])})
        mlflow.set_tags({"leakage_reasons": leak["leakage_reasons"]})
        # cloudpickle: the newer default (skops) refuses some tree-model types.
        # Fine for a local, single-user project; say so in the security section.
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

        result = {
            "observatory_run_id": run_id_obs,
            "mlflow_run_id": run.info.run_id,
            "algorithm": algorithm,
            "params": params,
            "failed": False,
            **val,
            **compute,
            **usage,
            **cost,
            **leak,
        }
    print(
        f"{algorithm:<24} {str(params):<55} recall={val['val_recall']:.3f} "
        f"roc_auc={val['val_roc_auc']:.3f} {compute['train_duration_s']:.1f}s "
        f"est ${cost['est_cost_usd']:.6f}"
        + ("  <-- LEAKAGE FLAG" if leak["leakage_flag"] else "")
    )
    return result
