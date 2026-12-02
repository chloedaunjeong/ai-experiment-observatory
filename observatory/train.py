"""AI/ML layer: train one model and log everything about the run to MLflow."""
from __future__ import annotations

import platform
import uuid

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

from . import config, leakage
from .data import load_splits
from .features import build_preprocessor, split_xy
from .sysmetrics import ResourceSampler

ALGORITHMS = {
    "logistic_regression": lambda p: LogisticRegression(max_iter=2000, random_state=config.SEED, **p),
    "random_forest": lambda p: RandomForestClassifier(n_jobs=-1, random_state=config.SEED, **p),
    "hist_gradient_boosting": lambda p: HistGradientBoostingClassifier(random_state=config.SEED, **p),
}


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


def run_experiment(algorithm: str, params: dict, include_leaky: bool = False, note: str = "") -> dict:
    """Train on train, score on validation. The test split is not touched here:
    it is used once, for the model we finally recommend."""
    parts, manifest = load_splits()
    X_tr, y_tr = split_xy(parts["train"], include_leaky)
    X_va, y_va = split_xy(parts["validation"], include_leaky)

    model = Pipeline([("prep", build_preprocessor(X_tr)), ("clf", ALGORITHMS[algorithm](params))])
    run_id_obs = uuid.uuid4().hex[:12]  # our own ID, reused later in Splunk events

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
                "note": note,
            }
        )
        mlflow.log_params({**params, "seed": config.SEED, "n_features": X_tr.shape[1]})

        with ResourceSampler() as sampler:
            model.fit(X_tr, y_tr)
        compute = sampler.summary()

        proba = model.predict_proba(X_va)[:, 1]
        val = {f"val_{k}": round(float(v), 4) for k, v in classification_metrics(y_va, proba).items()}
        leak = leakage.check(X_tr, y_tr)

        mlflow.log_metrics({**val, **compute, "leakage_flag": int(leak["leakage_flag"])})
        mlflow.set_tags({"leakage_reasons": leak["leakage_reasons"]})
        # cloudpickle: the newer default (skops) refuses some tree-model types.
        # Fine for a local, single-user project; say so in the security section.
        mlflow.sklearn.log_model(model, name="model", serialization_format="cloudpickle")

        result = {
            "observatory_run_id": run_id_obs,
            "mlflow_run_id": run.info.run_id,
            "algorithm": algorithm,
            "params": params,
            **val,
            **compute,
            **leak,
        }
    print(
        f"{algorithm:<24} {str(params):<55} recall={val['val_recall']:.3f} "
        f"roc_auc={val['val_roc_auc']:.3f} {compute['train_duration_s']:.1f}s"
        + ("  <-- LEAKAGE FLAG" if leak["leakage_flag"] else "")
    )
    return result
