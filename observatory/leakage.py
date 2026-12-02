"""Leakage check: catch a result that is too good to be true.

Two independent signals, so the check does not depend on knowing the answer:
1. Known post-outcome fields: a feature on the project's deny list is used.
2. Single-feature power: one feature alone separates the classes almost
   perfectly on the training rows (ROC AUC above a threshold). Real
   pre-call features in this dataset do not do that.
The run is flagged if either signal fires.
"""
from __future__ import annotations

import pandas as pd
from sklearn.metrics import roc_auc_score

from . import config

SINGLE_FEATURE_AUC_THRESHOLD = 0.80


def single_feature_auc(X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """ROC AUC of each numeric feature used on its own as a score (direction-free)."""
    out = {}
    for col in X.columns:
        if not pd.api.types.is_numeric_dtype(X[col]):
            continue
        auc = roc_auc_score(y, X[col])
        out[col] = round(max(auc, 1 - auc), 4)
    return out


def check(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    deny_hits = [c for c in X_train.columns if c in config.LEAKY_FEATURES]
    aucs = single_feature_auc(X_train, y_train)
    suspicious = {c: a for c, a in aucs.items() if a >= SINGLE_FEATURE_AUC_THRESHOLD}
    reasons = []
    if deny_hits:
        reasons.append(f"post-outcome feature used: {', '.join(deny_hits)}")
    if suspicious:
        reasons.append(
            "single feature too predictive: "
            + ", ".join(f"{c} (AUC {a})" for c, a in sorted(suspicious.items(), key=lambda x: -x[1]))
        )
    top = max(aucs.items(), key=lambda x: x[1]) if aucs else (None, None)
    return {
        "leakage_flag": bool(reasons),
        "leakage_reasons": "; ".join(reasons) or "none",
        "top_single_feature": top[0],
        "top_single_feature_auc": top[1],
    }
