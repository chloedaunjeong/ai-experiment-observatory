"""Compute cost estimates and the compute summary across runs.

Cost here means "what this would cost on the reference cloud instance in
config.COST_REFERENCE", priced by wall-clock time. It is an estimate, not a bill.
"""
from __future__ import annotations

import pandas as pd

from . import config


def estimate_cost_usd(seconds: float, usd_per_hour: float | None = None) -> float:
    """Wall-clock seconds on the reference instance -> estimated USD."""
    rate = config.COST_REFERENCE["usd_per_hour"] if usd_per_hour is None else usd_per_hour
    return round(seconds / 3600 * rate, 8)


def compute_summary(runs: pd.DataFrame, budget_usd: float | None = None) -> dict:
    """Summarise a table with one row per run.

    Expected columns: failed (0/1), train_s, infer_s, est_cost_usd, cpu_s,
    peak_mb, model_mb. Failed runs count toward cost and the failed run rate.
    """
    budget = config.COMPUTE_BUDGET_USD if budget_usd is None else budget_usd
    total = len(runs)
    failed = int(runs["failed"].fillna(0).sum()) if total else 0
    spent = float(runs["est_cost_usd"].fillna(0).sum()) if total else 0.0
    ok = runs[runs["failed"].fillna(0) == 0]
    return {
        "runs_total": total,
        "runs_failed": failed,
        "failed_run_rate": round(failed / total, 4) if total else 0.0,
        "train_time_total_s": round(float(runs["train_s"].fillna(0).sum()), 3),
        "cpu_time_total_s": round(float(runs["cpu_s"].fillna(0).sum()), 3),
        "peak_memory_max_mb": round(float(ok["peak_mb"].max()), 1) if len(ok) else None,
        "model_size_total_mb": round(float(ok["model_mb"].fillna(0).sum()), 3),
        "est_cost_total_usd": round(spent, 6),
        "budget_usd": budget,
        "budget_consumed_pct": round(100 * spent / budget, 2) if budget else None,
        "cost_reference": config.COST_REFERENCE["instance"],
        "usd_per_hour": config.COST_REFERENCE["usd_per_hour"],
        "cost_label": "estimate",
    }
