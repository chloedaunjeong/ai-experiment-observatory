# Run plan: models, metrics and the quality gate

## The question

A bank's call-campaign team wants to call the clients most likely to open a term deposit. The model ranks clients before the call, so it may only use what is known before the call (see `docs/data.md`).

## Runs

All runs use the same snapshot, split and seed. Each run is logged to MLflow with its parameters, validation metrics, compute use and estimated cost.

| Group | Runs | Purpose |
| --- | --- | --- |
| Baseline | Logistic regression, C = 1.0 | The simplest reasonable model. Every candidate must beat it |
| First three | Baseline, random forest (200 trees, depth 10), histogram gradient boosting (lr 0.1, 200 iterations) | One quick look at each algorithm family: `02_run_experiments.py --first-three` |
| Grid | 9 more: class-weighted versions of all three algorithms, with different regularisation, depth and learning rate | 12 honest runs in total: `--grid` |
| Leakage | Gradient boosting with `duration` added back | Must be flagged by the leakage check and excluded from selection: `--leakage` |

Why these three algorithms: logistic regression is easy to explain to a business owner, a random forest is a strong non-linear default, and gradient boosting is usually the strongest on tabular data. Class weighting matters because only about 11% of clients say yes. The grid is in `observatory/experiments.py`.

## Metrics

| Metric | Why it's tracked |
| --- | --- |
| **Recall on "yes"** (validation) | Share of likely subscribers the model finds. This is the gate metric |
| Precision on "yes" | Share of calls that reach a subscriber. This is the cost side of the trade-off |
| F1 | Balance of the two. Used to pick the recommended candidate |
| ROC AUC, PR AUC | Ranking quality regardless of the 0.5 cut-off. PR AUC is more informative when "yes" is rare |
| Accuracy | Logged, but not used to choose. Predicting "no" for everyone is about 89% accurate |
| Compute and estimated cost, leakage flag | From the compute layer and the leakage check |

## Model selection and the quality gate

`python scripts/05_quality_gate.py`:

1. **Selection.** It keeps finished runs that the leakage check didn't flag (the baseline included) and picks the run with the **highest validation F1** as the recommended candidate.
2. **Gate.** It checks that candidate's **validation recall on "yes" ≥ 0.60**. It also lists every other run and whether it would pass.
3. **Error analysis.** For the candidate it writes the confusion matrix, calls per subscriber found, and recall by segment (contact type, previous outcome, month, job, age band). It reports the weakest segments, skipping any segment with fewer than 20 "yes" clients.
4. **Output.** It writes `outputs/quality_gate.json`, which AI DeliveryGuard reads, and logs the same record as a Splunk event.

**About the 0.60 threshold.** It is an **illustrative draft**, "find at least 6 in 10 likely subscribers", not a tested business number.
- **Raising recall means more calls.** Each missed "yes" is a lost deposit. Each false alarm is an agent's call spent on someone who says no.
- **Set it after the first runs.** Chloe sets the final value after the first validation runs, by looking at the precision each candidate gives at that recall. She records why as decision D6 in `DECISIONS.md` and in `QUALITY_GATE` in `observatory/config.py`.

**A pass is evidence, not approval.** Shipping also needs governance, deployment readiness and business sign-off. AI DeliveryGuard tracks those.

## Gate result format (shared with AI DeliveryGuard)

```json
{
  "run_id": "Observatory run id (str)",
  "metric": "val_recall",
  "threshold": 0.6,
  "value": 0.0,
  "passed": false,
  "decided_at": "ISO 8601 UTC",
  "data_source": "uci | synthetic | unverified",
  "threshold_status": "illustrative draft (decision D6 pending)"
}
```

The first six fields are required by DeliveryGuard. The others add context, and DeliveryGuard ignores keys it doesn't know. `data_source` is `uci` only when the snapshot has the real file's 41,188 rows. Test data is `synthetic`, and anything else is `unverified`. DeliveryGuard prints "NOT A REAL RESULT" for any value other than `uci`. It treats a gate as stale when `decided_at` is more than 14 days before its status date.

## What will be reported

Only numbers from real runs: the candidate table, the gate result (pass or fail, with the actual recall), the error analysis and the known limits. If the candidate misses the threshold, the README will say so plainly. For example: "The recommended candidate reached recall X against the agreed 0.60, so the gate failed."
