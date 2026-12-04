# Decision log

One entry per choice: what, why, and what was given up. Newest last.

## D1. Use bank-additional-full.csv (41,188 rows), not the smaller files
Why: it is the full dataset and includes 5 economic indicators. Given up: the 10% sample would train faster.

## D2. Drop `duration` from every honest run
Why: call length is only known after the call ends, so it cannot be used to decide whom to call. The UCI page itself says it should be discarded for a realistic model. It is kept for one deliberate leakage run, to prove the check catches it.

## D3. Stratified 70/15/15 split with seed 42; test used once
Why: about 11% of clients say yes, so stratifying keeps that rate equal in every split. Models are compared on validation only; the test split scores the final pick once, so the reported test number is not tuned to. Given up: cross-validation would give steadier estimates, at 5x the training time.

## D4. (yours) How to treat "unknown" values
The code currently keeps "unknown" as its own category. Look at the data and decide whether that is right.

## D5. (yours) What to do with `pdays = 999`
999 means "not previously contacted". It is currently treated as a number. Decide whether to add a flag.

## D6. (yours) Main metric and the quality gate threshold
Draft: recall on the "yes" class of at least 0.60 on validation (illustrative). Write why accuracy misleads here, and what precision you accept in exchange. Set the final value in `QUALITY_GATE` in `observatory/config.py`, and change its `threshold_status` from "illustrative draft" to say it is agreed.

## D7. Price compute as if it ran on AWS m5.large, and label it an estimate
Why: the project runs on a laptop, so there is no real bill, but cost is what a customer's ML lead and a sponsor ask about. Pricing wall-clock time at one public on-demand rate (USD 0.096/h, us-east-1, checked Dec 3, 2026) gives a consistent, explainable number. Given up: a real cloud bill, GPU metrics, queue and idle time, which are listed under Future work. The budget (USD 0.05 for the experiment set) is a placeholder: set your own and say why.
