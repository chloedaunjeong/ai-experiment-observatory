# Data: snapshot, manifest and feature rules

## Source

UCI Machine Learning Repository, dataset 222, **Bank Marketing**, file `bank-additional-full.csv`: 41,188 phone-campaign contacts by a Portuguese bank (May 2008 to Nov 2010), 20 input columns and the target `y`, which is whether the client subscribed to a term deposit. Licence CC BY 4.0. Citation: Moro, S., Rita, P., and Cortez, P. (2014), https://doi.org/10.24432/C5K306. About 11% of rows are "yes".

## How the snapshot is made reproducible

`python scripts/01_get_data.py` does three things.

1. **Download.** It downloads the UCI zip and times the download hop by hop (see the network layer). If the download fails, pass the CSV with `--from-file`.
2. **Freeze.** It copies the file to `data/snapshot/` and writes `data/snapshot/manifest.json` with these fields:
   - `sha256` of the file
   - row count and column list
   - target and rate of "yes" rows
   - source URL, licence and citation
   - the leaky-feature list
   - the time the snapshot was frozen
3. **Split.** It makes a stratified 70 / 15 / 15 train / validation / test split with seed 42. The split is saved as `split.csv` (row id → split). Its own `split_sha256` and the split counts go into the manifest.

**The raw CSV is not committed. The manifest is.** Anyone who downloads the same file can compare its SHA-256 with the manifest. Every MLflow run is tagged with `dataset_sha256`, `split_policy` and `split_sha256`. `load_splits()` refuses to run if the file no longer matches the manifest, so a changed dataset cannot slip into a comparison.

> **Status:** the manifest is created on the first real run of step 1 (on Chloe's Mac). Commit `data/snapshot/manifest.json` after that run. Until then this repo holds no real-data manifest.

## Feature rules

| Rule | What the code does | Why | Where |
| --- | --- | --- | --- |
| Target | `y == "yes"` → 1, else 0 | Subscription is the outcome the campaign wants | `observatory/features.py` |
| Drop `duration` | Removed from every honest run | Call length is only known after the call, so it can't be used to decide whom to call. The UCI page says to discard it for a realistic model. | `config.LEAKY_FEATURES`, decision D2 |
| Deliberate leakage run | One run adds `duration` back | Proves the leakage check catches it | `experiments.LEAKAGE_RUN` |
| Leakage check | Flags a run if a deny-listed feature is used, or if any one numeric feature alone reaches ROC AUC ≥ 0.80 on the training rows | Catches results that are too good to be true without knowing the answer | `observatory/leakage.py` |
| Numeric columns | Standardised (`StandardScaler`) | Puts logistic regression inputs on one scale | `features.build_preprocessor` |
| Categorical columns | One-hot encoded; unseen values ignored | Plain, explainable encoding | `features.build_preprocessor` |
| `"unknown"` values | Kept as their own category | In this data "unknown" is a recorded answer, not a blank. **Decision D4 is still open for Chloe.** | decision D4 |
| `pdays = 999` | Treated as a number for now | 999 means "not contacted before". A flag may be better. **Decision D5 is still open for Chloe.** | decision D5 |
| Fit on train only | Preprocessing sits inside the sklearn Pipeline | Validation and test rows never shape the scaling or encoding (tested) | `observatory/train.py` |
| Test split used once | Models are compared on validation; test scores only the final pick | The reported test number isn't tuned to | decision D3 |
