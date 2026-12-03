# AI Experiment Observatory

**Status: in progress (started Dec 2, 2026).** Milestones 0 to 2 are coded; results below will be filled in from real runs.

## Experiment status (AI/ML layer)

<!-- experiment-status:start -->
_No real runs yet. This block is rewritten automatically by `scripts/03_compare_runs.py` from the runs in MLflow; nothing in it is typed by hand._
<!-- experiment-status:end -->

A retail bank's ML team runs dozens of experiments for its call-campaign model. Results live in notebooks, nobody can reproduce last month's best run, nobody knows what each run costs in compute, and the Claude API bill is a mystery. This project puts every layer of that work, from compute to the dashboard the ML lead uses, into one place.

## Layers covered

| Layer | What is measured | Where |
| --- | --- | --- |
| Compute | CPU time and %, peak memory, training and inference time, model and data size, estimated cost | `observatory/sysmetrics.py`, `observatory/costs.py` |
| Network | Request latency and payload size | serving (milestone 3) |
| Platform / runtime | MLflow tracking, FastAPI service | `observatory/train.py`, serving |
| Data | Dataset SHA-256, manifest, fixed split | `observatory/data.py` |
| AI / ML | Precision, recall, F1, ROC AUC, PR AUC, leakage flag; experiment status (baseline, candidates, best F1, failed runs, error analysis, model selection) | `observatory/train.py`, `observatory/leakage.py`, `observatory/status.py` |
| Application / API | Endpoint errors and latency; Claude API tokens, cost, latency | milestones 3 and 4 |
| Customer interface | Splunk dashboard | milestone 5 |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                     # 10 tests on a synthetic stand-in table
python scripts/01_get_data.py              # download UCI file, freeze snapshot, split
python scripts/02_run_experiments.py --first-three
python scripts/02_run_experiments.py --grid
python scripts/02_run_experiments.py --leakage
python scripts/03_compare_runs.py          # table of all runs -> outputs/runs.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
```

If the UCI download fails, download the zip by hand from the dataset page, unzip it, and run
`python scripts/01_get_data.py --from-file path/to/bank-additional-full.csv`.

## Experiment tracking (AI/ML layer)

`scripts/03_compare_runs.py` builds the status block at the top of this README from MLflow:

- **Baseline model:** logistic regression with default settings. Every candidate has to beat it.
- **Candidate models:** how many of the 11 planned grid configurations have a finished run.
- **Best validation F1** and the **recall on "yes" clients** for that run. "Yes" clients are the class the bank must not miss. The leakage run is excluded.
- **Training runs completed** and **failed runs.** A run that raises an error is logged as FAILED, with the time it used, instead of crashing the grid.
- **Error analysis:** Complete once `outputs/error_analysis.json` exists (milestone 2).
- **Model selection:** Complete once `outputs/quality_gate.json` exists (milestone 2).

## Compute utilization monitoring (compute layer)

Measured for every run, on the laptop that ran it:

| Metric | How it's measured |
| --- | --- |
| CPU time and CPU % | psutil, user + system time of the training process; 100% = one core busy |
| Memory | Peak resident memory during training, and the increase over the start |
| Training and inference time | Wall-clock seconds to fit, and to score the validation set |
| Storage | Size of the dataset snapshot and of the saved model |
| Failed run rate | Failed runs / all runs |
| Estimated cost per run and budget used | Wall-clock time priced at an assumed cloud rate (below), against a set budget |

**All costs are estimates.** Nothing here ran in the cloud. Each run is priced as if it ran on one **AWS m5.large on-demand instance (us-east-1, Linux, USD 0.096 per hour, checked Dec 3, 2026)**. The rate and the budget are set in `observatory/config.py`. The inference test cost covers scoring the validation set. Claude API cost is logged separately by the usage logger in milestone 4.

## Future work

These need real cloud or GPU infrastructure, so they are out of scope for a laptop build:

- GPU utilization and GPU memory
- Cloud compute hours and the real bill, compared with these estimates
- Queue time (waiting for capacity) and idle resource time
- Running the same pipeline on AWS (SageMaker or EC2), Azure ML and Google Cloud Vertex AI, and comparing cost and setup

## Results

_To be filled in from real runs. Nothing here is estimated._

## Data and security

- Data: [UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing) (Moro, Rita and Cortez, 2014), CC BY 4.0. It holds no names or account numbers. Raw files are not committed; `manifest.json` records the hash so anyone can check they have the same file.
- The Claude API key lives only in `.env`, which is git-ignored. A monthly spend limit is set in the Anthropic console.
- Models are saved with cloudpickle. Loading a pickle can run code, so only load models this project produced.

## Known limits

- MLflow records dataset metadata; it is not full data versioning.
- Laptop CPU and memory figures include background load; compare runs made in one session.
- Claude API costs are estimates from token counts and published prices.
- The Splunk trial is time-limited, so dashboard JSON, SPL and screenshots are exported into this repo.

See [DECISIONS.md](DECISIONS.md) for why each choice was made.
