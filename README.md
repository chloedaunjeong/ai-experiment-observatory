# AI Experiment Observatory

**Status: in progress (started Dec 2, 2026).** Milestones 0 to 2 are coded; results below will be filled in from real runs.

A retail bank's ML team runs dozens of experiments for its call-campaign model. Results live in notebooks, nobody can reproduce last month's best run, nobody knows what each run costs in compute, and the Claude API bill is a mystery. This project puts every layer of that work, from compute to the dashboard the ML lead uses, into one place.

## Layers covered

| Layer | What is measured | Where |
| --- | --- | --- |
| Compute | CPU %, peak memory, training time per run | `observatory/sysmetrics.py` |
| Network | Request latency and payload size | serving (milestone 3) |
| Platform / runtime | MLflow tracking, FastAPI service | `observatory/train.py`, serving |
| Data | Dataset SHA-256, manifest, fixed split | `observatory/data.py` |
| AI / ML | Precision, recall, F1, ROC AUC, PR AUC, leakage flag | `observatory/train.py`, `observatory/leakage.py` |
| Application / API | Endpoint errors and latency; Claude API tokens, cost, latency | milestones 3 and 4 |
| Customer interface | Splunk dashboard | milestone 5 |

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                     # 5 tests on a synthetic stand-in table
python scripts/01_get_data.py              # download UCI file, freeze snapshot, split
python scripts/02_run_experiments.py --first-three
python scripts/02_run_experiments.py --grid
python scripts/02_run_experiments.py --leakage
python scripts/03_compare_runs.py          # table of all runs -> outputs/runs.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db   # open http://127.0.0.1:5000
```

If the UCI download fails, download the zip by hand from the dataset page, unzip it, and run
`python scripts/01_get_data.py --from-file path/to/bank-additional-full.csv`.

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
