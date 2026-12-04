# AI Experiment Observatory

**Status: in progress (started Dec 2, 2026).** Milestones 0 to 2 are coded; results below will be filled in from real runs.

## Experiment status (AI/ML layer)

<!-- experiment-status:start -->
_No real runs yet. This block is rewritten automatically by `scripts/03_compare_runs.py` from the runs in MLflow; nothing in it is typed by hand._
<!-- experiment-status:end -->

A retail bank's ML team runs dozens of experiments for its call-campaign model. Results live in notebooks, nobody can reproduce last month's best run, nobody knows what each run costs in compute, and the Claude API bill is a mystery. This project puts every layer of that work, from compute to the dashboard the ML lead uses, into one place.

**What it does, and what it doesn't.** The Observatory compares models and makes their quality, compute cost, network and API behavior visible in one place. It gives the evidence for a model choice. It does not decide on its own which model ships: that also needs governance (model registry, model cards, drift monitoring), deployment readiness and business approval. Those are listed under future work, and the business side is covered by the companion project, [AI DeliveryGuard](https://github.com/chloedaunjeong/ai-deliveryguard).

## Architecture

```mermaid
flowchart LR
  subgraph P[Model pipeline]
    A[UCI dataset] --> B[Snapshot and fixed split<br/>SHA-256 checked]
    B --> C[Training runs<br/>scikit-learn]
    C --> D[MLflow tracking<br/>and leakage check]
    D --> E[Error analysis and<br/>quality gate]
  end
  subgraph S[Monitoring signals]
    F[Compute metrics<br/>estimated cost]
    G[Network timing<br/>DNS to transfer]
    H[Serving API<br/>FastAPI]
    I[Claude API<br/>usage logger]
  end
  C -.-> F
  F --> J[JSONL events]
  G --> J
  H --> J
  I --> J
  J --> K[Splunk dashboard]
  E --> L[AI DeliveryGuard<br/>go-live evidence]
```

## Status at a glance

| Built now | In progress | Planned |
| --- | --- | --- |
| Data snapshot, fixed split and hash check | First real runs on the UCI data (on a laptop) | FastAPI serving with latency and error logging (milestone 3) |
| MLflow run tracking; failed runs kept, not hidden | First real runs, gate and error analysis on the UCI data | Claude API usage logger (milestone 4) |
| Leakage check | Final gate threshold (decision D6) | Splunk dashboard (milestone 5) |
| Compute monitoring with estimated cost | Results and demo video | Quality gate result sent to AI DeliveryGuard (Jan 2027) |
| Experiment status block (this README) | | Integrations listed under future work |
| Network timing and probe script | | |
| Splunk-ready JSONL events; 17 tests | | |
| Selection, error analysis and quality gate script (tested on synthetic data only) | | |

## Layers covered

| Layer | What is measured | Where |
| --- | --- | --- |
| Compute | CPU time and %, peak memory, training and inference time, model and data size, estimated cost | `observatory/sysmetrics.py`, `observatory/costs.py` |
| Network | Per-request DNS, TCP connect, TLS handshake, time to first byte and transfer time; p50 / p95; error and timeout rate; throughput | `observatory/nettiming.py`, `scripts/04_network_probe.py` |
| Platform / runtime | MLflow tracking, FastAPI service | `observatory/train.py`, serving |
| Data | Dataset SHA-256, manifest, fixed split | `observatory/data.py` |
| AI / ML | Precision, recall, F1, ROC AUC, PR AUC, leakage flag; experiment status (baseline, candidates, best F1, failed runs, error analysis, model selection) | `observatory/train.py`, `observatory/leakage.py`, `observatory/status.py` |
| Application / API | Endpoint errors and latency; Claude API tokens, cost, latency | milestones 3 and 4 |
| Customer interface | Splunk dashboard | milestone 5 |

## Documents

- [docs/data.md](docs/data.md): the snapshot, manifest and feature rules
- [docs/run-plan.md](docs/run-plan.md): models, metrics, the quality gate and why
- [docs/architecture.md](docs/architecture.md): components, events and the demo chain with AI DeliveryGuard
- [DECISIONS.md](DECISIONS.md): the decision log
- [demo/](demo/) and [splunk/](splunk/): placeholders until real runs exist

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest                                     # 17 tests on a synthetic stand-in table and a local test server
python scripts/01_get_data.py              # download UCI file, freeze snapshot, split
python scripts/02_run_experiments.py --first-three
python scripts/02_run_experiments.py --grid
python scripts/02_run_experiments.py --leakage
python scripts/03_compare_runs.py          # table of all runs -> outputs/runs.csv
python scripts/04_network_probe.py --n 10  # network timing for UCI and the Claude API host
python scripts/05_quality_gate.py          # pick a candidate, check the gate, error analysis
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
- **Model selection:** Complete once `outputs/quality_gate.json` exists (milestone 2). This marks the recommended candidate, not a release decision.

## Quality gate: why recall, and why 0.60

The gate asks one question before a model moves on: **does it find enough of the clients who would say yes?**

- **Why recall, not accuracy.** About 11% of clients in this dataset subscribed. A model that predicts "no" for everyone is about 89% accurate and finds none of them. Recall on the "yes" class measures what the campaign actually needs.
- **The business trade-off.** Raising recall means calling more clients. Each missed "yes" is a lost deposit; each false alarm is an agent's call spent on someone who says no, and a client who may be annoyed. So the gate is set together with the precision the team accepts in exchange (how many calls per subscriber they can afford).
- **The 0.60 value is illustrative.** It is a draft starting point ("find at least 6 in 10 likely subscribers"), not a tested business number. It will be set after the first validation runs, against the precision each candidate gives at that recall, and the reasoning will be recorded as decision D6 in `DECISIONS.md`.
- **Passing the gate is evidence, not approval.** A pass means the model meets the agreed quality bar. Shipping it still needs governance, deployment readiness and business sign-off.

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

## Network layer: where does the time go?

When an AI call is slow, the first question is whether the slow part is the network, the server or the model. Every outbound request the pipeline makes is split into the hops a network engineer checks:

| Hop | What it tells you |
| --- | --- |
| DNS lookup | Name resolution. Slow or failing DNS is a common, easy-to-miss cause |
| TCP connect | Round trip to the server (or to the proxy). Roughly the path latency |
| TLS handshake | Certificate exchange and key setup. About one to two more round trips |
| Time to first byte | Server and model work after the request arrives. For an AI API this is usually the biggest part |
| Transfer | Download time and throughput for the response body |

- The UCI dataset download is timed this way, and its line is printed by `scripts/01_get_data.py`.
- `scripts/04_network_probe.py` sends N requests each to the UCI host and the Claude API host. Add `--local` for the serving endpoint. It prints p50 / p95 / max per hop, the error and timeout rate, and the slowest hop. The Claude API probe sends no key, so a 401 reply is expected and nothing is billed.
- Every request is written to `outputs/events/network.jsonl` with an `event_id`, ready for Splunk. Each probe's summary goes to a separate MLflow experiment, `network-probes`, so it never changes the model run counts.
- Query strings and passwords are removed from logged URLs, because they can hold secrets.

**Limits.** These are measurements from one laptop on one network at one moment. DNS may come from the OS cache. Behind a corporate proxy, the TCP and TLS times describe the hop to the proxy, not to the server.

## Future work and integrations

**None of this is built yet**, except where marked "built". The laptop build covers what one machine can honestly measure. These are the next steps, grouped by layer. **First priority** items cover Cisco, observability and the major clouds.

| Layer | Integration | What it would add | Status |
| --- | --- | --- | --- |
| Network | **Cisco ThousandEyes** (first priority) | Hop-by-hop path monitoring from several locations, extending the timing in `observatory/nettiming.py` | Not built |
| Network | Cisco Nexus Dashboard / Intersight | Visibility into the data center network and servers that AI training runs on, including the interconnect needs of distributed GPU training | Not built |
| Observability | **Splunk** (first priority) | Events are already written as JSONL with an `event_id`, ready for Splunk; next is sending them over HTTP Event Collector and building the dashboard | Event export built; sending and dashboard not built |
| Observability | **OpenTelemetry** (first priority) | Standard traces and metrics for the serving API and Claude calls, so any backend can read them | Not built |
| Observability | Prometheus with Grafana, Datadog | Alternative metric stores and dashboards | Not built |
| Experiment tracking (AI/ML) | MLflow | Run tracking, parameters, metrics and models | **Built** |
| Experiment tracking (AI/ML) | **Amazon SageMaker, Azure ML** (first priority), Google Vertex AI | Run the same pipeline in each cloud and compare cost and setup | Not built |
| Experiment tracking (AI/ML) | Weights & Biases, Databricks | Other common trackers | Not built |
| Compute and orchestration | Kubernetes with Kubeflow, Ray, Airflow | Scheduled and distributed training; queue time and idle resource time | Not built |
| Compute and orchestration | NVIDIA DCGM | GPU utilization and GPU memory | Not built |
| Compute and orchestration | Cloud billing | Real cloud compute hours and bill, compared with the estimates here | Not built |
| Data | Snowflake, BigQuery, S3 / Azure Blob | Read the dataset from a warehouse or object storage instead of a local file | Not built |
| Data | Great Expectations | Data quality checks before each run | Not built |
| Model governance | Model registry (MLflow or SageMaker) | Promote the selected model through stages with an audit trail | Not built |
| Model governance | Evidently AI, model cards | Drift monitoring after release, and a one-page record of what the model is for and its limits | Not built |
| Alerts and reporting | Slack, Microsoft Teams, Webex | Alert when a run fails or recall drops below the gate | Not built |
| Alerts and reporting | Power BI, Tableau | Reports for business owners | Not built |

## Walkthrough

Each step lists what to run and what it should show. Screenshots will be added only from real runs; until then each one is marked **[screenshot pending]**.

1. **Set up and test.** Create the venv, install the requirements, run `pytest`. Expect 17 tests to pass. They use a synthetic table, never the real data.
2. **Freeze the data.** Run `python scripts/01_get_data.py`. It prints the download timing by hop, writes `data/snapshot/manifest.json` with the file's SHA-256, and makes the split. Commit the manifest. **[screenshot pending: manifest]**
3. **Run the experiments.** Run `02_run_experiments.py` with `--first-three`, then `--grid`, then `--leakage`. Each run prints recall, ROC AUC, time and estimated cost. The leakage run should print `LEAKAGE FLAG`.
4. **Compare runs.** Run `python scripts/03_compare_runs.py`. It refreshes the status block at the top of this README. Then run `mlflow ui --backend-store-uri sqlite:///mlflow.db` and compare runs at http://127.0.0.1:5000. **[screenshot pending: MLflow comparison]**
5. **Check the gate.** Run `python scripts/05_quality_gate.py`. It prints the candidate table and the recommended candidate, with its real recall against the threshold and pass or fail. It also shows the weakest segments, and writes `outputs/quality_gate.json`. **[screenshot pending: gate output]**
6. **Network timing.** Run `python scripts/04_network_probe.py --n 10` to get p50 and p95 per hop.
7. **Splunk.** Upload `outputs/events/*.jsonl` and build the views in [splunk/](splunk/). **[screenshot pending: dashboard]**
8. **AI DeliveryGuard.** Point DeliveryGuard at `outputs/quality_gate.json` (see [docs/architecture.md](docs/architecture.md)) and show how the milestone and launch status change. **[demo pending]**

## Results

_To be filled in from real runs. Nothing here is estimated or invented. Once the first runs exist, this section will state the recommended candidate, its actual validation recall against the agreed threshold, whether the gate passed, the weakest segments from the error analysis, and the limits. For example: "The recommended candidate reached recall X against the agreed 0.60, so the gate failed."_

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
