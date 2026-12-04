# Architecture

```mermaid
flowchart LR
  subgraph P[Model pipeline]
    A[UCI dataset] --> B[Snapshot and fixed split<br/>SHA-256 manifest]
    B --> C[Training runs<br/>scikit-learn]
    C --> D[MLflow tracking<br/>and leakage check]
    D --> E[Selection, error analysis<br/>and quality gate]
  end
  subgraph S[Monitoring signals]
    F[Compute metrics<br/>estimated cost]
    G[Network timing<br/>DNS to transfer]
    H[Serving API<br/>FastAPI]
    I[Claude API<br/>usage logger]
  end
  C -.-> F
  F --> J[JSONL events<br/>outputs/events]
  G --> J
  H --> J
  I --> J
  E --> J
  J --> K[Splunk dashboard]
  E --> L[outputs/quality_gate.json]
  L --> M[AI DeliveryGuard<br/>milestone and launch status]
```

## Components and status

| Component | Code | Status |
| --- | --- | --- |
| Data snapshot, manifest, split | `observatory/data.py`, `scripts/01_get_data.py` | Built; real snapshot pending first run |
| Training and MLflow logging | `observatory/train.py`, `scripts/02_run_experiments.py` | Built; real runs pending |
| Leakage check | `observatory/leakage.py` | Built |
| Run comparison and status block | `observatory/status.py`, `scripts/03_compare_runs.py` | Built |
| Network timing | `observatory/nettiming.py`, `scripts/04_network_probe.py` | Built |
| Selection, error analysis, quality gate | `observatory/gate.py`, `scripts/05_quality_gate.py` | Built; tested on synthetic data only |
| Serving API | FastAPI (milestone 3) | Planned |
| Claude API usage logger | milestone 4 | Planned |
| Splunk dashboard | `splunk/` (milestone 5) | Planned |

## Events (Splunk-ready JSONL)

| File | Planned sourcetype | Written by |
| --- | --- | --- |
| `outputs/events/network.jsonl` | `observatory:network` | network timing |
| `outputs/events/gate.jsonl` | `observatory:gate` | quality gate |
| `outputs/events/serving.jsonl` | `observatory:serving` | serving API (planned) |
| `outputs/events/llm.jsonl` | `observatory:llm` | Claude usage logger (planned) |

Every event has an `event_id`, so re-uploading a file can be de-duplicated in Splunk.

## The end-to-end demo chain

1. Run the experiments. `05_quality_gate.py` writes the gate result.
2. AI DeliveryGuard reads `../ai-experiment-observatory/outputs/quality_gate.json` with `--gate`.
3. If the gate fails, DeliveryGuard blocks the Model Evaluation milestone, marks the launch at risk, and shows the owner, impact, next action and sponsor decision.
4. Both projects' events go to Splunk. The dashboards show the run comparison and the resulting delivery status.
