"""Step 4 (network layer): probe the endpoints the pipeline depends on.

For each target it makes N requests and breaks each one into
DNS -> TCP connect -> TLS handshake -> time to first byte -> transfer,
then prints p50 / p95 per phase and which hop is the slowest.

Targets by default:
  uci        the UCI dataset host (HEAD request, no 1 MB download each time)
  anthropic  the Claude API host, GET /v1/models with NO key: a 401 is expected
             and still gives a full network timing; nothing is billed
  local      the FastAPI serving endpoint, only with --local URL

Writes every request to outputs/events/network.jsonl (Splunk-ready) and one
summary run per target to a SEPARATE MLflow experiment, "network-probes", so
the model experiment's run counts are not touched.

Usage:  python scripts/04_network_probe.py [--n 10] [--local http://127.0.0.1:8000/health]
"""
import argparse
import sys
from pathlib import Path

import mlflow

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from observatory import config, nettiming  # noqa: E402

PROBE_EXPERIMENT = "network-probes"
DEFAULT_TARGETS = {
    "uci": (config.UCI_ZIP_URL, "HEAD"),
    "anthropic": ("https://api.anthropic.com/v1/models", "GET"),
}

p = argparse.ArgumentParser()
p.add_argument("--n", type=int, default=10, help="requests per target")
p.add_argument("--local", help="local serving endpoint, e.g. http://127.0.0.1:8000/health")
p.add_argument("--only", nargs="*", help="probe only these targets (uci, anthropic, local)")
p.add_argument("--no-mlflow", action="store_true")
args = p.parse_args()

targets = dict(DEFAULT_TARGETS)
if args.local:
    targets["local"] = (args.local, "GET")
if args.only:
    targets = {k: v for k, v in targets.items() if k in args.only}

if not args.no_mlflow:
    mlflow.set_tracking_uri(config.tracking_uri())
    mlflow.set_experiment(PROBE_EXPERIMENT)

for name, (url, method) in targets.items():
    records = []
    for _ in range(args.n):
        rec, _ = nettiming.timed_request(url, method=method, purpose=f"probe:{name}",
                                         timeout=15, keep_body=False)
        nettiming.log_event(rec)
        records.append(rec)
    s = nettiming.percentile_summary(records)
    ok = [r for r in records if not r["error"]]
    slow = nettiming.slowest_phase({p_: s.get(f"{p_}_p50") for p_ in nettiming.PHASES})
    statuses = sorted({r["status_code"] for r in ok})

    print(f"\n{name}  {method} {records[0]['url']}  ({s['requests']} requests, "
          f"{s['errors']} errors, {s['timeouts']} timeouts, status {statuses})")
    print(f"  {'phase':<18}{'p50 ms':>10}{'p95 ms':>10}{'max ms':>10}")
    for ph in nettiming.PHASES:
        if f"{ph}_p50" in s:
            print(f"  {ph:<18}{s[ph + '_p50']:>10}{s[ph + '_p95']:>10}{s[ph + '_max']:>10}")
    if slow:
        print(f"  slowest hop (p50): {slow}")

    if not args.no_mlflow:
        with mlflow.start_run(run_name=f"probe-{name}"):
            mlflow.set_tags({"target": name, "url": records[0]["url"], "method": method,
                             "slowest_phase_p50": slow or "n/a",
                             "remote_ip": ok[0].get("remote_ip", "") if ok else ""})
            mlflow.log_metrics({k: v for k, v in s.items() if isinstance(v, (int, float))})

print(f"\nEvents appended to {nettiming.NETWORK_EVENTS}")
