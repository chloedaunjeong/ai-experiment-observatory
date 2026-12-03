"""Network layer: break every outbound request into the hops a network engineer checks.

    DNS lookup -> TCP connect -> TLS handshake -> time to first byte -> transfer

The same breakdown that path-monitoring tools such as Cisco ThousandEyes show,
measured here with the Python standard library on the laptop that runs the
pipeline. It answers "is the slow part the network, the server, or the model?"

Limits (say them in interviews): timings come from one laptop on one network at
one moment; DNS may be served from the OS cache; through a corporate proxy the
TCP and TLS numbers describe the hop to the proxy, not to the server.
"""
from __future__ import annotations

import http.client
import json
import socket
import ssl
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from statistics import quantiles
from urllib.parse import urljoin, urlsplit

from . import config

PHASES = ["dns_ms", "tcp_connect_ms", "tls_handshake_ms", "ttfb_ms", "transfer_ms", "total_ms"]
NETWORK_EVENTS = config.OUTPUT_DIR / "events" / "network.jsonl"


def _ms(t0: float, t1: float) -> float:
    return round((t1 - t0) * 1000, 2)


def timed_request(
    url: str,
    method: str = "GET",
    purpose: str = "",
    timeout: float = 30.0,
    max_redirects: int = 5,
    headers: dict | None = None,
    keep_body: bool = True,
) -> tuple[dict, bytes]:
    """Make one HTTP(S) request and time each phase. Follows redirects; the
    timing returned is for the final hop, with the redirect count recorded.

    Returns (timing, body). Network errors are returned in the timing record
    (error, timed_out), not raised, so a failed hop is still measured.
    """
    redirects = 0
    while True:
        rec, body, location = _one_request(url, method, purpose, timeout, headers, keep_body)
        if location and redirects < max_redirects:
            redirects += 1
            url = urljoin(url, location)
            continue
        rec["redirects"] = redirects
        return rec, body


def _one_request(url, method, purpose, timeout, headers, keep_body):
    parts = urlsplit(url)
    https = parts.scheme == "https"
    host = parts.hostname
    port = parts.port or (443 if https else 80)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    rec = {
        "event_id": uuid.uuid4().hex,
        "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        # no query string or user:password: they can hold secrets
        "url": f"{parts.scheme}://{host}{':' + str(parts.port) if parts.port else ''}{parts.path}",
        "host": host,
        "method": method,
        "purpose": purpose,
        "status_code": None,
        "bytes": 0,
        "error": None,
        "timed_out": False,
    }
    rec.update({k: None for k in PHASES})
    body, location, sock = b"", None, None
    t_start = time.perf_counter()
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        t_dns = time.perf_counter()
        rec["dns_ms"] = _ms(t_start, t_dns)
        family, socktype, proto, _, addr = infos[0]
        rec["remote_ip"] = addr[0]

        sock = socket.socket(family, socktype, proto)
        sock.settimeout(timeout)
        sock.connect(addr)
        t_tcp = time.perf_counter()
        rec["tcp_connect_ms"] = _ms(t_dns, t_tcp)

        t_tls = t_tcp
        if https:
            ctx = ssl.create_default_context()
            sock = ctx.wrap_socket(sock, server_hostname=host)
            t_tls = time.perf_counter()
            rec["tls_handshake_ms"] = _ms(t_tcp, t_tls)
            rec["tls_version"] = sock.version()

        conn_cls = http.client.HTTPSConnection if https else http.client.HTTPConnection
        conn = conn_cls(host, port, timeout=timeout)
        conn.sock = sock  # reuse the socket we timed
        conn.request(method, path, headers={"User-Agent": "ai-experiment-observatory", **(headers or {})})
        resp = conn.getresponse()  # returns once the status line and headers arrive
        t_first = time.perf_counter()
        rec["ttfb_ms"] = _ms(t_tls, t_first)
        rec["status_code"] = resp.status
        if resp.status in (301, 302, 303, 307, 308):
            location = resp.getheader("Location")
        data = resp.read() if method != "HEAD" else b""
        t_end = time.perf_counter()
        rec["transfer_ms"] = _ms(t_first, t_end)
        rec["bytes"] = len(data)
        if rec["transfer_ms"] and len(data):
            rec["throughput_mbps"] = round(len(data) * 8 / 1e6 / (rec["transfer_ms"] / 1000), 2)
        body = data if keep_body else b""
        conn.close()
    except socket.timeout as exc:
        rec["timed_out"] = True
        rec["error"] = f"timeout: {exc}"
    except (OSError, http.client.HTTPException, ssl.SSLError) as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        rec["total_ms"] = _ms(t_start, time.perf_counter())
        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass
    return rec, body, location


def log_event(rec: dict, path: Path | None = None) -> None:
    """Append one timing record to outputs/events/network.jsonl (Splunk-ready)."""
    path = Path(path or NETWORK_EVENTS)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def percentile_summary(records: list[dict]) -> dict:
    """p50 / p95 / max for each phase, plus error and timeout counts."""
    out = {"requests": len(records)}
    ok = [r for r in records if not r.get("error")]
    out["errors"] = len(records) - len(ok)
    out["timeouts"] = sum(1 for r in records if r.get("timed_out"))
    out["error_rate"] = round(out["errors"] / len(records), 4) if records else 0.0
    for phase in PHASES:
        vals = sorted(r[phase] for r in ok if r.get(phase) is not None)
        if not vals:
            continue
        if len(vals) == 1:
            p50 = p95 = vals[0]
        else:
            q = quantiles(vals, n=100, method="inclusive")
            p50, p95 = q[49], q[94]
        out[f"{phase}_p50"] = round(p50, 2)
        out[f"{phase}_p95"] = round(p95, 2)
        out[f"{phase}_max"] = round(vals[-1], 2)
    return out


def slowest_phase(rec: dict) -> str | None:
    """Which hop took longest: the one-line answer in a demo."""
    phases = {p: rec[p] for p in PHASES if p != "total_ms" and rec.get(p) is not None}
    return max(phases, key=phases.get) if phases else None
