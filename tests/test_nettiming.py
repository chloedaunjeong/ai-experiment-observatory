"""Network timing tests against a local HTTP server (no internet needed)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from observatory import nettiming


class _Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/redirect":
            self.send_response(302)
            self.send_header("Location", "/data")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = b"x" * 50_000
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture(scope="module")
def server():
    srv = HTTPServer(("127.0.0.1", 0), _Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_phases_recorded(server):
    rec, body = nettiming.timed_request(server + "/data?token=secret", purpose="test")
    assert rec["status_code"] == 200 and rec["error"] is None
    assert len(body) == rec["bytes"] == 50_000
    for ph in ["dns_ms", "tcp_connect_ms", "ttfb_ms", "transfer_ms", "total_ms"]:
        assert rec[ph] is not None and rec[ph] >= 0
    assert rec["tls_handshake_ms"] is None  # plain HTTP: no TLS hop
    assert "secret" not in rec["url"]  # query strings never logged
    assert rec["url"] == server + "/data"
    assert rec["total_ms"] >= rec["ttfb_ms"]


def test_redirect_followed(server):
    rec, body = nettiming.timed_request(server + "/redirect")
    assert rec["redirects"] == 1 and rec["status_code"] == 200 and len(body) == 50_000


def test_connection_error_is_recorded_not_raised():
    rec, _ = nettiming.timed_request("http://127.0.0.1:1/", timeout=2)
    assert rec["error"] and rec["status_code"] is None and rec["total_ms"] is not None


def test_log_and_summary(server, tmp_path):
    path = tmp_path / "network.jsonl"
    recs = [nettiming.timed_request(server + "/data", keep_body=False)[0] for _ in range(5)]
    recs.append(nettiming.timed_request("http://127.0.0.1:1/", timeout=2)[0])
    for r in recs:
        nettiming.log_event(r, path)
    lines = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(lines) == 6 and len({x["event_id"] for x in lines}) == 6
    s = nettiming.percentile_summary(recs)
    assert s["requests"] == 6 and s["errors"] == 1 and s["error_rate"] == round(1 / 6, 4)
    assert s["ttfb_ms_p50"] <= s["ttfb_ms_p95"] <= s["ttfb_ms_max"]
    assert nettiming.slowest_phase(recs[0]) in nettiming.PHASES
