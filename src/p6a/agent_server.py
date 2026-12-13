"""Hosts one agent in its own process so restart and RSS are those of a real agent process.

  python -m p6a.agent_server --agent A1 --workdir results/p6a/raw/<run>/state [--backend hosted --port N]

POST /interact {"text"}    POST /probe {"question"}
POST /op {"op": compact|prune|context_reset|flush_cache, "cap"}
Hosted backend: each response carries api_* fields (calls, latency, retries, HTTP errors, tokens,
cost); a call refused by the budget guard returns 402 {"budget_exceeded": true}.
GET  /stats (cached after each call, so it never waits behind a long interaction)
GET  /health
"""
import argparse
import json
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import agents, hosted
from .common import AGENT_URL

LOCK = threading.Lock()
AGENT = None
STATS: dict = {}


def refresh_stats():
    STATS.clear()
    STATS.update(AGENT.stats(), t=time.time())


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, obj):
        body = json.dumps(obj, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"ok": True, "agent": AGENT.name})
        elif self.path == "/stats":
            self._send(200, dict(STATS))
        else:
            self._send(404, {})

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        client = getattr(AGENT, "client", None) if getattr(AGENT, "backend", "local") == "hosted" else None
        try:
            with LOCK:
                if client:
                    client.acc.reset()
                    client.purpose = req.get("op") or self.path.strip("/")
                if self.path == "/interact":
                    out = AGENT.interact(req["text"])
                elif self.path == "/probe":
                    out = AGENT.probe(req["question"])
                elif self.path == "/op":
                    op = req["op"]
                    out = AGENT.prune(int(req["cap"])) if op == "prune" else getattr(AGENT, op)()
                else:
                    return self._send(404, {})
                refresh_stats()
                if client:
                    out = {**out, **client.acc.summary()}
            self._send(200, out)
        except Exception as e:  # noqa: BLE001 - report every agent failure to the driver
            budget = isinstance(e, hosted.BudgetExceeded) or "BudgetExceeded" in repr(e)
            body = {"error": repr(e)[:500], "trace": traceback.format_exc()[-2000:], "budget_exceeded": budget}
            if client:
                body.update(client.acc.summary())
            self._send(402 if budget else 500, body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=["A1", "A2"])
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--backend", default="local", choices=["local", "hosted"])
    ap.add_argument("--port", type=int, default=int(AGENT_URL.rsplit(":", 1)[1]))
    a = ap.parse_args()
    global AGENT
    AGENT = agents.make(a.agent, Path(a.workdir), a.backend)
    refresh_stats()
    ThreadingHTTPServer(("127.0.0.1", a.port), H).serve_forever()


if __name__ == "__main__":
    main()
