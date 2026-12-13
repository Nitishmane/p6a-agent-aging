"""Agent run (A1/A2): grow state by interaction count, probe it, apply one rejuvenation action.

  python -m p6a.agent_run --agent A1 --interactions 600 --rate 0.05 --probe-every 150 \
      --rejuv compaction --rejuv-every 300 --run-id agent-a1-compaction

--rate 0 means closed loop (the next interaction is sent when the previous one finishes).
--backend local (default): agents use R1, which this script starts and stops.
--backend hosted: agents call OpenRouter (hosted.py); no local runtime is started, the agent
  server gets its own free loopback port (so runs can go in parallel), and interaction/probe
  records carry API latency, retries and HTTP errors. A 402 from the budget guard stops the run
  cleanly with a "budget_stop" event.
Rejuvenation actions (one per run):
  none | time_restart (--rejuv-every-s) | threshold_restart (--rss-threshold-mb)
  | cache_flush (local) | context_reset | compaction | pruning (--prune-cap)
  the last four use --rejuv-every
Each action is bracketed by a probe right before and right after it.

Outputs under results/p6a/raw/<run-id>/: interactions.jsonl, probes.jsonl, actions.jsonl,
samples.jsonl, events.jsonl, state.json, state/ (agent persistent state). Resumable.
"""
import argparse
import json
import os
import queue
import signal
import socket
import subprocess
import sys
import threading
import time

import httpx
import psutil

from . import runtimes, sampler
from .gen_cases import expected_answer
from .common import AGENT_URL, CASES, RAW, SAMPLE_PERIOD_S, JsonlWriter, read_jsonl, utcnow

HTTP_TIMEOUT = 900


def score(reply: str, answer: str) -> bool:
    return answer.lower() in (reply or "").lower()


def free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class NoRuntime:
    """Hosted backend: there is no local runtime to start, sample or flush."""

    def start(self):
        return 0.0

    def stop(self):
        pass

    def tree(self):
        return []

    def runtime_stats(self):
        return {}

    def flush_cache(self):
        return {"note": "no local runtime (hosted backend)"}


class AgentProc:
    def __init__(self, agent, workdir, log, backend="local", port=None, run_id=""):
        self.agent, self.workdir, self.log = agent, workdir, log
        self.backend, self.run_id = backend, run_id
        self.port = port or int(AGENT_URL.rsplit(":", 1)[1])
        self.url = f"http://127.0.0.1:{self.port}"
        self.proc = None

    def start(self, timeout_s=300) -> float:
        t0 = time.monotonic()
        self.proc = subprocess.Popen([sys.executable, "-m", "p6a.agent_server", "--agent", self.agent,
                                      "--workdir", str(self.workdir), "--backend", self.backend,
                                      "--port", str(self.port)], stdout=open(self.log, "a"),
                                     stderr=subprocess.STDOUT, start_new_session=True,
                                     env={**os.environ, "MEM0_TELEMETRY": "False", "P6A_RUN_ID": self.run_id})
        while time.monotonic() - t0 < timeout_s:
            if self.proc.poll() is not None:
                raise RuntimeError(f"agent server exited {self.proc.returncode}; see {self.log}")
            try:
                if httpx.get(f"{self.url}/health", timeout=2).status_code == 200:
                    return time.monotonic() - t0
            except httpx.HTTPError:
                pass
            time.sleep(0.2)
        raise TimeoutError("agent server not healthy")

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(30)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        self.proc = None

    def restart(self) -> float:
        self.stop()
        return self.start()

    def tree(self):
        if not self.proc:
            return []
        try:
            p = psutil.Process(self.proc.pid)
            return [p] + p.children(recursive=True)
        except psutil.NoSuchProcess:
            return []


class Run:
    def __init__(self, a):
        self.a = a
        self.dir = RAW / a.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.w = {k: JsonlWriter(self.dir / f"{k}.jsonl")
                  for k in ("interactions", "probes", "actions", "samples", "events")}
        self.state_path = self.dir / "state.json"
        self.inter = read_jsonl(CASES / "interactions.jsonl")
        self.probe_set = read_jsonl(CASES / "probe.jsonl")
        self.hosted = a.backend == "hosted"
        self.rt = NoRuntime() if self.hosted else runtimes.make("R1", self.dir)
        port = (a.port or free_loopback_port()) if self.hosted else a.port
        self.agent = AgentProc(a.agent, self.dir / "state", self.dir / "agent.log", a.backend, port, a.run_id)
        self.url = self.agent.url
        self.budget_hit = False
        self.q: queue.Queue = queue.Queue()
        self.stop_ev = threading.Event()
        self.down = threading.Event()  # set while the agent is unavailable
        self.last_rss = 0
        self.fp_baseline = None  # agent footprint 60 s after the latest (re)start
        self.last_restart = time.monotonic()
        self.client = httpx.Client(timeout=HTTP_TIMEOUT)

    def save_state(self, **kw):
        st = json.loads(self.state_path.read_text()) if self.state_path.exists() else {}
        st.update(kw)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st))
        os.replace(tmp, self.state_path)

    # threads -----------------------------------------------------------------
    def arrivals(self, start_n):
        n, period, nxt = start_n, (1 / self.a.rate if self.a.rate else 0), time.monotonic()
        while n < self.a.interactions and not self.stop_ev.is_set():
            if period:
                time.sleep(max(0.0, nxt - time.monotonic()))
                nxt += period
                self.q.put((n, time.time()))
            else:
                self.q.put((n, None))  # closed loop: arrival time = dispatch time
                while self.q.qsize() > 0 and not self.stop_ev.is_set():
                    time.sleep(0.05)
            n += 1
        self.q.put(None)

    def samples(self):
        own = {os.getpid()}
        psutil.cpu_percent(interval=None)
        k = 0
        while not self.stop_ev.is_set():
            t = time.time()
            ap, rp = self.agent.tree(), self.rt.tree()
            own |= {p.pid for p in ap + rp}
            try:
                st = self.client.get(f"{self.url}/stats", timeout=5).json()
            except (httpx.HTTPError, ValueError):
                st = {"stats_ok": False}
            rec = {"t": t, "ts": utcnow(), "run_id": self.a.run_id, "agent": self.a.agent,
                   "elapsed_s": self.elapsed(), "queue_len": self.q.qsize(), "agent_down": self.down.is_set(),
                   **sampler.proc_tree_stats(ap, "agent"), **sampler.proc_tree_stats(rp, "rt"),
                   **{f"st_{k2}": v for k2, v in st.items()}, **self.rt.runtime_stats(), **sampler.host_stats()}
            self.last_rss = rec["agent_footprint"]  # footprint, not RSS: see sampler.py
            if self.fp_baseline is None and time.monotonic() - self.last_restart >= 60 and self.last_rss:
                self.fp_baseline = self.last_rss
                self.w["events"].write({"t": utcnow(), "event": "footprint_baseline", "bytes": self.last_rss})
            if k % 20 == 0:
                rec["co_tenants"] = sampler.co_tenants(own)
            self.w["samples"].write(rec)
            k += 1
            self.stop_ev.wait(max(0.0, SAMPLE_PERIOD_S - (time.time() - t)))

    def elapsed(self):
        return self.base_elapsed + time.monotonic() - self.t0

    # probes and actions --------------------------------------------------------
    def run_probe(self, n, tag):
        t0 = time.monotonic()
        correct = 0
        eligible = [p for p in self.probe_set if p["planted_at"] < n]  # only facts already planted
        if not eligible:
            return None
        for p in eligible:
            if self.budget_hit:
                break
            try:
                resp = self.client.post(f"{self.url}/probe", json={"question": p["question"]})
                r = resp.json()
                if resp.status_code == 402 or r.get("budget_exceeded"):
                    self.budget_stop("probe", n)
                    break
            except httpx.HTTPError as e:
                r = {"reply": None, "error": repr(e)}
            want, stale = expected_answer(p, n)
            ok = score(r.get("reply"), want)
            correct += ok
            self.w["probes"].write({"n": n, "tag": tag, "probe_id": p["probe_id"], "answer": want,
                                    "corrected": stale is not None,
                                    "stale_answer_given": bool(stale) and score(r.get("reply"), stale),
                                    "reply": r.get("reply"), "correct": ok, "retrieval_s": r.get("retrieval_s"),
                                    "error": r.get("error"), "t": time.time(),
                                    **{k: v for k, v in r.items() if k.startswith(("api_", "http_"))}})
        if self.budget_hit:
            return None
        acc = correct / len(eligible)
        self.w["events"].write({"t": utcnow(), "event": "probe", "n": n, "tag": tag, "accuracy": acc,
                                "n_eligible": len(eligible),
                                "seconds": time.monotonic() - t0})
        return acc

    def due(self, n):
        a = self.a
        if a.rejuv == "none":
            return False
        if a.rejuv == "time_restart":
            return time.monotonic() - self.last_restart >= a.rejuv_every_s
        if a.rejuv == "threshold_restart":
            if a.footprint_growth_frac:
                return self.fp_baseline is not None and self.last_rss >= self.fp_baseline * (1 + a.footprint_growth_frac)
            return self.last_rss >= a.rss_threshold_mb * 2**20
        return n > 0 and n % a.rejuv_every == 0

    def act(self, n):
        a = self.a
        acc_before = self.run_probe(n, "pre_action")
        st_before = self.client.get(f"{self.url}/stats").json()
        rss_before = self.last_rss
        self.down.set()
        t_start = time.time()
        t0 = time.monotonic()
        detail = {}
        if a.rejuv in ("time_restart", "threshold_restart"):
            detail["ready_s"] = self.agent.restart()
            detail["fp_baseline"] = self.fp_baseline
            self.last_restart = time.monotonic()
            self.fp_baseline = None
        elif a.rejuv == "cache_flush":
            detail = self.rt.flush_cache()
        elif a.rejuv == "context_reset":
            detail = self.client.post(f"{self.url}/op", json={"op": "context_reset"}).json()
        elif a.rejuv == "compaction":
            detail = self.client.post(f"{self.url}/op", json={"op": "compact"}).json()
        elif a.rejuv == "pruning":
            detail = self.client.post(f"{self.url}/op", json={"op": "prune", "cap": a.prune_cap}).json()
        downtime = time.monotonic() - t0
        t_end = time.time()
        self.down.clear()
        st_after = self.client.get(f"{self.url}/stats").json()
        acc_after = self.run_probe(n, "post_action")
        self.w["actions"].write({"n": n, "action": a.rejuv, "t_start": t_start, "t_end": t_end,
                                 "downtime_s": downtime, "detail": detail, "rss_before": rss_before,
                                 "acc_before": acc_before, "acc_after": acc_after,
                                 "stats_before": st_before, "stats_after": st_after})

    def budget_stop(self, where, n):
        if not self.budget_hit:
            self.budget_hit = True
            self.w["events"].write({"t": utcnow(), "event": "budget_stop", "where": where, "n": n})
        self.stop_ev.set()

    # main ----------------------------------------------------------------------
    def run(self):
        st = json.loads(self.state_path.read_text()) if self.state_path.exists() else None
        self.base_elapsed = (st or {}).get("elapsed_s", 0.0)
        done = read_jsonl(self.dir / "interactions.jsonl")
        start_n = max((r["n"] for r in done), default=-1) + 1
        self.t0 = time.monotonic()
        self.w["events"].write({"t": utcnow(), "event": "resume" if st else "start", "start_n": start_n,
                                "args": vars(self.a)})
        self.save_state(args=vars(self.a))
        ready = self.rt.start()
        self.w["events"].write({"t": utcnow(), "event": "runtime_started", "ready_s": ready})
        ready = self.agent.start()
        self.w["events"].write({"t": utcnow(), "event": "agent_started", "ready_s": ready,
                                "pid": self.agent.proc.pid, "port": self.agent.port, "backend": self.a.backend})
        threads = [threading.Thread(target=self.samples, daemon=True),
                   threading.Thread(target=self.arrivals, args=(start_n,), daemon=True)]
        for t in threads:
            t.start()
        try:
            self.dispatch()
        finally:
            self.save_state(elapsed_s=self.elapsed())
            self.stop_ev.set()
            threads[0].join(SAMPLE_PERIOD_S + 5)
            self.agent.stop()
            self.rt.stop()
            self.w["events"].write({"t": utcnow(), "event": "stopped", "elapsed_s": self.elapsed(),
                                    "budget_stop": self.budget_hit})

    def dispatch(self):
        while (item := self.q.get()) is not None:
            n, t_arr = item
            t_start = time.time()
            rec = {"n": n, "kind": self.inter[n]["kind"], "t_arrive": t_arr or t_start, "t_start": t_start,
                   "queue_delay_s": t_start - (t_arr or t_start)}
            try:
                r = self.client.post(f"{self.url}/interact", json={"text": self.inter[n]["content"]})
                out = r.json()
                rec["ok"] = r.status_code == 200
                rec.update({k: v for k, v in out.items() if k != "trace"})
            except httpx.HTTPError as e:
                rec.update(ok=False, error=repr(e)[:300])
            rec["t_end"] = time.time()
            rec["elapsed_s"] = self.elapsed()
            self.w["interactions"].write(rec)
            if rec.get("budget_exceeded"):
                self.budget_stop("interact", n)  # recorded with ok=False, then the run stops
                break
            if n % 25 == 0:
                self.save_state(elapsed_s=self.elapsed())
            if n + 1 >= self.a.probe_start and (n + 1 - self.a.probe_start) % self.a.probe_every == 0:
                self.run_probe(n + 1, "scheduled")
            if self.budget_hit:
                break
            if self.due(n + 1):
                self.act(n + 1)
            if self.budget_hit:
                break
            if self.elapsed() >= self.a.max_hours * 3600:
                self.w["events"].write({"t": utcnow(), "event": "time_cap", "n": n})
                self.stop_ev.set()
                break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", required=True, choices=["A1", "A2"])
    ap.add_argument("--interactions", type=int, required=True)
    ap.add_argument("--rate", type=float, default=0.0)
    ap.add_argument("--probe-start", type=int, default=150, help="first probe after this many interactions")
    ap.add_argument("--probe-every", type=int, default=150)
    ap.add_argument("--rejuv", default="none", choices=["none", "time_restart", "threshold_restart",
                                                          "cache_flush", "context_reset", "compaction", "pruning"])
    ap.add_argument("--backend", default="local", choices=["local", "hosted"])
    ap.add_argument("--port", type=int, default=0, help="agent server port (0: 11700 local, a free port hosted)")
    ap.add_argument("--rejuv-every", type=int, default=300)
    ap.add_argument("--rejuv-every-s", type=float, default=3600)
    ap.add_argument("--rss-threshold-mb", type=float, default=2048, help="restart when agent phys_footprint exceeds this")
    ap.add_argument("--footprint-growth-frac", type=float, default=0.0,
                    help="threshold_restart when footprint exceeds its post-restart baseline by this fraction")
    ap.add_argument("--prune-cap", type=int, default=200)
    ap.add_argument("--max-hours", type=float, default=12)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args()
    if a.backend == "hosted" and a.rejuv == "cache_flush":
        ap.error("cache_flush needs a local runtime; the hosted arm uses context_reset")

    def _term(signum, _frame):  # stop cleanly (agent server stopped in Run.run's finally)
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, _term)
    Run(a).run()


if __name__ == "__main__":
    main()
