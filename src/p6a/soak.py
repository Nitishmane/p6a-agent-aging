"""Runtime soak (R1/R2): open-loop trace replay at a fixed rate with 30 s samples.

  python -m p6a.soak --runtime R1 --mode capacity --concurrency 2 --duration-h 0.07 --run-id smoke-r1-cap
  python -m p6a.soak --runtime R1 --mode soak --rate 0.2 --duration-h 72 --run-id soak-r1-1

Outputs under results/p6a/raw/<run-id>/:
  samples.jsonl   one record per 30 s (process tree, runtime, service window, host)
  requests.jsonl  one record per request
  events.jsonl    start, resume, pause, stop, errors
  state.json      cursor for resuming
Resumable: rerunning with the same --run-id continues from the last logged request and
adopts the runtime process if it is still alive.
"""
import argparse
import asyncio
import json
import os
import statistics
import time

import httpx
import psutil

from . import runtimes, sampler
from .common import CASES, NO_THINK, RAW, SAMPLE_PERIOD_S, JsonlWriter, read_jsonl, utcnow
from .gen_cases import runtime_requests

MAX_INFLIGHT = 64
REQ_TIMEOUT_S = 180


def load_workload() -> list[list[dict]]:
    traces = read_jsonl(CASES / "traces.jsonl")
    reqs = []
    for t in traces:
        for msgs in runtime_requests(t):
            m = [{"role": "system", "content": t["system"]}] + [dict(x) for x in msgs]
            m[-1]["content"] += NO_THINK
            reqs.append(m)
    return reqs


def pct(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, round(q / 100 * (len(xs) - 1))))
    return xs[k]


async def one_request(client, rt, idx, messages, max_tokens):
    rec = {"idx": idx, "t_send": time.time(), "ok": False, "timeout": False, "status": None}
    t0 = time.monotonic()
    first = None
    n_chunks = 0
    usage = None
    try:
        async with client.stream("POST", f"{rt.url}/v1/chat/completions", timeout=REQ_TIMEOUT_S, json={
                "model": rt.model, "messages": messages, "max_tokens": max_tokens, "temperature": 0,
                "stream": True, "stream_options": {"include_usage": True}, **rt.extra_body}) as r:
            rec["status"] = r.status_code
            if r.status_code != 200:
                rec["error"] = (await r.aread()).decode(errors="replace")[:300]
                return rec
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                try:
                    d = json.loads(line[6:])
                except json.JSONDecodeError:
                    continue
                if d.get("usage"):
                    usage = d["usage"]
                for ch in d.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("content") or delta.get("reasoning") or delta.get("reasoning_content"):
                        n_chunks += 1
                        if first is None:
                            first = time.monotonic()
        rec["ok"] = True
    except httpx.TimeoutException:
        rec["timeout"] = True
    except httpx.HTTPError as e:
        rec["error"] = repr(e)[:300]
    end = time.monotonic()
    rec["latency_s"] = end - t0
    rec["ttft_s"] = (first - t0) if first else None
    rec["out_tokens"] = (usage or {}).get("completion_tokens", n_chunks)
    rec["in_tokens"] = (usage or {}).get("prompt_tokens")
    if first and rec["out_tokens"] and rec["out_tokens"] > 1 and end > first:
        rec["tok_per_s"] = (rec["out_tokens"] - 1) / (end - first)
    return rec


class Soak:
    def __init__(self, args):
        self.a = args
        self.dir = RAW / args.run_id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.samples = JsonlWriter(self.dir / "samples.jsonl")
        self.requests = JsonlWriter(self.dir / "requests.jsonl")
        self.events = JsonlWriter(self.dir / "events.jsonl")
        self.state_path = self.dir / "state.json"
        self.workload = load_workload()
        self.window: list[dict] = []
        self.offered_in_window = 0
        self.shed_in_window = 0
        self.inflight = 0
        self.paused = False
        self.rt = runtimes.make(args.runtime, self.dir)

    # resume ----------------------------------------------------------------
    def load_state(self):
        if self.state_path.exists():
            return json.loads(self.state_path.read_text())
        return None

    def save_state(self, **kw):
        st = self.load_state() or {}
        st.update(kw)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(st))
        os.replace(tmp, self.state_path)

    def adopt_or_start(self, st):
        pid = (st or {}).get("runtime_pid")
        if pid and psutil.pid_exists(pid):
            try:
                self.rt.proc = _Adopted(pid)
                self.rt.wait_ready(30)
                self.events.write({"t": utcnow(), "event": "adopt_runtime", "pid": pid})
                return
            except Exception as e:  # noqa: BLE001 - any failure means start fresh
                self.events.write({"t": utcnow(), "event": "adopt_failed", "pid": pid, "err": repr(e)})
                self.rt.proc = _Adopted(pid)
                self.rt.stop()
        secs = self.rt.start()
        self.events.write({"t": utcnow(), "event": "runtime_started", "pid": self.rt.proc.pid,
                           "ready_s": secs})
        self.save_state(runtime_pid=self.rt.proc.pid)

    # loops -----------------------------------------------------------------
    async def sample_loop(self, stop):
        own = {os.getpid()}
        psutil.cpu_percent(interval=None)
        harness = psutil.Process(os.getpid())
        k = 0
        while not stop.is_set():
            t = time.time()
            procs = self.rt.tree()
            own |= {p.pid for p in procs}
            win, self.window = self.window, []
            offered, self.offered_in_window = self.offered_in_window, 0
            shed, self.shed_in_window = self.shed_in_window, 0
            lat = [r["latency_s"] for r in win if r["ok"]]
            rec = {"t": t, "ts": utcnow(), "run_id": self.a.run_id, "runtime": self.rt.name,
                   "elapsed_s": self.elapsed(), "paused": self.paused, "inflight": self.inflight,
                   "offered": offered, "shed": shed, "completed": len(lat),
                   "errors": sum(1 for r in win if not r["ok"] and not r["timeout"]),
                   "timeouts": sum(1 for r in win if r["timeout"]),
                   "lat_p50": pct(lat, 50), "lat_p99": pct(lat, 99),
                   "ttft_p50": pct([r["ttft_s"] for r in win if r.get("ttft_s")], 50),
                   "ttft_p99": pct([r["ttft_s"] for r in win if r.get("ttft_s")], 99),
                   "tps_mean": statistics.fmean(x) if (x := [r["tok_per_s"] for r in win
                                                             if r.get("tok_per_s")]) else None,
                   **sampler.proc_tree_stats(procs, "rt"),
                   **sampler.proc_tree_stats([harness], "harness"),
                   **await asyncio.to_thread(self.rt.runtime_stats),
                   **await asyncio.to_thread(sampler.host_stats)}
            if k % 20 == 0:  # every 10 min
                rec["co_tenants"] = await asyncio.to_thread(sampler.co_tenants, own)
            self.samples.write(rec)
            self.save_state(elapsed_s=rec["elapsed_s"])
            k += 1
            try:
                await asyncio.wait_for(stop.wait(), timeout=max(0.0, SAMPLE_PERIOD_S - (time.time() - t)))
            except asyncio.TimeoutError:
                pass

    def elapsed(self):
        return self.base_elapsed + (time.monotonic() - self.t_mono0)

    async def fire(self, client, idx):
        self.inflight += 1
        try:
            rec = await one_request(client, self.rt, idx, self.workload[idx % len(self.workload)],
                                    self.a.max_tokens)
        finally:
            self.inflight -= 1
        rec["elapsed_s"] = self.elapsed()
        self.requests.write(rec)
        self.window.append(rec)

    async def open_loop(self, client, stop, start_idx):
        idx = start_idx
        period = 1.0 / self.a.rate
        next_t = time.monotonic()
        tasks = set()
        pause_every = self.a.pause_every_min * 60 if self.a.pause_every_min else None
        while self.elapsed() < self.a.duration_h * 3600:
            if pause_every and self.elapsed() % (pause_every + self.a.pause_min * 60) >= pause_every:
                if not self.paused:
                    self.paused = True
                    self.events.write({"t": utcnow(), "event": "pause_start", "elapsed_s": self.elapsed()})
                await asyncio.sleep(1)
                next_t = time.monotonic()
                continue
            if self.paused:
                self.paused = False
                self.events.write({"t": utcnow(), "event": "pause_end", "elapsed_s": self.elapsed()})
            now = time.monotonic()
            if now < next_t:
                await asyncio.sleep(next_t - now)
            next_t += period
            self.offered_in_window += 1
            if self.inflight >= MAX_INFLIGHT:
                self.shed_in_window += 1
                self.requests.write({"idx": idx, "t_send": time.time(), "ok": False, "shed": True,
                                     "timeout": False, "elapsed_s": self.elapsed()})
            else:
                t = asyncio.create_task(self.fire(client, idx))
                tasks.add(t)
                t.add_done_callback(tasks.discard)
            idx += 1
            if idx % 50 == 0:
                self.save_state(next_idx=idx, elapsed_s=self.elapsed())
        if tasks:
            await asyncio.wait(tasks, timeout=REQ_TIMEOUT_S)
        stop.set()

    async def closed_loop(self, client, stop, start_idx):
        counter = {"i": start_idx}

        async def worker():
            while self.elapsed() < self.a.duration_h * 3600:
                i = counter["i"]
                counter["i"] += 1
                self.offered_in_window += 1
                await self.fire(client, i)

        await asyncio.gather(*[worker() for _ in range(self.a.concurrency)])
        stop.set()

    async def run(self):
        st = self.load_state()
        self.base_elapsed = (st or {}).get("elapsed_s", 0.0)
        done = read_jsonl(self.dir / "requests.jsonl")
        start_idx = max((r["idx"] for r in done), default=-1) + 1
        self.t_mono0 = time.monotonic()
        self.events.write({"t": utcnow(), "event": "resume" if st else "start", "mode": self.a.mode,
                           "rate": self.a.rate, "concurrency": self.a.concurrency, "start_idx": start_idx,
                           "base_elapsed_s": self.base_elapsed, "args": vars(self.a)})
        self.save_state(args=vars(self.a))
        await asyncio.to_thread(self.adopt_or_start, st)
        stop = asyncio.Event()
        limits = httpx.Limits(max_connections=MAX_INFLIGHT + 4, max_keepalive_connections=8)
        async with httpx.AsyncClient(limits=limits) as client:
            sampler_task = asyncio.create_task(self.sample_loop(stop))
            if self.a.mode == "capacity":
                await self.closed_loop(client, stop, start_idx)
            else:
                await self.open_loop(client, stop, start_idx)
            await sampler_task
        self.save_state(elapsed_s=self.elapsed(), finished=True)
        self.events.write({"t": utcnow(), "event": "finished", "elapsed_s": self.elapsed()})
        if not self.a.keep_runtime:
            self.rt.stop()
            self.events.write({"t": utcnow(), "event": "runtime_stopped"})


class _Adopted:
    """Popen stand-in for a runtime process started by an earlier harness instance."""

    def __init__(self, pid):
        self.pid = pid
        self.returncode = None

    def poll(self):
        return None if psutil.pid_exists(self.pid) else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True, choices=["R1", "R2", "STUB"])
    ap.add_argument("--mode", choices=["soak", "capacity"], default="soak")
    ap.add_argument("--rate", type=float, default=0.1, help="requests/s, open loop")
    ap.add_argument("--concurrency", type=int, default=4, help="closed-loop workers (capacity mode)")
    ap.add_argument("--duration-h", type=float, required=True)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--pause-every-min", type=float, default=0, help="thermal control: run this long...")
    ap.add_argument("--pause-min", type=float, default=0, help="...then pause load this long")
    ap.add_argument("--keep-runtime", action="store_true")
    ap.add_argument("--run-id", required=True)
    asyncio.run(Soak(ap.parse_args()).run())


if __name__ == "__main__":
    main()
