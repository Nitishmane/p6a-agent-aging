"""Hosted agent batch: all 12 agent runs (A1, A2 x 6 conditions) in parallel inside one heavy slot.

  python -m p6a.hosted_batch --rate-a1 R1 --rate-a2 R2 --a1-peak-gb '{"none": 5.5, ...}' [--dry-run]

- Every run is our own child process (agent_run --backend hosted); nothing else is ever signalled.
- A2 runs start at once (small on disk). At most --max-a1-concurrent (3) A1 runs run at once (two
  waves), and an A1 run is admitted only while the projected peak of the running A1 checkpoint DBs
  keeps free disk at or above --min-free-gb (10 GB); otherwise starting is paused and logged.
  If free disk still falls below the floor, the newest A1 run is paused (SIGTERM; agent_run is
  resumable) and requeued; events are logged.
- After each A1 run: per-checkpoint sizes go to results/p6a/tables/<run>-checkpoint-sizes.csv,
  a ckpt_db_deleted event is logged with the DB size, then the DB is deleted.
- A run that fails is logged and the batch continues. When the P6a ledger reaches the budget,
  no new run is started (running runs stop themselves through the guard).
- At the end (or at --max-batch-hours) every child is stopped, and any agent server a child
  started (PID from its events.jsonl, command line checked) is stopped too.
Batch events: results/p6a/hosted-batch.jsonl.
"""
import argparse
import csv
import json
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time

import psutil

from . import hosted
from . import anon
from .common import RAW, RESULTS, ROOT, JsonlWriter, read_jsonl, utcnow

CONDS = ["none", "compaction", "pruning", "time_restart", "threshold_restart", "context_reset"]
SMALL_A1 = ("compaction", "context_reset")  # conversation state is trimmed, so the DB stays small
GB = 1e9
LOG = {"w": None}  # opened in main unless --dry-run


def ev(event, **kw):
    rec = {"t": utcnow(), "event": event, **kw}
    if LOG["w"]:
        LOG["w"].write(rec)
    print(json.dumps(rec), flush=True)


def free_bytes() -> int:
    return shutil.disk_usage(ROOT).free


def ckpt_files(run):
    base = RAW / run / "state" / "checkpoints.sqlite"
    return [p for p in (base, base.with_name(base.name + "-wal"), base.with_name(base.name + "-shm")) if p.exists()]


def ckpt_bytes(run) -> int:
    return sum(p.stat().st_size for p in ckpt_files(run))


class Job:
    def __init__(self, a, agent, cond):
        self.agent, self.cond = agent, cond
        self.run = f"agent-{agent.lower()}-{cond}-{a.suffix}"
        self.n = a.n_a1 if agent == "A1" else a.n_a2
        self.rate = a.rate_a1 if agent == "A1" else a.rate_a2
        self.every = a.every_a1 if agent == "A1" else a.every_a2
        self.peak = (a.peak.get(cond, max(a.peak.values())) * GB) if agent == "A1" else 0
        self.a = a
        self.proc = None
        self.started = None
        self.status = "queued"
        self.pauses = 0

    def cmd(self):
        a = self.a
        return [sys.executable, "-m", "p6a.agent_run", "--backend", "hosted", "--agent", self.agent,
                "--interactions", str(self.n), "--rate", str(self.rate), "--probe-start", str(a.probe_every),
                "--probe-every", str(a.probe_every), "--rejuv", self.cond, "--rejuv-every", str(self.every),
                "--rejuv-every-s", str(a.rejuv_every_s), "--footprint-growth-frac", str(a.growth),
                "--prune-cap", str(a.prune_cap), "--max-hours", str(a.max_hours), "--run-id", self.run]

    def done_already(self):
        return len(read_jsonl(RAW / self.run / "interactions.jsonl")) >= self.n

    def start(self):
        (RAW / self.run).mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(self.cmd(), cwd=ROOT, stdout=open(RAW / self.run / "driver.log", "a"),
                                     stderr=subprocess.STDOUT,
                                     env={**os.environ, "PYTHONPATH": str(ROOT / "src"), "MEM0_TELEMETRY": "False"})
        self.started = time.monotonic()
        self.status = "running"
        ev("run_started", run=self.run, pid=self.proc.pid, free_gb=round(free_bytes() / GB, 2),
           projected_peak_gb=round(self.peak / GB, 2), cmd=" ".join(self.cmd()[1:]))

    def remaining_growth(self):
        return max(0, self.peak - ckpt_bytes(self.run)) if self.agent == "A1" else 0

    def terminate(self, why, wait_s=90):
        if self.proc and self.proc.poll() is None:
            ev("run_sigterm", run=self.run, pid=self.proc.pid, why=why)
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(wait_s)
            except subprocess.TimeoutExpired:
                ev("run_sigkill", run=self.run, pid=self.proc.pid)
                self.proc.kill()
                self.proc.wait()


def export_and_delete_ckpt(job):
    files = ckpt_files(job.run)
    if not files:
        return
    size = sum(p.stat().st_size for p in files)
    out = RESULTS / "tables" / f"{job.run}-checkpoint-sizes.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(f"file:{files[0]}?mode=ro", uri=True)
    rows = con.execute("SELECT checkpoint_id, length(checkpoint), length(metadata) FROM checkpoints "
                       "ORDER BY checkpoint_id").fetchall()
    con.close()
    with open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["checkpoint_id", "checkpoint_bytes", "metadata_bytes"])
        w.writerows(rows)
    rec = {"t": utcnow(), "event": "ckpt_db_deleted", "bytes": size, "checkpoints": len(rows),
           "sizes_csv": str(out.relative_to(ROOT)), "policy": "hosted batch disk cap (export sizes, then delete)"}
    JsonlWriter(RAW / job.run / "events.jsonl").write(rec)
    for p in files:
        p.unlink()
    ev("ckpt_db_deleted", run=job.run, bytes=size, checkpoints=len(rows), csv=str(out.relative_to(ROOT)))


def stop_agent_servers(job):
    """Stop an agent server the run left behind: only PIDs its own events.jsonl recorded, and only
    if the command line is an agent_server for this run's state directory."""
    for e in read_jsonl(RAW / job.run / "events.jsonl"):
        if e.get("event") != "agent_started" or not e.get("pid"):
            continue
        try:
            p = psutil.Process(e["pid"])
            cl = " ".join(p.cmdline())
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if "p6a.agent_server" in cl and str(RAW / job.run / "state") in cl:
            ev("orphan_agent_server_stopped", run=job.run, pid=e["pid"])
            p.terminate()
            try:
                p.wait(20)
            except psutil.TimeoutExpired:
                p.kill()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate-a1", type=float, required=True)
    ap.add_argument("--rate-a2", type=float, required=True)
    ap.add_argument("--a1-peak-gb", required=True, help="JSON {condition: projected peak checkpoint GB}")
    ap.add_argument("--suffix", default="h1")
    ap.add_argument("--n-a1", type=int, default=1000)  # 1,000 (not 1,500): disk, orchestrator 2026-11-12
    ap.add_argument("--n-a2", type=int, default=1000)
    ap.add_argument("--every-a1", type=int, default=250)
    ap.add_argument("--every-a2", type=int, default=150)
    ap.add_argument("--probe-every", type=int, default=250)
    ap.add_argument("--prune-cap", type=int, default=250)
    ap.add_argument("--growth", type=float, default=0.1)  # pilot: footprint grew ~10% in 150 interactions; 0.2 may never fire
    ap.add_argument("--rejuv-every-s", type=float, default=3600)
    ap.add_argument("--max-hours", type=float, default=11, help="per-run time cap")
    ap.add_argument("--max-batch-hours", type=float, default=11.5)
    ap.add_argument("--min-free-gb", type=float, default=10)
    ap.add_argument("--margin-gb", type=float, default=0.5)
    ap.add_argument("--max-a1-concurrent", type=int, default=3)
    ap.add_argument("--disk-wait-abort-min", type=float, default=30,
                    help="give up on queued A1 runs if disk blocks them this long with nothing else running")
    ap.add_argument("--a1-run-hours", type=float, default=0,
                    help="expected A1 run length; an A1 run is not started unless it can finish before the "
                         "batch deadline (0: n_a1 / rate_a1 * 1.15)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    a.peak = json.loads(a.a1_peak_gb)
    if not a.dry_run:
        LOG["w"] = JsonlWriter(RESULTS / "hosted-batch.jsonl")

    jobs = [Job(a, "A2", c) for c in CONDS] + [Job(a, "A1", c) for c in CONDS]
    a1_queue = [j for j in jobs if j.agent == "A1"]
    a1_queue.sort(key=lambda j: (j.cond in SMALL_A1, -j.peak))  # biggest first; small ones fill gaps
    ev("batch_start", free_gb=round(free_bytes() / GB, 2), args=vars(a), spent_usd=round(hosted.spent(), 4),
       budget_usd=hosted.BUDGET_USD, a1_order=[j.run for j in a1_queue])
    if a.dry_run:
        for j in jobs:
            print(" ".join(j.cmd()))
        return

    stopping = {"flag": False}

    def _term(signum, _f):
        stopping["flag"] = True
    signal.signal(signal.SIGTERM, _term)
    signal.signal(signal.SIGINT, _term)

    t0 = time.monotonic()
    pending = []
    for j in jobs:
        if j.done_already():
            j.status = "complete"
            ev("run_skipped_complete", run=j.run)
            if j.agent == "A1":
                export_and_delete_ckpt(j)
        elif j.agent == "A2":
            pending.append(j)
    a1_queue = [j for j in a1_queue if j.status == "queued"]
    budget_closed = False
    disk_blocked_since = None
    last_disk_note = 0.0

    def running():
        return [j for j in jobs if j.status == "running"]

    run_h = a.a1_run_hours or a.n_a1 / a.rate_a1 / 3600 * 1.15

    def fits(j):
        if sum(1 for r in running() if r.agent == "A1") >= a.max_a1_concurrent:
            return False
        need = j.peak + sum(r.remaining_growth() for r in running() if r.agent == "A1")
        return free_bytes() - need >= (a.min_free_gb + a.margin_gb) * GB

    def time_left_h():
        return a.max_batch_hours - (time.monotonic() - t0) / 3600

    while True:
        # reap finished runs
        for j in running():
            rc = j.proc.poll()
            if rc is None:
                continue
            stop_agent_servers(j)
            evs = read_jsonl(RAW / j.run / "events.jsonl")
            n_done = len(read_jsonl(RAW / j.run / "interactions.jsonl"))
            budget = any(e.get("event") == "budget_stop" for e in evs)
            if j.status == "running" and getattr(j, "pausing", False):
                j.status, j.pausing = "queued", False
                ev("run_paused_disk", run=j.run, rc=rc, interactions=n_done)
                a1_queue.insert(0, j)
                continue
            j.status = "complete" if n_done >= j.n else ("budget_stop" if budget else
                                                          ("time_cap" if any(e.get("event") == "time_cap" for e in evs)
                                                           else "failed"))
            ev("run_finished", run=j.run, rc=rc, status=j.status, interactions=n_done,
               hours=round((time.monotonic() - j.started) / 3600, 3))
            if j.agent == "A1":
                try:
                    export_and_delete_ckpt(j)
                except Exception as e:  # noqa: BLE001 - keep the batch going, record it
                    ev("ckpt_export_failed", run=j.run, error=repr(e)[:300])

        if not budget_closed and hosted.spent() >= hosted.BUDGET_USD:
            budget_closed = True
            ev("budget_closed", spent_usd=round(hosted.spent(), 4))
        if stopping["flag"] or time.monotonic() - t0 >= a.max_batch_hours * 3600:
            ev("batch_stop_requested", reason="signal" if stopping["flag"] else "max_batch_hours")
            for j in running():
                j.terminate("batch stop")
            break

        # disk emergency: pause the newest A1 run
        if free_bytes() < a.min_free_gb * GB:
            a1r = sorted([j for j in running() if j.agent == "A1"], key=lambda j: j.started)
            if a1r and not getattr(a1r[-1], "pausing", False):
                j = a1r[-1]
                j.pausing = True
                j.pauses += 1
                ev("disk_floor", free_gb=round(free_bytes() / GB, 2), action="pause", run=j.run)
                j.terminate("disk floor")
                continue

        if not budget_closed:
            while pending:
                pending.pop(0).start()
            started_any = True
            while a1_queue and started_any:
                started_any = False
                for j in list(a1_queue):
                    if time_left_h() >= run_h and fits(j):
                        a1_queue.remove(j)
                        j.start()
                        started_any = True
                        break
            if a1_queue and time_left_h() < run_h:
                ev("a1_not_started_time", time_left_h=round(time_left_h(), 2), run_h=round(run_h, 2),
                   not_started=[j.run for j in a1_queue])
                for j in a1_queue:
                    j.status = "not_started_time"
                a1_queue = []
            if a1_queue:
                a1_running = [j for j in running() if j.agent == "A1"]
                if not running():
                    disk_blocked_since = disk_blocked_since or time.monotonic()
                    if time.monotonic() - disk_blocked_since >= a.disk_wait_abort_min * 60:
                        ev("disk_abort", free_gb=round(free_bytes() / GB, 2),
                           not_started=[j.run for j in a1_queue])
                        for j in a1_queue:
                            j.status = "not_started_disk"
                        a1_queue = []
                else:
                    disk_blocked_since = None
                if time.monotonic() - last_disk_note >= 600:
                    last_disk_note = time.monotonic()
                    ev("disk_wait", free_gb=round(free_bytes() / GB, 2), queued=[j.run for j in a1_queue],
                       a1_running=[j.run for j in a1_running])
        else:
            for j in pending + a1_queue:
                j.status = "not_started_budget"
            pending, a1_queue = [], []

        if not running() and not pending and not a1_queue:
            break
        time.sleep(15)

    # final cleanup: only our own children and the agent servers they recorded
    for j in jobs:
        if j.proc:
            j.terminate("final cleanup", wait_s=60)
            stop_agent_servers(j)
            if j.agent == "A1" and j.status in ("running", "queued"):
                try:
                    export_and_delete_ckpt(j)
                except Exception as e:  # noqa: BLE001
                    ev("ckpt_export_failed", run=j.run, error=repr(e)[:300])
    # anonymity rule: redact each finished run's files (incl. child-written logs) in place
    for j in jobs:
        try:
            sc, ch = anon.redact_tree(RAW / j.run)
            ev("anon_redacted", run=j.run, scanned=sc, changed=ch)
        except Exception as e:  # noqa: BLE001
            ev("anon_redact_failed", run=j.run, error=repr(e)[:300])
    ev("batch_end", statuses={j.run: j.status for j in jobs}, spent_usd=round(hosted.spent(), 4),
       free_gb=round(free_bytes() / GB, 2), hours=round((time.monotonic() - t0) / 3600, 3))


if __name__ == "__main__":
    main()
