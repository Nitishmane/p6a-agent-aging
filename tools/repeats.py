"""Repeat selected hosted runs on new workload seeds, with a hard spending stop.

  python tools/repeats.py preflight    # one chat call and one embedding call
  python tools/repeats.py smoke        # 60 interactions for each agent
  python tools/repeats.py batch        # the 16 runs; safe to start again after an interruption
  python tools/repeats.py dry-run      # print the commands, no calls
"""
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CAP_USD = 9.90  # new spending, below the owner's 10 USD limit to leave room for calls in flight
os.environ["P6A_BUDGET_USD"] = str(min(float(os.environ.get("P6A_BUDGET_USD", CAP_USD)), CAP_USD))
os.environ["MEM0_TELEMETRY"] = "False"

SEEDS = [20261111, 20261112, 20261113, 20261114]  # the first runs used 20261110
# (agent, condition, seed index). Seeds 1 and 2 go first so a budget stop leaves balanced sets.
RUNS = [(a, c, s) for s in (1, 2) for a, c in
        [("A1", "none"), ("A1", "context_reset"), ("A1", "pruning"), ("A2", "none"), ("A2", "compaction")]]
RUNS += [("A1", c, s) for s in (3, 4) for c in ("none", "context_reset", "pruning")]


def cases_dir(s):
    return ROOT / "cases_seeds" / str(SEEDS[s - 1])


def child_env(s=None):
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    if s:
        env.update(P6A_CASES=str(cases_dir(s)), P6A_CASE_SEED=str(SEEDS[s - 1]))
    return env


def command(agent, cond, run_id, n=1000, probe=250, every=None, rate=None):
    """Arguments of the first hosted batch (see each run's start event in events.jsonl)."""
    rate = rate or (0.17 if agent == "A1" else 0.07)
    every = every or (250 if agent == "A1" else 150)
    return [sys.executable, "-m", "p6a.agent_run", "--backend", "hosted", "--agent", agent,
            "--interactions", str(n), "--rate", str(rate), "--probe-start", str(probe), "--probe-every", str(probe),
            "--rejuv", cond, "--rejuv-every", str(every), "--rejuv-every-s", "3600",
            "--footprint-growth-frac", "0.1", "--prune-cap", "250", "--max-hours", "11", "--run-id", run_id]


def need_key():
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set in this shell. Skip the repeats and say so in NOTES.md.")


def preflight():
    need_key()
    from p6a import hosted
    c = hosted.Client(run_id="preflight")
    r = c.chat([{"role": "user", "content": "Reply with the word ready. /no_think"}], 8, purpose="preflight")
    v = c.embed(["preflight"], purpose="preflight")
    ledger = [json.loads(x) for x in open(hosted.LEDGER) if x.strip()][-2:]
    ok = bool(r["content"]) and len(v[0]) == hosted.EMBED_DIMS and all(x["cost_reported"] for x in ledger)
    print(json.dumps({"reply": r["content"], "embed_dims": len(v[0]), "providers": [x["provider"] for x in ledger],
                      "cost_reported": [x["cost_reported"] for x in ledger], "spent_usd": hosted.spent()}))
    if not ok:
        sys.exit("preflight failed. Do not change the model or provider; report this instead.")
    print("preflight passed")


def make_cases():
    for s in (1, 2, 3, 4):
        if not (cases_dir(s) / "manifest.json").exists():
            cases_dir(s).parent.mkdir(exist_ok=True)
            subprocess.run([sys.executable, "-m", "p6a.gen_cases"], env=child_env(s), cwd=ROOT, check=True,
                           stdout=subprocess.DEVNULL)


def smoke():
    need_key()
    make_cases()
    from p6a.common import RAW, read_jsonl
    for agent, cond in [("A1", "context_reset"), ("A2", "compaction")]:
        run_id = f"smoke-{agent.lower()}"
        subprocess.run(command(agent, cond, run_id, n=60, probe=30, every=30, rate=0.5),
                       env=child_env(1), cwd=ROOT, check=True)
        inter = read_jsonl(RAW / run_id / "interactions.jsonl")
        probes = read_jsonl(RAW / run_id / "probes.jsonl")
        actions = read_jsonl(RAW / run_id / "actions.jsonl")
        bad = sum(not x.get("ok") for x in inter)
        print(json.dumps({"run": run_id, "interactions": len(inter), "failed": bad, "probes": len(probes),
                          "probe_correct": sum(p["correct"] for p in probes), "actions": len(actions)}))
        if len(inter) != 60 or bad > 1 or not probes or not actions:
            sys.exit(f"smoke failed for {run_id}; see {RAW / run_id}")
    from p6a import hosted
    print(f"smoke passed, spent so far {hosted.spent():.4f} USD")


def batch(dry=False):
    from p6a import hosted_batch as hb, hosted, anon
    from p6a.common import RAW, RESULTS, JsonlWriter, read_jsonl

    class Job:
        def __init__(self, agent, cond, s):
            self.agent, self.cond, self.s = agent, cond, s
            self.run = f"agent-{agent.lower()}-{cond}-s{s}"
            self.proc, self.status, self.started = None, "queued", None

        def done(self):
            return len(read_jsonl(RAW / self.run / "interactions.jsonl")) >= 1000

        def start(self):
            (RAW / self.run).mkdir(parents=True, exist_ok=True)
            self.proc = subprocess.Popen(command(self.agent, self.cond, self.run), cwd=ROOT, env=child_env(self.s),
                                         stdout=open(RAW / self.run / "driver.log", "a"), stderr=subprocess.STDOUT)
            self.status, self.started = "running", time.monotonic()
            hb.ev("run_started", run=self.run, pid=self.proc.pid, seed=SEEDS[self.s - 1])

    jobs = [Job(*r) for r in RUNS]
    if dry:
        for j in jobs:
            print(j.run, " ".join(command(j.agent, j.cond, j.run)[1:]))
        print(f"{len(jobs)} runs, budget stop {hosted.BUDGET_USD} USD")
        return
    need_key()
    make_cases()
    if shutil.disk_usage(ROOT).free < 20e9:
        sys.exit("need at least 20 GB free")
    hb.LOG["w"] = JsonlWriter(RESULTS / "repeats.jsonl")
    hb.ev("batch_start", spent_usd=hosted.spent(), budget_usd=hosted.BUDGET_USD)

    def stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    for j in jobs:
        if j.done():
            j.status = "complete"
            if j.agent == "A1":
                hb.export_and_delete_ckpt(j)
    try:
        while True:
            for j in [j for j in jobs if j.status == "running"]:
                if j.proc.poll() is None:
                    continue
                hb.stop_agent_servers(j)
                evs = read_jsonl(RAW / j.run / "events.jsonl")
                n = len(read_jsonl(RAW / j.run / "interactions.jsonl"))
                j.status = "complete" if n >= 1000 else (
                    "budget_stop" if any(e["event"] == "budget_stop" for e in evs) else "failed")
                hb.ev("run_finished", run=j.run, status=j.status, interactions=n, spent_usd=hosted.spent(),
                      hours=round((time.monotonic() - j.started) / 3600, 3))
                if j.agent == "A1":
                    hb.export_and_delete_ckpt(j)
            queued = [j for j in jobs if j.status == "queued"]
            if hosted.spent() >= hosted.BUDGET_USD:
                for j in queued:
                    j.status = "not_started_budget"
                queued = []
            for j in queued:
                running_a1 = sum(x.agent == "A1" and x.status == "running" for x in jobs)
                if j.agent == "A2" or (running_a1 < 3 and shutil.disk_usage(ROOT).free > 10e9):
                    j.start()
            if not any(j.status in ("running", "queued") for j in jobs):
                break
            time.sleep(15)
    finally:
        for j in jobs:
            if j.proc and j.proc.poll() is None:
                j.proc.send_signal(signal.SIGTERM)
                try:
                    j.proc.wait(90)
                except subprocess.TimeoutExpired:
                    j.proc.kill()
                hb.stop_agent_servers(j)
        for j in jobs:
            if (RAW / j.run).exists():
                anon.redact_tree(RAW / j.run)
        hb.ev("batch_end", statuses={j.run: j.status for j in jobs}, spent_usd=hosted.spent())


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    actions = {"preflight": preflight, "smoke": smoke, "batch": batch, "dry-run": lambda: batch(dry=True)}
    if cmd not in actions:
        sys.exit(__doc__)
    actions[cmd]()
