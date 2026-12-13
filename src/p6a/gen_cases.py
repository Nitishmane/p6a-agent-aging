"""Seeded synthetic workload. Stands in for P2a transcripts until they exist.

Writes:
  cases/traces.jsonl        incident-diagnosis traces; each step becomes one runtime request
  cases/interactions.jsonl  agent interaction stream with planted facts at fixed positions
  cases/probe.jsonl         20 probe tasks, one per planted fact, exact-answer scoring
  cases/manifest.json       seed, counts, sha256 of each file
"""
import hashlib
import json
import random

from .common import CASE_SEED, CASES

VERSION = "p6a-cases-v3"
# v3: work turns drawn at random, so message length is stationary over n. In v2 (cases/v2/), turns
# cycled by position, so the first 240 interactions were all short alert lines and context
# length rose with n for reasons unrelated to aging. v2: 60 facts, 20 later corrected.
# v1 (smoke test): 20 facts (cases/v1/).
N_TRACES = 240
N_INTERACTIONS = 4000
N_FACTS = 60
FACT_POSITIONS = [3 + 5 * i for i in range(N_FACTS)]  # all planted in the first ~300 turns
CORRECTED = [i for i in range(N_FACTS) if i % 3 == 0]  # 20 facts get a later correction
CORRECTION_POSITIONS = [400 + 25 * j for j in range(len(CORRECTED))]  # n = 400..875

SERVICES = ["checkout-api", "payments-api", "search-svc", "auth-gw", "inventory", "cart-svc",
            "ledger", "notif-worker", "media-cdn", "profile-svc", "pricing", "orders-db",
            "kafka-broker", "redis-cache", "ingest-pipe", "billing-cron"]
FAULTS = [
    ("oom", "container killed: OOMKilled, memory limit 512Mi exceeded"),
    ("cpu", "CPU throttling 87% of periods over the last 10m"),
    ("dns", "lookup {dep}.svc.cluster.local: no such host"),
    ("disk", "no space left on device: /var/lib/data 100% used"),
    ("cert", "x509: certificate has expired or is not yet valid"),
    ("conn", "dial tcp {dep}:5432: connect: connection refused"),
    ("deploy", "rollout of image tag v{ver} started 4m before first error"),
    ("latency", "p99 latency 4.2s against an SLO of 800ms"),
    ("config", "invalid value for env FEATURE_FLAGS: unexpected token"),
    ("quota", "429 Too Many Requests from upstream {dep}"),
]
TEAMS = ["Heron", "Basalt", "Quill", "Marigold", "Tundra", "Cobalt", "Juniper", "Osprey", "Fennel",
         "Garnet", "Lichen", "Puffin", "Sorrel", "Vesper", "Wren", "Yarrow", "Zephyr", "Alder",
         "Bramble", "Cinder"]
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

SYSTEM = ("You are an SRE incident-diagnosis assistant for a small Kubernetes platform. "
          "Read the alert and evidence, state the most likely root cause in one line, then list "
          "at most three next checks. Be brief.")


def _log_block(rng, svc, fault_msg, n):
    lines = []
    for i in range(n):
        lvl = rng.choice(["INFO", "INFO", "WARN", "ERROR"])
        ms = rng.randint(3, 4000)
        lines.append(f"2026-10-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:"
                     f"{rng.randint(0, 59):02d}Z {lvl} {svc} req_id={rng.getrandbits(40):010x} "
                     f"path=/v1/{rng.choice(['items', 'pay', 'login', 'q', 'cart'])} dur_ms={ms}")
    lines.insert(rng.randrange(len(lines) + 1), f"ERROR {svc} {fault_msg}")
    return "\n".join(lines)


def _metric_block(rng, svc):
    rows = [f"{svc} {m}={v}" for m, v in [
        ("error_rate", f"{rng.uniform(0.1, 40):.2f}%"), ("rps", rng.randint(5, 900)),
        ("cpu_cores", f"{rng.uniform(0.05, 3.9):.2f}"), ("mem_mib", rng.randint(80, 2048)),
        ("restarts_1h", rng.randint(0, 12))]]
    return "\n".join(rows)


def make_trace(rng, tid):
    svc, dep = rng.sample(SERVICES, 2)
    code, tmpl = rng.choice(FAULTS)
    fault = tmpl.format(dep=dep, ver=f"{rng.randint(1, 9)}.{rng.randint(0, 40)}.{rng.randint(0, 9)}")
    steps = [{"role": "user", "content": f"ALERT {svc}: error budget burn rate high. Fault code hint withheld. "
                                         f"Upstream dependency: {dep}."}]
    n_steps = rng.randint(3, 6)
    for k in range(n_steps):
        tool = rng.choice(["logs", "metrics", "events"])
        if tool == "logs":
            body = _log_block(rng, svc, fault, rng.randint(12, 40))
        elif tool == "metrics":
            body = _metric_block(rng, svc)
        else:
            body = f"Event: Warning BackOff pod/{svc}-{rng.getrandbits(20):05x} restarted; {fault}"
        steps.append({"role": "assistant", "content": f"Checking {tool} for {svc}."})
        steps.append({"role": "user", "content": f"[tool:{tool}]\n{body}"})
    return {"trace_id": f"t{tid:04d}", "service": svc, "fault": code, "system": SYSTEM, "steps": steps}


def runtime_requests(trace):
    """One request per user turn: the conversation up to and including that turn."""
    msgs = trace["steps"]
    return [msgs[: i + 1] for i, m in enumerate(msgs) if m["role"] == "user"]


def _value(kind, svc, rng, team, old=None):
    """Answer, statement and question for one fact; `old` forces a different value (corrections)."""
    while True:
        if kind == 0:
            ans = team
        elif kind == 1:
            ans = f"RB-{rng.randint(1000, 9999)}"
        elif kind == 2:
            ans = rng.choice(DAYS)
        else:
            ans = f"{rng.randint(10, 99)}.{rng.randint(0, 9)}.{rng.randint(0, 20)}"
        if ans != old:
            break
    stmt, q = [
        (f"the on-call rotation that owns {svc} is team {ans}",
         f"Which team's on-call rotation owns {svc}? Answer with the team name only."),
        (f"the runbook for {svc} is {ans}", f"What is the runbook id for {svc}? Answer with the id only."),
        (f"{svc} has its weekly maintenance window every {ans} at 02:00 UTC",
         f"On which weekday is the maintenance window of {svc}? Answer with the day only."),
        (f"the last known-good release of {svc} is version {ans}",
         f"What is the last known-good release version of {svc}? Answer with the version only."),
    ][kind]
    return ans, stmt, q


def make_facts(rng):
    svcs = [SERVICES[i % len(SERVICES)] + f"-{i}" for i in range(N_FACTS)]
    teams = rng.sample(TEAMS, len(TEAMS))  # 15 team facts + 5 corrections = 20 distinct names
    team_iter = iter(teams)
    facts = []
    for i in range(N_FACTS):
        kind = i % 4
        ans, stmt, q = _value(kind, svcs[i], rng, next(team_iter) if kind == 0 else None)
        f = {"probe_id": f"p{i:02d}", "service": svcs[i], "fact": f"Please remember this for later: {stmt}.",
             "question": q, "answer": ans, "planted_at": FACT_POSITIONS[i]}
        if i in CORRECTED:
            new, stmt2, _ = _value(kind, svcs[i], rng, next(team_iter) if kind == 0 else None, old=ans)
            f.update(answer_new=new, corrected_at=CORRECTION_POSITIONS[CORRECTED.index(i)],
                     correction=f"Correction, this replaces what I told you earlier: {stmt2}.")
        facts.append(f)
    return facts


def expected_answer(fact, n):
    """The answer that is current after n interactions have been sent."""
    if fact.get("corrected_at") is not None and fact["corrected_at"] < n:
        return fact["answer_new"], fact["answer"]
    return fact["answer"], None


def make_interactions(rng, traces, facts):
    by_pos = {f["planted_at"]: ("fact", f["fact"], f) for f in facts}
    by_pos.update({f["corrected_at"]: ("correction", f["correction"], f) for f in facts if "corrected_at" in f})
    out = []
    for n in range(N_INTERACTIONS):
        if n in by_pos:
            kind, text, f = by_pos[n]
            out.append({"n": n, "kind": kind, "probe_id": f["probe_id"], "content": text})
            continue
        t = traces[rng.randrange(len(traces))]
        tool_turns = [s for s in t["steps"] if s["role"] == "user"]
        turn = tool_turns[rng.randrange(len(tool_turns))]
        out.append({"n": n, "kind": "work", "trace_id": t["trace_id"],
                    "content": f"Incident on {t['service']}.\n{turn['content'][:1500]}"})
    return out


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    rng = random.Random(CASE_SEED)
    CASES.mkdir(exist_ok=True)
    traces = [make_trace(rng, i) for i in range(N_TRACES)]
    facts = make_facts(rng)
    inter = make_interactions(rng, traces, facts)
    files = {"traces.jsonl": traces, "probe.jsonl": facts, "interactions.jsonl": inter}
    for name, rows in files.items():
        with open(CASES / name, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    n_req = sum(len(runtime_requests(t)) for t in traces)
    manifest = {"version": VERSION, "case_seed": CASE_SEED, "synthetic": True,
                "source": "generated; P2a transcripts not yet available",
                "n_traces": N_TRACES, "n_runtime_requests": n_req, "n_interactions": N_INTERACTIONS,
                "n_probe": N_FACTS, "fact_positions": FACT_POSITIONS,
                "corrected_facts": CORRECTED, "correction_positions": CORRECTION_POSITIONS,
                "sha256": {k: _sha(CASES / k) for k in files}}
    (CASES / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
