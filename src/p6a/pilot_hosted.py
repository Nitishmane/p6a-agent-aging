"""Hosted-arm pilot summary: per-interaction time, tokens and cost, rates, and batch projections.

  python -m p6a.pilot_hosted  -> results/p6a/tables/pilot-hosted.json (+ printed)

Sources: results/p6a/raw/pilot-hosted-a{1,2}/ and results/p6a/cost.jsonl. Nothing is estimated
from outside these files except the batch schedule, which is the batch's own arguments.
"""
import json
import statistics as stx

from .common import CASES, RAW, RESULTS, read_jsonl

RUNS = {"A1": "pilot-hosted-a1", "A2": "pilot-hosted-a2"}
BATCH = {"A1": {"n": 1000, "every": 250}, "A2": {"n": 1000, "every": 150}}
PROBE_EVERY = 250
CONDS = ["none", "compaction", "pruning", "time_restart", "threshold_restart", "context_reset"]
UTIL = 0.6


def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def main():
    ledger = read_jsonl(RESULTS / "cost.jsonl")
    planted = sorted(p["planted_at"] for p in read_jsonl(CASES / "probe.jsonl"))
    out = {}
    for ag, run in RUNS.items():
        d = RAW / run
        it = [r for r in read_jsonl(d / "interactions.jsonl") if r.get("ok")]
        allit = read_jsonl(d / "interactions.jsonl")
        led = [r for r in ledger if r["run_id"] == run]
        by = lambda pred: [r for r in led if pred(r)]  # noqa: E731
        inter = by(lambda r: r["purpose"].endswith("interact"))
        probe = by(lambda r: r["purpose"].endswith("probe"))
        act = by(lambda r: r["purpose"].endswith(("compact", "prune", "context_reset")))
        probes = read_jsonl(d / "probes.jsonl")
        acts = read_jsonl(d / "actions.jsonl")
        samples = read_jsonl(d / "samples.jsonl")
        ts = [r["total_s"] for r in it]
        late = ts[-50:]
        cap = 1 / max(stx.mean(ts), stx.mean(late))
        n = len(it)
        cost_int = sum(r["cost_usd"] for r in inter) / n
        n_q = len(probes)
        cost_q = sum(r["cost_usd"] for r in probe) / n_q if n_q else 0
        t_q = stx.mean([r["api_s"] for r in probes if r.get("api_s") is not None]) if n_q else 0
        cost_act = sum(r["cost_usd"] for r in act) / max(1, len(acts))
        last = samples[-1] if samples else {}
        o = {"run": run, "interactions_ok": n, "interactions_failed": len(allit) - n,
             "total_s_mean": stx.mean(ts), "total_s_median": stx.median(ts), "total_s_p90": q(ts, 0.9),
             "total_s_mean_last50": stx.mean(late), "llm_s_mean": stx.mean(r["llm_s"] for r in it),
             "mem_write_s_mean": stx.mean(r.get("mem_write_s") or 0 for r in it),
             "retrieval_s_mean": stx.mean(r.get("retrieval_s") or 0 for r in it),
             "api_calls_per_interaction": stx.mean(r.get("api_calls", 0) for r in it),
             "api_retries_total": sum(r.get("api_retries", 0) for r in allit),
             "http_errors": [e for r in allit for e in r.get("http_errors", [])],
             "reasoning_tokens_total": sum(r.get("reasoning_tokens") or 0 for r in led if r["kind"] == "chat"),
             "chat_calls": sum(r["kind"] == "chat" for r in led),
             "in_tokens_per_interaction": sum(r["input_tokens"] for r in inter) / n,
             "out_tokens_per_interaction": sum(r["output_tokens"] for r in inter) / n,
             "cost_per_interaction_usd": cost_int, "probe_questions": n_q, "cost_per_probe_question_usd": cost_q,
             "api_s_per_probe_question": t_q, "actions": len(acts), "cost_per_action_usd": cost_act,
             "action_downtime_s": [a["downtime_s"] for a in acts], "pilot_cost_usd": sum(r["cost_usd"] for r in led),
             "closed_loop_capacity_per_s": cap, "rate_60pct_per_s": UTIL * cap,
             "agent_footprint_last": last.get("agent_footprint"), "ckpt_bytes_last": last.get("st_ckpt_bytes"),
             "store_bytes_last": last.get("st_store_bytes"), "history_bytes_last": last.get("st_history_bytes"),
             "mem_items_last": last.get("st_mem_items")}
        # batch projection for this agent (6 conditions)
        b = BATCH[ag]
        rate = o["rate_60pct_per_s"]
        def elig(nn):
            return sum(1 for p in planted if p < nn)
        sched_q = sum(elig(k) for k in range(PROBE_EVERY, b["n"] + 1, PROBE_EVERY))
        hours = b["n"] / rate / 3600
        per_cond = {}
        for c in CONDS:
            if c in ("compaction", "pruning", "context_reset"):
                points = list(range(b["every"], b["n"] + 1, b["every"]))
            elif c == "time_restart":
                points = [int(rate * 3600 * k) for k in range(1, int(hours) + 1)]
            elif c == "threshold_restart":
                points = list(range(b["every"], b["n"] + 1, b["every"]))  # pessimistic: as often as the others
            else:
                points = []
            qs = sched_q + 2 * sum(elig(k) for k in points)
            cost = b["n"] * cost_int + qs * cost_q + (len(points) * cost_act if c in ("compaction",) else 0)
            per_cond[c] = {"probe_questions": qs, "actions": len(points), "cost_usd": cost,
                           "probe_hours": qs * t_q / 3600}
        o["batch"] = {"n": b["n"], "rate_per_s": rate, "arrival_hours": hours, "per_condition": per_cond,
                      "cost_usd": sum(v["cost_usd"] for v in per_cond.values())}
        if ag == "A1" and o["ckpt_bytes_last"]:
            s150 = o["ckpt_bytes_last"]
            full = s150 * (b["n"] / n) ** 2
            seg = s150 * (b["every"] / n) ** 2 * (b["n"] / b["every"])
            o["ckpt_projection_gb"] = {"untrimmed (none, pruning, time_restart, threshold_restart)": full / 1e9,
                                       "trimmed every 250 (compaction, context_reset)": seg / 1e9,
                                       "basis": "quadratic in interactions (each checkpoint holds the whole thread)"}
        out[ag] = o
    out["batch_cost_usd"] = out["A1"]["batch"]["cost_usd"] + out["A2"]["batch"]["cost_usd"]
    out["pilot_cost_usd"] = out["A1"]["pilot_cost_usd"] + out["A2"]["pilot_cost_usd"]
    out["ledger_total_usd"] = sum(r["cost_usd"] for r in ledger)
    path = RESULTS / "tables" / "pilot-hosted.json"
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
