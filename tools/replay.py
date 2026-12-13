"""Replay the recorded A1 conversation into different checkpoint storage options. No model calls.

  python tools/replay.py smoke                 # 60 interactions per variant, all checks
  python tools/replay.py matrix                # the full study, skips finished cells
  python tools/replay.py one VARIANT K N MULT REP

Variants (K means)
  full   LangGraph default, every checkpoint kept (K unused)
  reset  full, and every 250 interactions all messages are removed (K unused)
  trim   full, and every 250 interactions all but the last 12 messages are removed (K unused)
  keep   full, and after each interaction all but the newest K checkpoints are deleted
  delta  DeltaChannel for messages with snapshot_frequency=K
"""
import hashlib
import json
import os
import shutil
import sqlite3
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Annotated

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "p6a" / "replay"
RAW = ROOT / "results" / "p6a" / "raw"
NO_THINK = " /no_think"
EVERY, WINDOW, RESTORE_EVERY, BYTES_EVERY = 250, 12, 97, 100


def jsonl(p):
    return [json.loads(x) for x in open(p) if x.strip()]


def recorded_db_bytes(cond):
    ev = jsonl(RAW / f"agent-a1-{cond}-h1" / "events.jsonl")
    return next(e["bytes"] for e in ev if e["event"] == "ckpt_db_deleted")


def scale(text, mult):
    if mult == 1:
        return text
    full = text * int(mult + 1)
    return full[: max(1, int(len(text) * mult))]


def db_bytes(path):
    return sum(Path(str(path) + s).stat().st_size for s in ("", "-wal", "-shm") if Path(str(path) + s).exists())


def digest(pairs):
    h = hashlib.sha256()
    for kind, content in pairs:
        h.update(json.dumps([kind, content]).encode())
    return h.hexdigest()


def build(variant, k, db, replies, mult):
    """Same state schema and one-node graph as A1 in src/p6a/agents.py, with a recorded reply."""
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.sqlite import SqliteSaver
    from langgraph.graph import START, MessagesState, StateGraph

    if variant == "delta":
        from typing_extensions import TypedDict
        from langgraph.channels.delta import DeltaChannel
        from langgraph.graph.message import _messages_delta_reducer

        class State(TypedDict):
            messages: Annotated[list, DeltaChannel(_messages_delta_reducer, snapshot_frequency=k)]
            summary: str
            n: int
    else:
        class State(MessagesState):
            summary: str
            n: int

    def respond(state):
        i = state.get("n", 0)
        r = replies[i % len(replies)]
        tin, tout = r.get("ctx_tokens") or 0, r.get("out_tokens") or 0
        msg = AIMessage(scale(r["reply"], mult), usage_metadata={"input_tokens": tin, "output_tokens": tout,
                                                                 "total_tokens": tin + tout})
        return {"messages": [msg], "n": i + 1}

    g = StateGraph(State)
    g.add_node("respond", respond)
    g.add_edge(START, "respond")
    conn = sqlite3.connect(db, check_same_thread=False)
    saver = SqliteSaver(conn)
    return g.compile(checkpointer=saver), conn


CFG = {"configurable": {"thread_id": "main"}}


def restore(variant, k, db, replies, mult, reps=3):
    """Open the database afresh and load the latest state, as after a process restart (warm OS cache)."""
    times, msgs = [], None
    for _ in range(reps):
        app, conn = build(variant, k, db, replies, mult)
        t0 = time.perf_counter()
        msgs = app.get_state(CFG).values.get("messages", [])
        times.append(time.perf_counter() - t0)
        conn.close()
    return statistics.median(times), msgs


def keep_newest(conn, k):
    cur = conn.cursor()
    ids = [r[0] for r in cur.execute("SELECT checkpoint_id FROM checkpoints WHERE thread_id='main' "
                                     "ORDER BY checkpoint_id DESC LIMIT ?", (k,))]
    marks = ",".join("?" * len(ids))
    for table in ("writes", "checkpoints"):
        cur.execute(f"DELETE FROM {table} WHERE thread_id='main' AND checkpoint_id NOT IN ({marks})", ids)
    conn.commit()


def one(variant, k, n, mult, rep, out=OUT):
    from langchain_core.messages import HumanMessage, RemoveMessage

    out.mkdir(parents=True, exist_ok=True)
    name = f"{variant}-k{k}-n{n}-x{mult}-r{rep}"
    cases = jsonl(ROOT / "cases" / "interactions.jsonl")[:n]
    replies = jsonl(RAW / "agent-a1-none-h1" / "interactions.jsonl")
    assert [r["n"] for r in replies] == list(range(len(replies))), "recorded replies are not in order"
    work = out / "tmp"
    work.mkdir(exist_ok=True)
    db = work / f"{name}.sqlite"
    for s in ("", "-wal", "-shm"):
        Path(str(db) + s).unlink(missing_ok=True)

    app, conn = build(variant, k, db, replies, mult)
    expected, rows, write_s, delete_s = [], [], [], []
    for i, case in enumerate(cases):
        text = scale(case["content"], mult) + NO_THINK
        t0 = time.perf_counter()
        app.invoke({"messages": [HumanMessage(text)]}, CFG)
        write_s.append(time.perf_counter() - t0)
        expected += [("human", text), ("ai", scale(replies[i % len(replies)]["reply"], mult))]
        done = i + 1
        if variant in ("reset", "trim") and done % EVERY == 0:
            msgs = app.get_state(CFG).values["messages"]
            old = msgs if variant == "reset" else msgs[:-WINDOW]
            app.update_state(CFG, {"messages": [RemoveMessage(id=m.id) for m in old], "summary": ""},
                             as_node="respond")
            expected = [] if variant == "reset" else expected[-WINDOW:]
        if variant == "keep":
            t1 = time.perf_counter()
            keep_newest(conn, k)
            delete_s.append(time.perf_counter() - t1)
        if done % BYTES_EVERY == 0 or done == n:
            rows.append({"n": done, "bytes": db_bytes(db)})
        if done % RESTORE_EVERY == 0 or done == n:
            sec, msgs = restore(variant, k, db, replies, mult)
            assert len(msgs) == len(expected), f"{name} n={done}: restored {len(msgs)} of {len(expected)} messages"
            rows.append({"n": done, "restore_s": sec, "messages": len(msgs)})

    _, msgs = restore(variant, k, db, replies, mult, reps=1)
    content_ok = digest((m.type, m.content) for m in msgs) == digest(expected)
    ids = [r[0] for r in conn.execute("SELECT checkpoint_id FROM checkpoints WHERE thread_id='main' "
                                      "ORDER BY checkpoint_id")]
    oldest = app.get_state({"configurable": {"thread_id": "main", "checkpoint_ns": "", "checkpoint_id": ids[0]}})
    bytes_end = db_bytes(db)
    conn.commit()  # VACUUM cannot run inside a transaction
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    conn.execute("VACUUM")
    conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    bytes_vac = db_bytes(db)
    conn.close()

    q = sorted(write_s)
    summary = {"name": name, "variant": variant, "k": k, "n": n, "size_mult": mult, "rep": rep,
               "bytes_end": bytes_end, "bytes_after_vacuum": bytes_vac, "checkpoint_rows": len(ids),
               "oldest_checkpoint_messages": len(oldest.values.get("messages", [])),
               "content_ok": content_ok, "write_s_total": sum(write_s), "write_s_median": statistics.median(write_s),
               "write_s_p95": q[int(0.95 * (len(q) - 1))], "write_s_last100_median": statistics.median(write_s[-100:]),
               "delete_s_total": sum(delete_s), "restore_s_final": rows[-1]["restore_s"],
               "restore_s_max": max(r["restore_s"] for r in rows if "restore_s" in r)}
    (out / f"{name}.series.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / f"{name}.write_s.json").write_text(json.dumps([round(x, 6) for x in write_s]))
    for s in ("", "-wal", "-shm"):
        Path(str(db) + s).unlink(missing_ok=True)
    (out / f"{name}.summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)
    if not content_ok:
        sys.exit(f"{name}: restored content differs from the content that was sent")
    return summary


def cells():
    c = []
    base = [("full", 0), ("reset", 0), ("trim", 0), ("keep", 3), ("keep", 30),
            ("delta", 10), ("delta", 50), ("delta", 100), ("delta", 1000)]
    for rep in (1, 2, 3):  # reps are interleaved so that drift on the machine spreads over variants
        c += [(v, k, 1000, 1, rep) for v, k in base]
    c += [("full", 0, 2000, 1, 1)]
    c += [(v, k, 4000, 1, 1) for v, k in [("reset", 0), ("keep", 3), ("delta", 50), ("delta", 1000)]]
    c += [(v, k, 1000, m, 1) for m in (0.5, 2) for v, k in [("full", 0), ("keep", 3), ("delta", 50)]]
    return c


def run(cell, out=OUT):
    subprocess.run([sys.executable, str(Path(__file__).resolve()), "one", *map(str, cell)], check=True,
                   env={**os.environ, "P6A_REPLAY_OUT": str(out)})


def smoke():
    out = ROOT / "results" / "p6a" / "replay-smoke"
    shutil.rmtree(out, ignore_errors=True)
    for v, k in [("full", 0), ("reset", 0), ("trim", 0), ("keep", 3), ("delta", 10)]:
        run((v, k, 300, 1, 1), out)  # 300 so that reset and trim fire once
    print("smoke passed")


def check_reference():
    """Full snapshots and reset must come within 2% of the databases recorded in the first runs."""
    result = {}
    for v, cond in [("full", "none"), ("reset", "context_reset")]:
        got = json.loads((OUT / f"{v}-k0-n1000-x1-r1.summary.json").read_text())["bytes_end"]
        want = recorded_db_bytes(cond)
        result[v] = {"replay_bytes": got, "recorded_bytes": want, "ratio": got / want,
                     "within_2pct": abs(got / want - 1) <= 0.02}
    (OUT / "reference-check.json").write_text(json.dumps(result, indent=1))
    print(json.dumps(result, indent=1), flush=True)
    return all(r["within_2pct"] for r in result.values())


def matrix():
    if shutil.disk_usage(ROOT).free < 15e9:
        sys.exit("need at least 15 GB free")
    first = [("full", 0, 1000, 1, 1), ("reset", 0, 1000, 1, 1)]
    for cell in first + [c for c in cells() if c not in first]:
        name = f"{cell[0]}-k{cell[1]}-n{cell[2]}-x{cell[3]}-r{cell[4]}"
        if not (OUT / f"{name}.summary.json").exists():
            run(cell)
        if cell == first[1] and not check_reference() and not os.environ.get("P6A_ACCEPT_REFERENCE_GAP"):
            sys.exit("reference check failed; see results/p6a/replay/reference-check.json and TASK.md step 2")
    shutil.rmtree(OUT / "tmp", ignore_errors=True)
    print("matrix complete")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "smoke":
        smoke()
    elif cmd == "matrix":
        matrix()
    elif cmd == "one":
        v, k, n, m, r = sys.argv[2:7]
        one(v, int(k), int(n), int(m) if float(m) == int(float(m)) else float(m), int(r),
            Path(os.environ.get("P6A_REPLAY_OUT", OUT)))
    else:
        sys.exit(__doc__)
