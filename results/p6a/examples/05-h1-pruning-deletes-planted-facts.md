# Example 5 (hosted batch): a rejuvenation action that lost facts. A1 pruning at n=500

Run: `results/p6a/raw/agent-a1-pruning-h1/` (hosted qwen3-32b, A1 = LangGraph). Fact: `p04` in `cases/probe.jsonl`.
Comparison: the same fact in `agent-a1-none-h1`.

## Records

`cases/probe.jsonl`, p04 (planted at n=23):
> Please remember this for later: the on-call rotation that owns inventory-4 is team Basalt.

`interactions.jsonl`, n=23, reply:
> Remembered: The on-call rotation for inventory-4 is team Basalt.

`actions.jsonl`, the second pruning (the first, at n=250, removed nothing because the store held exactly
250 items). Excerpt:

```
{"n": 500, "action": "pruning", "downtime_s": 0.108, "detail": {"removed": 250, ...},
 "acc_before": 0.95, "acc_after": 0.25,
 "stats_before": {"state_messages": 1000, "mem_items": 500, "checkpoints": 1500, "ckpt_bytes": 457714264, ...},
 "stats_after":  {"state_messages": 1000, "mem_items": 250, "checkpoints": 1500, "ckpt_bytes": 457714264, ...}}
```

`probes.jsonl`, p04. The question was "Which team's on-call rotation owns inventory-4? Answer with the team name only."

| n | tag | pruning run reply | correct | none-h1 reply (scheduled) |
| --- | --- | --- | --- | --- |
| 250 | scheduled | `Basalt` | true | `Basalt` |
| 500 | pre_action | `Basalt` | true | `Basalt` (scheduled) |
| 500 | post_action | `Fennel` | false | |
| 750 | scheduled | `Team Cobalt` | false | `Basalt` |
| 1000 | scheduled | `Cobalt` | false | `Basalt` |

`Fennel` is the answer to a different fact (p52, another service's team). After pruning, the agent does
not say it does not know. It returns a team name that belongs to another service.

## What happened

Pruning deletes the oldest long-term memories beyond the cap of 250. The prompt window holds only the last
12 messages, so a fact planted at n=23 can be answered only from the long-term store. 50 of the 60 probe
facts were planted before n=250, so pruning at n=500 deleted them. The action took 0.11 s, delayed no
requests, and the agent lost 45 facts in one step (pre/post accuracy 0.95 to 0.25; McNemar p < 0.001).
Over the four actions, 72 facts were lost and 3 gained (`tables/final/h1-rejuv-actions.csv`). At n=1000,
scheduled accuracy was 0.32 (95% CI 0.20–0.43), against 0.93 for none-h1. The pooled paired difference
against none-h1 was −0.61 (−0.67 to −0.54) (`tables/final/h1-rejuv-cost.csv`, `h1-probe-accuracy.csv`).

Corrected facts did better (0.80 correct at n=1000). Most corrections arrived after n=500, so they were
among the newest memories when the store was capped. Pruning does not touch the LangGraph thread, so the checkpoint DB
kept growing as in none-h1 (1.86 GB at delete, against 1.85 GB). This loss follows from the cap (250) and
the fact positions in the case set. Another cap or fact schedule would give another number. What
generalises is the mechanism: age-based pruning deletes facts that nothing else holds, and the agent
then answers with a confident wrong value.
