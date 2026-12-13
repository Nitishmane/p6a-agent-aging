# Example 4: pruning turns correct answers into confident wrong ones (smoke run, cases v1)

Run: `results/p6a/raw/smoke-a2-pruning/` (A2 mem0, 60 interactions, closed loop, cases v1). This is
a **smoke run** on an earlier case version. It shows what a pruning failure looks like. It is not a
measurement for the paper. The v3 pruning runs are still to come.

## Records

`actions.jsonl`:

```
"n": 60, "action": "pruning", "downtime_s": 0.1319, "detail": {"removed": 94},
"acc_before": 1.0, "acc_after": 0.2222,
"stats_before": {"mem_items": 114, ...}, "stats_after": {"mem_items": 20, ...}
```

`probes.jsonl` at n=60, tags `pre_action` and `post_action`:

| fact | expected | reply before pruning | reply after pruning |
| --- | --- | --- | --- |
| p00 | Yarrow | `Yarrow` | `Zephyr` |
| p01 | RB-8158 | `RB-8158` | `RUNBOOK-0042` |
| p02 | Wednesday | `Wednesday` | `Thursday` |
| p03 | 19.2.20 | `19.2.20` | `81.6.10` |
| p04 | Heron | `Heron` | `Zephyr` |
| p05 | RB-6540 | `RB-6540` | `RUNBOOK-001245` |
| p06 | Monday | `Monday` | `Thursday` |
| p07 | 81.6.10 | `81.6.10` | `81.6.10` |
| p08 | Zephyr | `Zephyr` | `Zephyr` |

## What it shows

- Pruning was cheap in downtime (0.13 s) and expensive in accuracy: 7 facts lost, 0 gained
  (exact McNemar p = 0.016). It cut the store from 114 to 20 items.
- None of the seven failures is a refusal. Each is a confident wrong answer, either borrowed from a
  surviving fact (`Zephyr` and `81.6.10` belong to p08 and p07) or invented (`RUNBOOK-0042`). A
  "facts lost" count therefore understates the harm. A wrong answer is harder for a user to catch than
  "I don't know".
- 9 probes, one run. This example shows the failure mode and nothing more.
