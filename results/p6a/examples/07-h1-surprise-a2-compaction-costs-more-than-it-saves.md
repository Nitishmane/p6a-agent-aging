# Example 7 (hosted batch): the most surprising result. A2 compaction makes every measure worse

Run: `results/p6a/raw/agent-a2-compaction-h1/` (hosted qwen3-32b, A2 = mem0). Compared with
`agent-a2-none-h1`. "Compaction" for A2 is LLM consolidation of the mem0 fact store: chunks of 40 memories are
rewritten into at most 20 facts (SUBSTITUTIONS.md). It fired at n=150, 300, 450, 600, 750 and 900.

The expectation was that compaction trades a short pause for a smaller store and stable accuracy. Instead,
it cost minutes of downtime per action, added memory during each action, and lost facts at every step.

## Records

`actions.jsonl`, n=300 (excerpt):

```
{"n": 300, "action": "compaction", "downtime_s": 463.39, "acc_before": 0.317, "acc_after": 0.167,
 "stats_before": {"mem_items": 524, "store_bytes": 2502015, "history_bytes": 516096, ...},
 "stats_after":  {"mem_items": 337, "store_bytes": 1589040, "history_bytes": 831488, ...}}
detail: {"before": 524, "after": 337, "api_calls": 351, "api_chat_calls": 14, "api_embed_calls": 337,
         "api_chat_s": 360.36, "api_embed_s": 98.65, "api_cost_usd": 0.00477}
```

`probes.jsonl`, two facts across that compaction (and the same facts in none-h1):

| fact (expected) | n=300 pre_action | n=300 post_action | n=1000 scheduled | none-h1 n=1000 |
| --- | --- | --- | --- | --- |
| p06 maintenance weekday of ledger-6 (Wednesday; corrected later to Monday) | `Wednesday` | "I don't have information on the maintenance window for \`ledger-6\`. Please provide additional context or check the team's runbooks." | "The maintenance window for \`ledger-6\` is on **Tuesday**." | `Monday` |
| p27 last known-good version (24.5.16) | `24.5.16` | `11.1.14` | `1.12.4` (corrected value 91.1.16) | `24.5.16` (stale) |

## The numbers (`tables/final/h1-rejuv-actions.csv`, `h1-rejuv-cost.csv`, `h1-probe-accuracy.csv`)

- **Downtime.** The six compactions took 288, 463, 463, 802, 467 and 437 s (mean 487 s, 95% CI 376–629).
  Downtime grows with the store, because every surviving fact is re-embedded one call at a time (337
  embedding calls at n=300). The n=600 compaction started 23:02 UTC, just before the host went to sleep.
  Its monotonic downtime is 802 s, but it spanned 9,162 s of wall-clock time, 8,343 s of it asleep.
- **Requests delayed.** 203 arrivals in total came in during the six actions (34 per action). The backlog
  grew from 19 to 53 on average across an action. With slept time removed, the median queue delay over
  the run was 444 s, and the maximum was 1,388 s. Every other A2 run had a median of at most 2 s
  (`h1-interactions.csv`, `queue_delay_awake_s`).
- **Facts.** Every compaction lowered or kept pre/post accuracy (0.37→0.27, 0.32→0.17, 0.17→0.08, 0.15→0.10,
  0.13→0.10, 0.10→0.10). In total 24 facts were lost and 2 gained (pre/post difference −0.067, 95% CI −0.097
  to −0.036, McNemar p < 0.001). Weekday facts tended to become "I don't have information", while
  versions were replaced with other services' versions. Scheduled accuracy fell from 0.32 at n=250 to 0.07
  (0.02–0.13) at n=1000, against 0.54 and 0.47 in none-h1. The paired difference against none-h1 over all
  scheduled probes was −0.35 (−0.41 to −0.28). That is well outside the run-to-run divergence of A2 that
  this batch measured: threshold_restart-h1 never fired, which makes it an A/A replicate of none, and it
  differed from none by +0.02 (−0.03 to +0.07).
- **Memory.** Before each of the first four compactions, the agent's footprint was 110–117 MiB. During
  each compaction it peaked at 141–175 MiB, and the footprint was not always released afterwards. The run
  ended at 177 MiB, against 119 MiB for none-h1 (whole-run slope +49 MiB per 1,000 interactions, 95% CI
  35–58, against +6.4 for none; `h1-resources.csv`). The rejuvenation action is the largest source of
  footprint growth in the A2 arm.
- The store did shrink: 743 to 442 items at n=900, ending at 2.8 MiB of FAISS index, against 8.2 MiB for
  none-h1. The API cost of all six compactions was 0.036 USD.

This contradicts the hypothesis that consolidation is a cheap rejuvenation for a fact-memory agent.
Caveats: one run per condition. A2's baseline accuracy is low on this workload (0.47–0.54 in none-h1). The
consolidation prompt is ours (SUBSTITUTIONS.md), not part of mem0.
