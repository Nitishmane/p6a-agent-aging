# Example 3: surprise. LangGraph's checkpoint store grows quadratically

Run: `results/p6a/raw/agent-a1-none-v3/`. Tables: `tables/final/checkpoint-growth.csv`,
`tables/v3-a1-none-checkpoint-sizes.csv`. Figure: `figures/final/checkpoint-growth.pdf`.

## Records

The last sample in `samples.jsonl` (after 1,500 interactions):

```
"st_interactions": 1500, "st_checkpoints": 4500, "st_state_messages": 3000,
"st_ckpt_bytes": 5324524736, "st_store_bytes": 8253440, "st_mem_items": 1500
```

So 1,500 interactions left **5.3 GB of checkpoints** next to an **8.3 MB** long-term memory store,
which holds the same 1,500 exchanges. The first and last rows of `v3-a1-none-checkpoint-sizes.csv`
(per-checkpoint blob sizes, exported before the DB was deleted):

```
checkpoint_id,checkpoint_bytes,metadata_bytes
1f1de790-9e83-627c-bfff-f80bf69588b6,558,46
1f1de790-9e84-6974-8000-e9cdae8f9540,827,44
...
1f1dead2-6b78-6360-9192-66db1c0d40b9,2417947,47
```

## What it shows

- There are 4,500 checkpoints for 1,500 interactions, so 3 per `invoke`. Each one is a full snapshot
  of the message list, so its size grows linearly. The fit is 1,624 bytes per interaction
  [1,619, 1,629], reaching 2.4 MB per checkpoint at the end.
- Summing a linearly growing snapshot over n interactions gives quadratic storage. The implied
  coefficient (3 × 1,624 / 2 = 2,436 bytes/n²) matches the quadratic fit to the DB file size
  (2,461 bytes/n², R² 0.99999 against 0.94 for a linear fit). The log-log exponent is 1.966
  [1.954, 1.976]. The checkpoint blobs add up to 99.7% of the DB file.
- Against wall-clock, this looks like a steep "leak" of +824 MiB/h [590, 1060] (`tables/final/trend.csv`).
  It is actually a per-interaction mechanism, so the rate in MiB/h depends on the request rate.
- The agent process's own memory barely moved: footprint +2.3 MiB/h [1.2, 3.5].
  The aging is on disk, not in RAM.

Why it is surprising: the agent uses only the last 12 messages, yet the persistence layer keeps
every intermediate full state. This is SqliteSaver's default behaviour in langgraph 1.2.20 /
langgraph-checkpoint-sqlite 3.1.3. In practice it decided our disk budget: the DB was deleted
under disk pressure after its sizes were exported (`evidence/LOG.md`, 2026-11-12).
The quadratic extrapolation to 10,000 interactions is about 245 GB. That is an extrapolation, not a measurement.
