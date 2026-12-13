# P6a v2 run notes

All times UTC. Written 2026-12-11.

## Machine
- Apple M4, 16 GB RAM, macOS 26.2 (the packet's versions.json records an M3 Max, 64 GB, macOS 15.4.1 for the first runs; so this host differs).
- Laptop, on BATTERY power during the run (72% and discharging at 07:11Z; AC was attached when the notes were written; TASK.md asks for mains power for Part A). `caffeinate -i` was used. The host was shared: another project held the heavy slot, so Part A ran inside slot jobs and waited in the queue. Timings in the replay cells are therefore from a loaded, battery-powered shared laptop, not an idle plugged-in one.
- Python 3.12, uv 0.12.8; packages from the packet's uv.lock. Confirmed: langgraph 1.2.20, langgraph-checkpoint-sqlite 3.1.3, langchain-core 1.7.7, mem0ai 2.2.1, openai 3.48.0. `DeltaChannel` imports and works.

## Steps run
| Step | Status |
|---|---|
| 0 Setup (`uv sync --frozen`) | done |
| 1 Replay smoke | done, "smoke passed" (15 s) |
| 2 Storage replay (Part A) | 37 of 38 cells done; 1 cell skipped (see below) |
| 3 Repeated runs (Part B) | preflight and both smoke runs done; dry-run done; BATCH NOT STARTED (spend limit, see below) |
| 4 Notes | this file |
| 5 Return | tools/make_return.py |

## Deviations from TASK.md
1. Spend limit. The orchestrating rules for this run cap new spend at 5 USD, but TASK.md says Part B costs about 7.80 USD (guard 9.90 USD). The batch (16 runs, about 7 hours) was therefore not started. Estimate to finish: about 7.8 USD new cost, about 7 hours. Spend so far is 0.0727 USD (see below). Nothing was changed in tools/repeats.py. The 16 runs are listed in `repeats.py dry-run` output; all are "not run".
2. Skipped replay cell: `full, n=2000, x1, rep 1` (full-k0-n2000-x1-r1). It was started and stopped by the operator a few minutes in (about 07:36Z). Its database reached 7.6 GB plus a 1.0 GB WAL, and VACUUM would copy it again. That would take free disk to about 12 GB or lower, below the 15 GB floor set for this shared host. The partial files were deleted. The cell has no summary file and no result. It can be run later with `tools/replay.py matrix` (it skips finished cells) on a machine with at least 40 GB free.
3. Matrix driven in pieces. To keep slot jobs under 90 minutes and to skip the cell above, the operator ran `tools/replay.py matrix` in a first slot job (07:26:31Z to about 07:36Z, 27 cells including the two reference cells, stopped by the operator at the disk decision) and then ran the remaining cells by calling `replay.run(cell)` (the same function the matrix uses) from a small driver outside the packet, in a second slot job (08:51:11Z to 09:03:01Z). The cell list and `replay.py` are unchanged.
4. Mains power: not met (battery).
5. Python was run without `-I` for the packet's own code (its tools add `src` to the path); `-I` was used for reading its data.

## Changes to files in tools/
None. `tools/replay.py`, `tools/repeats.py` and `tools/make_return.py` ran without edits.

## Reference check (Step 2)
Passed on the first try (`results/p6a/replay/reference-check.json`):
- full: replay 1,852,458,392 bytes vs recorded 1,851,163,936 (ratio 1.0007).
- reset: replay 487,544,088 bytes vs recorded 495,916,336 (ratio 0.9831, i.e. -1.7%, inside the 2% limit).
`P6A_ACCEPT_REFERENCE_GAP` was not set. The reset result is 1.7% under the recorded value, close to the limit; no cause was investigated because the check passed.

## Part A results (37 cells, all `content_ok` true, restored messages equal messages sent)
End-of-run database bytes (n=1000 interactions, x1 size, 3 repeats, MB, end / after VACUUM, mean):
full 1852.5 / 1852.1; reset 487.5 / 485.4; trim 504.7 / 501.4; keep3 12.8 / 3.8; keep30 46.5 / 37.7; delta k=10 133.3 / 129.7; delta k=50 35.9 / 31.3; delta k=100 22.0 / 19.0; delta k=1000 12.8 / 8.0.
Other cells (end / after VACUUM, MB): n=4000 reset 1998.2 / 1997.4, keep3 39.5 / 15.7, delta50 447.0 / 440.8, delta1000 55.8 / 48.3; size x0.5 full 1263.3, keep3 10.1, delta50 27.2; size x2 full 3025.0, keep3 18.6, delta50 55.1.
The three repeats agree to within about 0.1% on bytes. Timings (write and restore seconds) are in the `*.summary.json` files and were taken on a loaded battery-powered laptop; treat them as indicative. These figures are a quick read by the operator, not an analysis.
No cell failed. DeltaChannel worked in all four delta variants.

## Part B
- `repeats.py preflight`: passed (providers DeepInfra and Perplexity, cost reported, 1024-dim embeddings).
- `repeats.py smoke`: passed. smoke-a1 (A1, context_reset): 60 interactions, 0 failed, 54 probes (54 correct), 2 actions. smoke-a2 (A2, compaction): 60 interactions, 0 failed, 54 probes (22 correct), 2 actions. Both met the required thresholds. These are pipeline checks, not data.
- `repeats.py dry-run`: printed 16 runs, budget stop 9.9 USD.
- The batch was not started (deviation 1). No interruption, sleep or rerun occurred in Part B because no batch ran.
- The key was read from the shell profile into the command environment only; it was not printed or saved. `make_return.py` found no key. The TYPESAFE_API_KEY variable that was present in the shell was removed from the child environment (`env -u`) because the packet does not use it; this packet has no guard for it.
- A smoke-a2 probe accuracy of 22/54 is low but each probe set is tiny and the run is 60 interactions; no conclusion drawn.

## Spending
`results/p6a/cost.jsonl`: 817 calls, 0.0727 USD total (preflight and the two smoke runs, 2026-12-11T07:12:51Z to 07:35:02Z). All calls reported their cost; reasoning_tokens total 0. No other paid service was used.

## Part B batch (added 2026-12-12 after the owner approved it and set the key)
- `tools/repeats.py batch` was started on 2026-12-11 19:50Z by the operator session on the owner's instruction, with `OPENROUTER_API_KEY` read from the shell profile into the process environment only (never printed or saved). It ran under `caffeinate`, outside `with-slot` (deviation: the batch is hosted-API work and the heavy slot was free; the machine was otherwise idle). `TYPESAFE_API_KEY` was unset for the process.
- All 16 runs finished with status `complete` and 1,000 interactions each (`batch_end` in `results/p6a/repeats.jsonl`): A1 none, context_reset and pruning on seeds 1 to 4 (12 runs), A2 none and compaction on seeds 1 and 2 (4 runs). Wall time 1.65 to 1.76 h per A1 run and about 4.0 h per A2 run, run in parallel; the batch ended 2026-12-12T02:42Z, about 6.9 h after the start.
- Spend: `batch_end` reports a cumulative 8.4536 USD in `cost.jsonl` (includes the 0.0727 USD of preflight and smoke), so the batch added about 8.38 USD. The 9.90 USD stop was not reached. The owner's OpenRouter key was left with about 0.23 USD of its 20 USD limit.
- Each A1 run deleted its checkpoint database after writing the size table (about 1.85 GB each, `ckpt_db_deleted` events). Size tables are in `results/p6a/tables/`.
- No analysis of the 16 runs is included here. They are returned as raw results for the owner's analysis.
