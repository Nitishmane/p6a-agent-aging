# P6a pilot report (smoke test), 2026-11-10

Workload: synthetic (cases v1, seed 20261110); P2a transcripts don't exist yet. Model: Qwen3-8B
(approved), temperature 0, thinking off. **API spend: 0 USD** (everything is local; `cost.jsonl` is
empty because no paid calls were made). There were three heavy slots: A 52 min, B 22 min, C 17 min.
Logs are in `smoke/smoke.log` and raw data in `raw/smoke-*`.

## What ran and what it measured

| Run | Result | Source |
| --- | --- | --- |
| R1 Ollama 0.40.5, capacity (closed loop, C=4) | **0.292 req/s** (thinking off), p50 latency 12.7 s | raw/smoke-r1-cap-v2 |
| R1 soak at 60% (0.175 req/s), 10 min | 106/106 ok, 0 timeouts or shed; p50 1.51 s, p99 10.9 s, 56 tok/s, footprint 12.1 GB | raw/smoke-r1-soak-v2 |
| R2 mlx-lm 0.32.2, capacity (C=4) | **0.626 req/s**, p50 latency 5.9 s | raw/smoke-r2-cap |
| R2 soak at 60% (0.376 req/s), 15 min | 338/338 ok; p50 1.37 s, p99 6.3 s, 65 tok/s, footprint 6.1 GB | raw/smoke-r2-soak |
| A1 LangGraph, 155 interactions, closed loop | 4.2 s/interaction (LLM 3.8 s, retrieval 0.01 s); compaction downtime 17.5 s; probe 20/20 before and after | raw/smoke-a1-compaction |
| A2 mem0, 60 interactions, closed loop | 12.6 s/interaction (mem0 extraction 9.8 s of it); pruning to 20 items took 0.13 s; probe **9/9 → 2/9** | raw/smoke-a2-pruning |
| Kill-and-resume (SIGKILL of the R1 harness at 8 min) | Runtime adopted, request index continued, 0 gaps | raw/smoke-r1-soak/events.jsonl |

Per case: runtime requests average about 1.1 to 1.4k input tokens and 75 output tokens. A1 sends
about 1.0 to 1.3k context tokens per turn. A2 sends about 600, plus mem0's own extraction calls.
Smoke runs are 10 to 20 min, so **no aging claim can be made from them**. The trend tables
(`smoke/trend-*.csv`) only show that the pipeline runs.

## Design problems found (and what was done)

1. **Ollama's `/v1` ignores Qwen3's `/no_think`.** In part A every R1 request spent its 256-token
   budget on hidden reasoning, while R2 obeyed the switch. Part A's R1 numbers
   (raw/smoke-r1-cap, raw/smoke-r1-soak) are therefore **invalid** for comparison and are kept only as a record.
   Fix: send `reasoning_effort: "none"`, which works. `think: false` is ignored on `/v1`
   (smoke/think-check-R1-v2.json). R1 was re-measured in part C. A1 and A2 use the native API with `think=False`
   and were not affected.
2. **RSS is the wrong memory metric on this Mac.** In the stub self-test, a 900 MiB/h leak showed as
   *falling* RSS under memory pressure. On R2, RSS stayed flat at 4.5 GB while `phys_footprint`, which
   counts Metal GPU memory, moved between 6 and 21 GB. Footprint is now the primary series; RSS is kept.
3. **Probe ceiling.** Every probe before an action scored 100% (A1 20/20 at n=150, A2 9/9 at n=60).
   The 20-fact probe can show losses, as pruning did, but it cannot show gradual drift at this
   scale. Proposal (needs your OK; it changes the spec's probe): cases v2 with 60 planted facts,
   20 of them **superseded** by a later correction (this also exercises mem0's UPDATE path; mem0
   made 114 ADDs and 0 UPDATEs or DELETEs in the smoke), with a probe every 250 interactions.
4. **A1 checkpoint storage grows faster than linearly.** LangGraph's SqliteSaver reached 42.6 MiB
   after 150 interactions (450 checkpoint rows), with a fitted exponent of 1.5 (2.1 MiB at n=21),
   and compaction did not shrink it because old checkpoints are kept. This is a likely aging result. It also
   has a cost: extrapolated to 2,000 interactions that is about 2 GB per run (about 7.6 GB if it
   goes quadratic), against **84 GB free on the shared disk**.
5. **The host power reading is unusable.** `SystemPowerIn` stays at 60 to 61 W through idle and
   full GPU load. No power or energy claims; thermal state is still recorded (no warnings seen).
   `powermetrics` would need root.
6. **The host is already swapping** (about 12 GB of swap throughout, from other projects). Co-tenants
   are logged every 10 min. This is a confound for 72 h soaks, so see the decision on co-tenants below.
7. MSER-5 warm-up cuts are too short on 10-min runs: R1's model load still shows as a "trend".
   This is harmless at 72 h, but the report will also give results with a fixed 1 h warm-up cut.

## Projected matrix (revised per review) and calendar

Rates are 60% of measured capacity: R1 0.175, R2 0.376 req/s; A1 0.14 and A2 0.048 interactions/s.

| Block | Runs | Wall-clock each | Total |
| --- | --- | --- | --- |
| Runtime soaks | R1 #1, R2 #1, R1 #2, R2 #2, R1 thermal control (cool-down pauses) | 72 h | 360 h |
| A1 agent runs | none, time restart, threshold restart, cache flush, compaction, pruning; 2,000 interactions; about 6 actions per run | about 4.2 h | 25 h |
| A2 agent runs | same 6 conditions; 1,000 interactions | about 6 h | 36 h |
| **Total** | | | **about 421 h ≈ 5.9 of the 8 slot-equivalents** |

That leaves about 2 slots for one crashed-soak rerun, or a second replicate of the agent runs (+61 h).
Cost: 0 USD.

- Nov 17 to 30: 12 agent runs of 4 to 6 h each. Each holds the slot over 2 h, so each needs your go-ahead,
  or one blanket approval for this block.
- **Dec 1 to Dec 16: the five 72 h soaks back to back.** That blocks the shared heavy queue for other
  projects for 15 days. Starting on the latest allowed date, Dec 15, they would end Dec 30 with no rerun slack.
- Dec 17 to Jan 8: reruns or replicates if needed, then analysis and write-ups.

## Decisions needed

1. Approve cases v2 (60 facts, 20 superseded, probe every 250 interactions), or keep the spec's 20.
2. Approve the agent block: 12 runs of 4 to 6 h each, Nov 17 to 30, as above.
3. Approve the soak block start date (proposed Dec 1). During soaks, should other projects' light
   work keep running? It adds memory pressure; it is logged either way.
4. A1 disk use: keep full checkpoint DBs for the no-action run only and delete the others after
   recording their size series (proposed), or keep all (12 to 45 GB).
