# P6a plan: Aging in long-lived LLM agents

Deadline: paper Jan 15, 2027; results by Jan 8; first 72 h soak must start by Dec 15.
Review: **Revise** (reviews/p6a.md). Applied below: AgingBench (arXiv 2605.26302) is the closest
prior work; answer-quality drift is no longer a headline claim (still measured, reported as secondary).
Contributions are (a) resource aging of local runtimes R1/R2 on Apple Silicon, two 72 h replicates
each, and (b) downtime and accuracy cost of five rejuvenation actions on agents A1/A2, whose state is
grown by interaction count in shorter runs. Whole matrix fits in at most eight 72 h slot-equivalents.

## Systems (proposed; pinned in results/p6a/versions.json)

- R1 Ollama 0.40.5 (GGML engine). R2 mlx-lm server 0.32.2 (Apple MLX). Same model weights on both,
  one small open-weight model (results/p6a/models.json). Each runs as our own server process, so we own its lifecycle.
- A1 LangGraph 1.2.x: append-only conversation state (SQLite checkpointer) plus vector memory store.
- A2 mem0 2.2.x: LLM-extracted fact memory (update/merge, not append). Both backed by R1 locally,
  so no API spend and no provider-side model drift.
- No Docker or kind needed: everything under test runs natively on macOS, as deployed.
- Memory is measured as `phys_footprint`, with RSS kept as a secondary series. The stub self-test showed RSS hiding a leak under memory pressure (SUBSTITUTIONS.md).

## Steps

| # | Step | Produces | Heavy? |
| - | ---- | -------- | ------ |
| 1 | Verify and pin resources; model proposal | versions.json, models.json, SUBSTITUTIONS.md | no |
| 2 | Synthetic incident-diagnosis traces (P2a transcripts do not exist yet), seeded; 20-task probe set with exact-match answers, including planted facts | cases/, src/gen_traces.py | no |
| 3 | Harness: 30 s sampler (RSS/VSZ/swap/fds/threads, runtime stats, TTFT/tok/s/p50/p99/errors, `pmset` thermal, `ioreg` power, agent context/store size/retrieval latency), open-loop replayer, hourly probe, append-only JSONL, resumable; Makefile, assert_local.sh | src/, Makefile | no |
| 4 | Analysis: Mann-Kendall + Sen slope with bootstrap CI, warm-up cut, time-to-exhaustion | src/analyze.py | no |
| 5 | **Smoke test**, split across two slots because the MLX weights download slowly. A (≤ 90 min): R1 capacity → 60% rate, 20 min R1 soak with SIGKILL/resume, A1 + compaction, A2 + pruning. B (≤ 30 min): R2 capacity and a 15 min soak | results/p6a/smoke/, raw/smoke-*, pilot.md | yes |
| 6 | Agent runs: A1, A2 × {no action, time restart, threshold restart, cache flush, compaction, pruning}, ~8 h each, state grown to N interactions | raw/agent-*.jsonl | yes, >2 h, needs go-ahead |
| 7 | Runtime soaks: R1#1, R2#1, R1#2, R2#2 (72 h each) + R1 thermal control with cool-down pauses (72 h) | raw/soak-*.jsonl | yes, 72 h each, needs go-ahead |
| 8 | Tables, figures, FINDINGS/THREATS/REPRO, annotated examples | tables/, figures/, p6a/*.md | no |

Slot count: 5 × 72 h soaks + ~96 h of agent runs = about 6.3 of 8 slot-equivalents, leaving room for one crash rerun.

## Dates

| When | What |
| ---- | ---- |
| Nov 9–13 | Steps 1–4; smoke test (step 5); pilot.md → **owner gate** (rate, model, schedule) |
| then | Work on P6b while waiting |
| Nov 23–Dec 5 | Step 6 agent runs, in ~8 h slots interleaved with other projects (each needs go-ahead) |
| Dec 1 (proposed) – Dec 15 (latest) | Start step 7. From Dec 15 the 15 soak days end Dec 30 with no slack; from Dec 1 they end Dec 16 with room for reruns |
| Dec 30–Jan 8 | Analysis and write-ups; results due Jan 8 |

Gates: models.json approval, pilot report, every slot over 2 h, any spend (none planned; all local).

## Amendment 2026-11-12: agent arm on a hosted model (owner-approved, models.json `amendments`)

- Step 6 now runs A1/A2 on hosted `qwen/qwen3-32b` (OpenRouter, provider pinned to DeepInfra, no
  fallbacks, temperature 0, seed 0, reasoning off) with hosted embeddings (`perplexity/pplx-embed-v1-0.6b`).
  Code: `src/p6a/hosted.py`, `--backend hosted` on `agent_run` and `agent_server` (local stays the default).
- "cache flush" becomes `context_reset` (drop short-term window and summary, keep long-term memory).
- Every API call is in `results/p6a/cost.jsonl`; a guard refuses calls once the P6a total reaches 40 USD.
- Pilot (10% rule): `pilot-hosted-a1`, `pilot-hosted-a2`, 150 interactions each, closed loop, in parallel → `results/p6a/pilot-hosted.md`.
- Batch: `scripts/hosted_batch.sh` runs all 12 runs `agent-<a1|a2>-<cond>-h1` in parallel inside one heavy slot
  (open loop at 60% of pilot capacity; A1 1,000 (cut from 1,500 for disk) and A2 1,000 interactions; probes every 250; actions every
  250 (A1) / 150 (A2); prune cap 250; footprint growth 0.2; time restart 3,600 s). At most 3 A1 runs at once, admitted by
  projected disk (10 GB floor); checkpoint sizes are exported and each A1 DB is deleted after its run.
- Runtime soaks (step 7, R1/R2 local) are unchanged.
