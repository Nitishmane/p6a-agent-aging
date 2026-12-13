# P6a hosted agent arm: pilot (2026-11-12)

Backend: `qwen/qwen3-32b` on OpenRouter, provider DeepInfra (fp8) pinned with no fallbacks, temperature 0,
seed 0, reasoning off. Embeddings: `perplexity/pplx-embed-v1-0.6b` (1024 dims) for both agents.
Pilot runs: `raw/pilot-hosted-a1` and `raw/pilot-hosted-a2`, 150 interactions each (10% of the original
1,500/1,000 plan), closed loop, in parallel, with a probe at n=150 and one compaction at n=150 (bracketed by
probes), to price probes and actions. It ran as light work (no local model, no Docker), without the heavy
slot. Another project's local-model job held the heavy slot during the pilot (co-tenants are in `samples.jsonl`).
All numbers come from `tables/pilot-hosted.json` (`python -m p6a.pilot_hosted`) and `cost.jsonl`.

## Measured

| | A1 (LangGraph) | A2 (mem0) |
|---|---|---|
| Interactions OK / failed | 150 / 0 | 150 / 0 |
| Time per interaction, mean (median, p90) | 3.54 s (3.56, 4.98) | 8.54 s (8.55, 11.77) |
| Mean over the last 50 | 3.36 s | 7.96 s |
| Breakdown (mean) | LLM 2.86 s, retrieval 0.34 s, memory write 0.34 s | reply LLM 2.44 s, retrieval 0.34 s, mem0 add 5.76 s |
| API calls per interaction | 3 (1 chat, 2 embeddings) | 5 (2 chat, 3 embeddings) |
| Input / output tokens per interaction | 2,873 / 81 | 11,372 / 246 |
| Cost per interaction | 0.000213 USD | 0.000933 USD |
| Cost per probe question | 0.000168 USD | 0.000104 USD |
| Compaction at n=150: downtime, cost | 9.1 s, 0.00065 USD | 239 s, 0.0033 USD |
| Probe accuracy at n=150 (scheduled / pre / post compaction) | 1.00 / 1.00 / 1.00 | 0.50 / 0.50 / 0.37 |
| Reasoning tokens (all chat calls) | 0 of 241 calls | 0 of 398 calls |
| HTTP errors | one 429, retried OK | one 429, retried OK |
| A1 checkpoint DB at n=150 | 45.3 MB (450 checkpoints) | |
| Pilot cost | 0.048 USD | 0.153 USD |

Closed-loop capacity is 1 / max(mean, mean of the last 50): A1 0.282/s, A2 0.117/s.

## Rates for the batch (60% of measured closed-loop capacity)

- A1: **0.17 /s** (0.169). Arrivals for 1,000 interactions take 1.64 h.
- A2: **0.07 /s** (0.070). Arrivals for 1,000 interactions take 3.95 h.

## Change from the brief: A1 at 1,000 interactions (orchestrating session, 2026-11-12)

The orchestrating session set A1 to **1,000 interactions** (not 1,500), with at most 3 A1 runs at once
and a 10 GB disk floor. Reason: shared free disk was 15–20 GB during the pilot (other projects are writing).
The A1 checkpoint DB grows quadratically because each checkpoint stores the whole thread: 45 MB at n=150
projects to about 2.0 GB at n=1,000 and 4.5 GB at n=1,500 for the conditions that never trim the thread
(none, pruning, time_restart, threshold_restart). It projects to about 0.5 GB for compaction and context_reset,
which trim every 250. The batch admits A1 runs against a 2.4 GB peak (untrimmed) or 0.6 GB (trimmed).
Fact corrections end at n=875. Probes run at 250, 500, 750 and 1,000. Recorded in SUBSTITUTIONS.md.

## Projection for the full batch (12 runs, `agent-<a1|a2>-<cond>-h1`)

Cost = interactions × cost/interaction + probe questions × cost/question (+ compaction). Probe counts follow
the schedule (scheduled probes every 250, plus a probe before and after every action; threshold_restart is
counted pessimistically, as one action per action interval).

| | Cost (USD) | Arrival time | Notes |
|---|---|---|---|
| A1 × 6 (1,000 each, 0.17/s) | 1.84 | 1.64 h per run, plus 0.06–0.17 h of probes | 2 waves of 3 → about 3.6–4 h |
| A2 × 6 (1,000 each, 0.07/s) | 6.07 | 3.95 h per run, plus 0.06–0.22 h of probes, plus compaction downtime (about 4 min each at n=150, growing with the store) | all 6 in parallel |
| **Total** | **7.91** | **about 4.5 h of wall-clock in one heavy slot** (time cap 11.75 h) | |

That is under the 40 USD guard (ledger total after the pilot: 0.21 USD). Proceeding.

## Design problems and caveats

1. **A1 probe accuracy is at the ceiling at n=150 (1.00).** Answer-quality drift is a secondary metric (reviews/p6a.md),
   but A1 may stay near the ceiling, as local A1 v3 did (1.00 → 0.90 over 1,500).
2. **A2 accuracy is low early (0.50 at n=150), and compaction lowered it to 0.37.** This is mem0's extraction on
   this workload with qwen3-32b. It is not a harness fault (the replies are in `probes.jsonl`). A2 compaction also
   costs about 4 minutes of downtime at n=150, so open-loop arrivals queue behind it (about 17 at 0.07/s).
   `analyze.py` already reports backlog separately.
3. **Threshold restart may never fire.** Agent footprints are 100–128 MB with no local model in-process. A 20%
   growth threshold may or may not be crossed in 1,000 interactions. That is a result either way; record it as is.
4. **time_restart every 3,600 s gives A1 only one restart** (a run lasts about 1.7 h). A2 gets 3.
5. **Latency now includes the network and a shared provider.** One 429 per run in the pilot. With 12 runs in
   parallel, more 429s are likely. They are retried, and recorded per interaction (`api_retries`, `http_errors`)
   and per call (`cost.jsonl`). Capacity was measured with 2 runs in parallel, not 12. The 40% headroom is meant
   to absorb this; queue delays in the batch will show whether it did.
6. Scheduled and pre-action probes coincide at multiples of 250. That is existing harness behaviour, which
   triples probe cost at those points (included in the projection).
