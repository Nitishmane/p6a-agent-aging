# P6a findings: aging in long-lived LLM agents

**Status 2026-11-13: the agent arm is final; the runtime-soak arm is pending** (5 × 72 h soaks start Dec 1, 2026).

## Setup (agent arm)
- **Agents.**
  - A1: LangGraph 1.2, with a SQLite checkpointer and a SQLite semantic store.
  - A2: mem0 2.2, with LLM fact extraction into FAISS.
- **Primary runs** (`*-h1`): hosted `qwen/qwen3-32b` (OpenRouter, provider pinned, temperature 0, reasoning off) and hosted embeddings. Agent processes, stores and all resource measurements are local to this Mac.
- **Workload.** Cases v3 (synthetic, stationary message length), 1,000 interactions per run, with 60 planted facts, 20 of them later corrected. Probes run every 250 interactions.
- **Conditions.** One run per cell: none, compaction, pruning (cap 250), time restart (1 h), threshold restart (+10 % footprint) and context reset.
- **Local comparison point:** `agent-a1-none-v3` (local qwen3:8b, 1,500 interactions).
- **Cost.** 8.25 USD in total (`results/p6a/cost.jsonl`).
- **CIs.** 95 % bootstrap, 10,000 resamples. Paths are under `results/p6a/`.
- **Rules for this arm:**
  - Hosted call latency is confounded by provider load and is not used as an aging measure (THREATS).
  - Store growth, footprint, agent-local time and probe accuracy are the primary measures.

## Claims (agent arm)
1. **A1's checkpoint store grows quadratically with interactions.**
   - With no action, the power-law exponent is **1.996 [1.991, 2.006]** (quadratic R² = 1.000). Checkpoints total **1.84 GB at n = 1,000**, and each checkpoint grows by **1,258 B per interaction [1,251, 1,265]**.
   - The local 8B run replicates it: exponent **2.008 [2.004, 2.017]**, 5.3 GB at n = 1,500.
   - Mechanism: LangGraph's SqliteSaver writes three full-state snapshots per interaction.
   - Source: `tables/final/h1-checkpoint-growth.csv`, `figures/final/h1-checkpoint-growth.pdf`.

2. **Only actions that trim the thread change that curve.**
   - Compaction gives an exponent of **1.37 [1.28, 1.42]** and context reset **1.35 [1.25, 1.41]**, ending at **0.27×** and **0.26×** the no-action size.
   - Pruning and both restarts leave it unchanged (0.99–1.01×).
   - Source: `tables/final/h1-checkpoint-growth.csv`.

3. **A1 agent-local time grows with state; compaction and context reset flatten checkpoint writes.**
   - A1 none, checkpoint-write time rises from 3.9 to 30.8 ms: **+32.8 ms per 1,000 interactions [29.5, 36.3]**.
   - Compaction and context reset cut that slope to +2.8 [−0.1, 7.3] and +2.3 [−1.3, 7.6].
   - Store search still rises under both (+6.9 and +6.6 ms per 1,000).
   - Active runs were constant (9) during every A1 run, so these slopes are not confounded by our own concurrency.
   - Source: `tables/final/h1-latency-model.csv`, `tables/final/h1-latency-stretches.csv`, `figures/final/h1-latency-components.pdf`.

4. **Agent process memory grows slowly; restarts do not shed it.**
   - Footprint grows **+15.4 MiB per 1,000 interactions [11.4, 18.1]** (A1, hosted), **+12.4 [10.8, 13.5]** (A1, local) and **+6.4 [5.3, 7.3]** (A2).
   - *Contradicts the hypothesis:* A1's single threshold restart raised the footprint (112 → 128 MiB), because the new process reloads the thread. A2's 10 % trigger never fired (110 → 119 MiB).
   - Source: `tables/final/h1-resources.csv`, `tables/final/h1-rejuv-actions.csv`.

5. **Accuracy losses follow corrections, not state size.**
   - A1 accuracy falls from **1.00** (n = 250) to **0.93 [0.87, 0.98]** (n = 1,000). Every loss is a corrected fact (stale-answer rate **0.20 [0.05, 0.40]**), and never-corrected facts stay at 1.00. The local run shows the same pattern (corrected 14/20, uncorrected 40/40).
   - A2 starts lower and stays low: **0.54 → 0.47 [0.33, 0.60]**.
   - Neither change is significant on 50 paired facts (McNemar p = 0.125 for A1, 0.06 for A2). This is a re-measurement of known revision aging, not a headline claim.
   - Source: `tables/final/h1-probe-accuracy.csv`.

6. **Rejuvenation cost, A1:**
   - Context reset: **16 ms** downtime [8, 30], 0 of 230 facts lost.
   - Compaction: **7.5 s** [4.7, 9.8], 0 lost.
   - Restarts: about 1 s, 0 lost.
   - *Contradicts the hypothesis:* pruning (cap 250) lost **72** facts at its actions. Accuracy before vs after an action changes by **−0.30 [−0.36, −0.24]**, and the knowledge state vs the no-action run by −0.61 [−0.67, −0.54], because 50 of the 60 facts were planted before n = 250.
   - Source: `tables/final/h1-rejuv-cost.csv`, `tables/final/h1-rejuv-actions.csv`, `examples/05-h1-pruning-deletes-planted-facts.md`.

7. **Rejuvenation cost, A2:**
   - Context reset is nearly free: **4 ms**, 1 lost and 2 gained of 330.
   - *Contradicts the hypothesis:* pruning lost **46** facts (vs none −0.31 [−0.38, −0.24]).
   - *Contradicts the hypothesis:* compaction (LLM consolidation of the store) costs more than it saves:
     - **487 s** downtime per action [376, 629], **203** requests delayed, backlog 19 → 53 per action;
     - footprint peaks of 141–175 MiB, ending at 177 vs 119 MiB for none;
     - **24** facts lost (before vs after −0.067 [−0.097, −0.036]).
   - Source: `tables/final/h1-rejuv-cost.csv`, `examples/07-h1-surprise-a2-compaction-costs-more-than-it-saves.md`.

8. **One run per cell sets a noise floor of about 0.13 accuracy for A2.**
   - Probes are stable on a fixed state: re-asking changed 2/690 (A1) and 0/230 (A2) outcomes.
   - Runs still diverge. A2 threshold restart never fired, yet it disagreed with A2 none on 31/230 paired facts.
   - A2 time restart's +0.13 vs none was already +0.14 at n = 250, before any restart.
   - Accuracy differences between conditions smaller than this are not claimed.
   - Source: `tables/final/h1-probe-retest.csv`, `tables/final/h1-rejuv-cost.csv` (`aa_*` columns).

9. **Hosted call latency is not an aging signal here** (reported, not claimed):
   - It *fell* over each run (A1 none −0.59 s per 1,000 [−1.12, −0.18]; A2 none −1.86 s [−2.61, −1.26]), including within constant-concurrency stretches. Load from other tenants of the provider dominates.
   - The first 150 batch interactions at 9 concurrent runs were 1.14× (A1) to 1.63× (A2) slower than in the 2-run pilot.
   - Source: `tables/final/h1-latency-model.csv`, `tables/final/h1-pilot-vs-batch.csv`, `figures/final/h1-concurrency.pdf`.

10. **The memory metric changes the answer on this Mac.**
    - RSS and `phys_footprint` disagree. Under memory pressure, RSS hid a 900 MiB/h leak in the stub self-test.
    - In the smoke run, R2's RSS stayed at 4.60–4.63 GiB while its footprint ranged over 4.78–11.3 GiB (it includes Metal GPU memory).
    - All memory claims use footprint.
    - Source: `tables/test-trend.csv`, `tables/final/smoke-summary.csv`.

## Pending (runtime-soak arm, from Dec 1)
- R1 (Ollama 0.40.5) and R2 (mlx-lm 0.32.2): 72 h × 2 replicates each, plus a thermal-control run. These give the trend, slope and time-to-exhaustion per series, and for each runtime a plain statement of whether aging was observed.
