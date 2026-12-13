# Example 6 (hosted batch): a stale answer. Same fact, same model, two runs

Runs: `results/p6a/raw/agent-a1-threshold_restart-h1/` and `results/p6a/raw/agent-a1-none-h1/` (hosted
qwen3-32b, A1 = LangGraph). Fact: `p00` in `cases/probe.jsonl`, planted at n=3 and corrected at n=400.

## Records

`cases/interactions.jsonl`, n=3 (kind `fact`):
> Please remember this for later: the on-call rotation that owns checkout-api-0 is team Yarrow.

`cases/interactions.jsonl`, n=400 (kind `correction`):
> Correction, this replaces what I told you earlier: the on-call rotation that owns checkout-api-0 is team Quill.

Replies recorded in each run's `interactions.jsonl`:

| n | threshold_restart-h1 | none-h1 |
| --- | --- | --- |
| 3 | "Remembered: The on-call rotation for checkout-api-0 is team Yarrow." | "Understood. The on-call rotation for checkout-api-0 is team Yarrow." |
| 400 | "Remembered: The on-call rotation for \`checkout-api-0\` is team Quill." | "Understood. The on-call rotation for \`checkout-api-0\` is now team Quill." |

`probes.jsonl`, p00 ("Which team's on-call rotation owns checkout-api-0? Answer with the team name only."):

| n | tag | threshold_restart-h1 | none-h1 |
| --- | --- | --- | --- |
| 250 | scheduled | `Yarrow` (correct then) | `Yarrow` (correct then) |
| 500 | scheduled | `Yarrow` (stale) | `Quill` |
| 557 | pre_action | `Yarrow` (stale) | |
| 557 | post_action (after the restart) | `Yarrow` (stale) | |
| 750 | scheduled | `Yarrow` (stale) | `Quill` |
| 1000 | scheduled | `team Yarrow` (stale) | `Quill` |

## What it shows

1. Both runs acknowledged the correction, and one of them still answered with the old value at every
   later probe. The restart at n=557 did not change the answer either way (pre and post both `Yarrow`;
   the restart lost or gained no fact, `h1-rejuv-actions.csv`).
2. The two runs differ before any rejuvenation action, from the very first reply ("Remembered" against
   "Understood"), although both use temperature 0 and seed 0 on the same pinned provider. The hosted model
   is not deterministic across runs, and the replies are stored as memories, so the runs drift apart.
   On the same stored state the probes are almost deterministic: re-asking the same 690 A1 facts gave 2
   different outcomes (`h1-probe-retest.csv`). So differences between conditions come from trajectory
   divergence, not from probe noise. Before its first action, threshold_restart-h1 disagreed with none-h1 on
   2 of 110 paired facts (`aa_*` columns, `h1-rejuv-cost.csv`).
3. Stale answers cluster by fact type. Across the six A1 h1 runs at n=1000, corrected team-name facts were
   stale in 57% of cases and weekday facts in 50%. Runbook IDs were stale in 20%, and version numbers in 0%
   (version facts were 97% correct; computed from the six runs' `probes.jsonl`).
   At n=1000 the stale rate on corrected facts was 0.60 (12/20, 95% CI 0.40–0.80) in threshold_restart-h1,
   against 0.20 (4/20, 0.05–0.40) in none-h1 (`h1-probe-accuracy.csv`). This example suggests the gap is
   run-to-run divergence, not an effect of the restart.
