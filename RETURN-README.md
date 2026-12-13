# P6a agent-arm return bundle (2026-12-10)

**Scope.** The agent arm only. The runtime soaks (R1/R2, five 72 h runs) were not run and are paused (owner decision 2026-12-10, no dedicated soak machine). FINDINGS.md, THREATS.md, REPRO.md and PLAN.md still describe the soaks as pending; read those parts as out of scope. Claims 1 to 4 and the agent-arm tables stand on their own. Nothing in the package has been rewritten for the agent-only framing.

## What ran (all complete)
| Run group | Runs | Interactions each | Model |
| --- | --- | --- | --- |
| A1 (LangGraph) x {none, compaction, context_reset, pruning, time_restart, threshold_restart}, `*-h1` | 6 | 1,000 | hosted qwen/qwen3-32b (OpenRouter, provider pinned, temperature 0, reasoning off) |
| A2 (mem0) x the same six conditions, `*-h1` | 6 | 1,000 | same, hosted embeddings |
| Local comparison `agent-a1-none-v3` | 1 | 1,500 | local qwen3:8b (Ollama 0.40.5) |
| Pilots `pilot-hosted-a1`, `pilot-hosted-a2` | 2 | 150 | hosted |

One run per cell. Probes every 250 interactions. 60 planted facts, 20 later corrected. Wall time: A1 about 1.6 h per run, A2 about 4 h (`state.json` elapsed_s).

## Spend
8.251 USD over 65,788 ledger rows (`results/p6a/cost.jsonl`), against the 40 USD guard and the 150 USD cap. The local runs cost nothing.

## Contents
- `results/p6a/raw/`: the 12 final runs, the local run and the two pilots.
- `results/p6a/tables/` (final tables in `tables/final/`), `figures/final/`, `examples/`, `cost.jsonl`, `models.json`, `versions.json`, `pilot.md`, `pilot-hosted.md`, `hosted-batch.jsonl`, `hosted-batch.out`, `agent-block.out`.
- Docs: FINDINGS, THREATS, REPRO, PLAN, SUBSTITUTIONS, NOTES-analysis.
- Code and inputs: `src/`, `cases/`, `scripts/`, Makefile, pyproject.toml, uv.lock.
- Hosted-batch caveat: up to nine runs shared one provider, so hosted latency is confounded by provider load and is not used as an aging measure (THREATS, NOTES-analysis).

## Not included (on purpose)
1. The A1 SQLite checkpoint databases and agent state folders (deleted after each A1 run for disk; sizes kept in `tables/agent-a1-*-h1-checkpoint-sizes.csv`).
2. Smoke and test runs, the early local runs (`agent-a1-compaction`, `agent-a1-none`, `agent-a2-none`) and model weights. They remain in the archive.
3. Soak data. None exists.

## Deviations and notes
1. The soak arm is out of scope. `scripts/soak_block*.sh`, `smoke.sh` and the soak parts of the docs are kept as written and were not run for this bundle.
2. One `gen_id` in `cost.jsonl` (1 of 65,788 rows) was replaced by a hash prefix because it matched an anonymity term by chance. No other field changed.
3. A1 was cut from 1,500 to 1,000 interactions in the hosted batch for disk (PLAN amendment 2026-11-12). The local comparison run keeps 1,500.

## Privacy scan (2026-12-10)
Every text file was checked against the shared anonymity terms file (7 terms, not printed), the home and scratch paths and e-mail patterns. After the change in note 2 there were no hits. This is a manual scan; the anonymised release step has not been run.
