# P6a reproduction (DRAFT, 2026-11-12)

All commands run from `p6a/` in a clean checkout. Host: Apple Silicon Mac (M3 Max, 64 GB), macOS.
Pinned versions are in `results/p6a/versions.json`. Heavy steps must run through the shared slot
(`../../paper-lab-shared/bin/with-slot heavy ...`). Each script brings its runtimes up and down inside one slot.

## 1. Environment (light, about 2 min)

```
make up                      # assert_local.sh, then: uv sync --frozen   (Python 3.12, uv.lock)
ollama --version             # expect 0.40.5 (runs as our own `ollama serve` on :11500)
ollama pull qwen3:8b         # digest 500a1f067a9f, Q4_K_M
ollama pull nomic-embed-text # digest 0a109f422b47
# R2 weights: mlx-community/Qwen3-8B-4bit @ 545dc4251c05440727734bcd94334791f6ab0192 (Hugging Face)
```

## 2. Cases (light, seconds)

```
make cases                   # writes cases/ (p6a-cases-v3, seed 20261110)
```
Check the sha256 values against `cases/manifest.json`. Cases v1 and v2 are kept in `cases/v1`
and `cases/v2` as a record.

## 3. Harness self-test (light, about 2 min, no model)

```
make test                    # stub runtime; writes raw/test-soak, tables/test-trend.csv
```

## 4. Smoke test (heavy, three slots: about 52, 22 and 17 min)

```
../../paper-lab-shared/bin/with-slot heavy --label "p6a smoke A" -- scripts/smoke.sh A
../../paper-lab-shared/bin/with-slot heavy --label "p6a smoke B" -- scripts/smoke.sh B
../../paper-lab-shared/bin/with-slot heavy --label "p6a smoke C" -- scripts/smoke.sh C
```
Outputs go to `results/p6a/raw/smoke-*` and `results/p6a/smoke/`. Part A's R1 runs (`smoke-r1-cap`,
`smoke-r1-soak`) are invalid because thinking was on (see THREATS.md). Part C re-measures R1.

## 5. Agent runs

Local backend (cases v3, the comparison point). Twelve runs, each in its own heavy slot, resumable:
```
nohup scripts/agent_block.sh > results/p6a/agent-block.out 2>&1 &
```
Each run uses: `python -m p6a.agent_run --agent A1|A2 --interactions 1500|1000 --rate 0.067|0.035
--probe-start 250 --probe-every 250 --rejuv <cond> --rejuv-every 250|150 --rejuv-every-s 3600
--footprint-growth-frac 0.2 --prune-cap 250 --max-hours 10 --run-id agent-<a>-<cond>-v3`.
Measured runtime: agent-a1-none-v3 took 6.36 h (22,906 s, `events.jsonl`). Others are capped at 10 h.

Hosted backend (`*-h1`, primary). The commands are being written by another session. **TODO**: fill in
the exact command, the model id (`qwen/qwen3-32b` on OpenRouter), the provider pinning and the runtime
once that harness exists.

## 6. Runtime soaks (heavy, 5 × 72 h, scheduled from 2026-12-01)

```
nohup scripts/soak_block.sh > results/p6a/soak-block.out 2>&1 &
```
That runs `python -m p6a.soak --runtime R1|R2 --mode soak --rate 0.175|0.376 --duration-h 72 --run-id soak-r1-1 ...`.
The thermal control `soak-r1-thermal` adds `--pause-every-min 60 --pause-min 10`. Total is about 360 h of wall-clock.

## 7. Every table and figure (light, about 5 s today)

```
make report                  # = PYTHONPATH=src .venv/bin/python -m p6a.report
```
This uses only finished runs and lists all expected runs with their status in
`results/p6a/tables/final/manifest.csv`. Missing or in-progress runs are skipped. It writes:

| Output | Content |
| --- | --- |
| `tables/final/trend.csv` | Trend table: soaks (MSER-5 and fixed 1 h warm-up) and agent resources |
| `tables/final/agents-per-interaction.csv` | Per-interaction trends (Sen slope per 1,000 interactions) |
| `tables/final/rejuv-cost.csv` (+ `agents-actions.csv`, `agents-summary.csv`) | Rejuvenation cost per action |
| `tables/final/probe-accuracy.csv`, `probe-tests.csv` | Probe accuracy and its tests |
| `tables/final/checkpoint-growth.csv` | A1 checkpoint growth and the per-checkpoint mechanism |
| `tables/final/cost.csv` | API spend from `cost.jsonl` |
| `tables/final/smoke-summary.csv` | Valid smoke runs (pipeline numbers only) |
| `figures/final/*.pdf` | Degradation curves, no titles |

Each CSV has a matching `.tex`. Bootstrap uses 10,000 resamples with seed 7 (`analyze.RNG_SEED`).
The checkpoint mechanism fit needs `tables/<suffix>-<a1-cond>-checkpoint-sizes.csv`, exported before
a DB is deleted. The exporter is not in `src/` yet (**TODO**). The current file was made from the
SqliteSaver `checkpoints` table (blob lengths of `checkpoint` and `metadata`, in `checkpoint_id` order).

## Cost

- Local parts (smoke, v3 agent runs, soaks): **0 USD**. No paid calls; `cost.jsonl` is empty as of 2026-11-12.
- Hosted `*-h1` agent runs: spend will be recorded per call in `results/p6a/cost.jsonl` and summed in
  `tables/final/cost.csv`. No projection is written here yet.

## Anonymity redaction (rule of 2026-11-12)
Write-time redaction (`src/p6a/anon.py`) is applied by `JsonlWriter`, the hosted cost ledger and the hosted batch (child-written logs are redacted when the batch ends). Terms load at runtime from `paper-lab-shared/private/anon-terms.txt`; the workspace path becomes `$WS/` and the home directory `~`. Existing finished files were redacted in place on 2026-11-12: 214 text files scanned, 16 changed (identifying strings only, no data). `anon-check p6a --strict` exits 0.

## Hosted agent batch (`*-h1`) and report
- **Batch** (one heavy slot, needs `OPENROUTER_API_KEY`):

      scripts/hosted_batch.sh 0.17 0.07 '{"none":2.4,"pruning":2.4,"time_restart":2.4,"threshold_restart":2.4,"compaction":0.6,"context_reset":0.6}'

  - The script calls `with-slot` itself.
  - Expected time: about 4.0 h awake (6.3 h of wall clock on 2026-11-13, including 2.3 h of host sleep).
  - Cost: 8.03 USD for the batch; the ledger total is 8.25 USD including the pilot and tests.
  - A1 checkpoint DBs are exported to `tables/agent-a1-*-h1-checkpoint-sizes.csv`, then deleted.
- **Report** (light, no API calls, about 2 min): `make report` writes `results/p6a/tables/final/h1-*` and `results/p6a/figures/final/h1-*.pdf`.
- **Anonymity gate:** `../paper-lab-shared/bin/anon-check p6a --strict` exits 0.
