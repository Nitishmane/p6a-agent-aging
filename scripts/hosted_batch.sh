#!/bin/bash
# P6a hosted agent batch: 12 runs (A1, A2 x 6 conditions) in parallel inside ONE heavy slot.
# Agents call OpenRouter (qwen/qwen3-32b, pinned provider); no local model, Docker or cluster.
#   scripts/hosted_batch.sh <rate_a1> <rate_a2> '<a1 peak GB json>'
# Owner approved the hosted switch (models.json amendments, 2026-11-12) and a ~10 h hold.
set -u
cd "$(dirname "$0")/.."
SLOT=../../paper-lab-shared/bin/with-slot
export PYTHONPATH=src MEM0_TELEMETRY=False
: "${OPENROUTER_API_KEY:?OPENROUTER_API_KEY must be set}"
df -g . | awk 'NR==2{print "free GB before batch: " $4}'
$SLOT heavy --label "p6a hosted agent batch: 12 runs in parallel (<=12 h)" -- \
  .venv/bin/python -m p6a.hosted_batch --margin-gb 0.5 --rate-a1 "$1" --rate-a2 "$2" --a1-peak-gb "$3" --suffix h1 --n-a1 1000 --max-a1-concurrent 3 --min-free-gb 10 \
    --max-hours 11 --max-batch-hours 11.75
