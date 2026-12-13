#!/bin/bash
# P6a agent block: 12 runs (A1, A2 x 6 conditions), each in its own heavy slot so other
# projects interleave. Owner approved this block on 2026-11-10 (holds of 4-8 h per run).
#   nohup scripts/agent_block.sh > results/p6a/agent-block.out 2>&1 &
# Re-running skips finished runs (state.json "finished") and resumes interrupted ones.
# Disk policy (approved): after each A1 run other than "none", delete the checkpoint DB once
# its size series is in samples.jsonl; the final size is logged in events.jsonl first.
set -u
cd "$(dirname "$0")/.."
SLOT=../../paper-lab-shared/bin/with-slot
export PYTHONPATH=src MEM0_TELEMETRY=False
PY=.venv/bin/python
MIN_FREE_GB=25

# agent  interactions  rate(/s)  rejuv_every  max_hours  prune_cap
# cases v3 (stationary message length). Rates are 60% of the slowest measured capacity (A1 about 9 s
# per interaction late in the v2 runs). A2 is estimated from the smoke test plus longer messages;
# it is re-checked after a2-none.
A1="A1 1500 0.067 250 10"
A2="A2 1000 0.035 150 10"
ORDER="A1:none A2:none A1:compaction A2:compaction A1:pruning A2:pruning A1:time_restart A2:time_restart A1:threshold_restart A2:threshold_restart A1:cache_flush A2:cache_flush"

delete_ckpt() {  # owner-approved disk policy, applied once per finished A1 run other than "none"
  local run=$1 agent=$2 cond=$3 ck="results/p6a/raw/$1/state/checkpoints.sqlite"
  if [ "$agent" = A1 ] && [ "$cond" != none ] && [ -f "$ck" ] && \
     ! grep -q ckpt_db_deleted "results/p6a/raw/$run/events.jsonl" 2>/dev/null; then
    sz=$(du -k "$ck"* | awk '{s+=$1} END{print s*1024}')
    echo "{\"t\": \"$(date -u +%FT%TZ)\", \"event\": \"ckpt_db_deleted\", \"bytes\": $sz, \"policy\": \"owner-approved disk policy\"}" \
      >> "results/p6a/raw/$run/events.jsonl"
    rm -f "$ck" "$ck-wal" "$ck-shm"
    echo "$(date) deleted $ck ($sz bytes, logged)"
  fi
}

# if an earlier instance of this script left a run in flight, let it finish first
while pgrep -f "python -m p6a.agent_run" >/dev/null; do sleep 30; done
delete_ckpt agent-a1-compaction A1 compaction  # v2 run, superseded by cases v3; its size series is kept

for item in $ORDER; do
  agent=${item%%:*}; cond=${item##*:}
  set -- $([ "$agent" = A1 ] && echo $A1 || echo $A2)
  n=$2; rate=$3; every=$4; hours=$5
  run="agent-$(echo $agent | tr A-Z a-z)-$cond-v3"
  if [ -f "results/p6a/raw/$run/interactions.jsonl" ] && \
     [ "$(wc -l < results/p6a/raw/$run/interactions.jsonl)" -ge "$n" ]; then
    echo "$(date) skip $run (complete)"; delete_ckpt "$run" "$agent" "$cond"; continue
  fi
  if grep -q '"time_cap"' "results/p6a/raw/$run/events.jsonl" 2>/dev/null; then
    echo "$(date) skip $run (ended at its time cap)"; delete_ckpt "$run" "$agent" "$cond"; continue
  fi
  free=$(df -g . | awk 'NR==2{print $4}')
  if [ "$free" -lt "$MIN_FREE_GB" ]; then
    echo "$(date) STOP: only ${free} GB free (< $MIN_FREE_GB); not starting $run"; exit 1
  fi
  echo "$(date) queue $run (free ${free} GB)"
  $SLOT heavy --label "p6a $run ($n interactions, <=${hours} h; owner-approved block)" -- \
    bash -c "scripts/assert_local.sh && $PY -m p6a.agent_run --agent $agent --interactions $n --rate $rate \
      --probe-start 250 --probe-every 250 --rejuv $cond --rejuv-every $every --rejuv-every-s 3600 \
      --footprint-growth-frac 0.2 --prune-cap 250 --max-hours $hours --run-id $run; \
      rc=\$?; scripts/kill_own_ports.sh 11500 11700; exit \$rc"
  rc=$?
  echo "$(date) $run exit $rc"
  delete_ckpt "$run" "$agent" "$cond"
  echo "$(date) $run done" >> results/p6a/agent-block.progress
done
echo "$(date) agent block finished"
