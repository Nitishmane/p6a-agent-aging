#!/bin/bash
# P6a runtime soaks: 5 x 72 h, back to back, each in its own heavy slot. The owner gave a standing
# go-ahead on 2026-11-10 ("proceed with the plan, do not block unless budget").
# Starts no earlier than START (Dec 1), so it doesn't hold the shared queue in the
# P1a/P2a deadline weeks.
#   nohup scripts/soak_block.sh > results/p6a/soak-block.out 2>&1 &
# Re-running skips finished soaks and resumes an interrupted one (soak.py adopts or restarts R1/R2).
set -u
cd "$(dirname "$0")/.."
SLOT=../../paper-lab-shared/bin/with-slot
export PYTHONPATH=src
PY=.venv/bin/python
START="2026-12-01 00:00"
R1RATE=0.175   # 60% of 0.2916 req/s (smoke part C, thinking off)
R2RATE=0.376   # 60% of 0.6259 req/s (smoke part B)

start_s=$(date -j -f "%Y-%m-%d %H:%M" "$START" +%s)
while [ "$(date +%s)" -lt "$start_s" ]; do sleep 600; done

# run-id runtime rate extra-args
SOAKS="soak-r1-1:R1:$R1RATE: soak-r2-1:R2:$R2RATE: soak-r1-2:R1:$R1RATE: soak-r2-2:R2:$R2RATE: soak-r1-thermal:R1:$R1RATE:--pause-every-min=60,--pause-min=10"
for s in $SOAKS; do
  IFS=: read run rt rate extra <<< "$s"
  extra=${extra//,/ }
  if grep -q '"finished": true' "results/p6a/raw/$run/state.json" 2>/dev/null; then
    echo "$(date) skip $run (finished)"; continue
  fi
  echo "$(date) queue $run ($rt at $rate req/s, 72 h)"
  $SLOT heavy --label "p6a $run: 72 h runtime soak (owner-approved)" -- \
    bash -c "scripts/assert_local.sh && $PY -m p6a.soak --runtime $rt --mode soak --rate $rate --duration-h 72 $extra --run-id $run; \
      rc=\$?; scripts/kill_own_ports.sh 11500 11600; exit \$rc"
  echo "$(date) $run exit $?"
done
echo "$(date) soak block finished"
