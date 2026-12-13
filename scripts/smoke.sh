#!/bin/bash
# P6a smoke test. Each part runs inside ONE heavy slot (it brings up and tears down everything):
#   ../../paper-lab-shared/bin/with-slot heavy --label "p6a smoke A: R1+A1+A2 (<=90 min)" -- scripts/smoke.sh A
#   ../../paper-lab-shared/bin/with-slot heavy --label "p6a smoke B: R2 (<=30 min)" -- scripts/smoke.sh B
# Part A = steps 1, 2, 5, 6. Part B = steps 3, 4 (needs the MLX weights).
# Part C (<=30 min) = R1 re-measured with thinking disabled by a request field, after part B
#   showed Ollama's /v1 ignores the /no_think soft switch.
# Steps (each capped):
#   1 R1 capacity, closed loop C=4, 6 min      -> X1 (completed req/s)
#   2 R1 open loop at 0.6*X1, 20 min, SIGKILL at 8 min then resume
#   3 R2 capacity, 6 min                       -> X2
#   4 R2 open loop at 0.6*X2, 15 min
#   5 A1 closed loop, 155 interactions, probe at 150, compaction at 150 (cap 25 min)
#   6 A2 closed loop, 60 interactions, probes at 30/60, pruning at 60 to 20 items (cap 25 min)
# A watchdog ends part A at 90 min and part B at 30 min, so the slot is never held past 2 h.
set -u
PART="${1:?usage: smoke.sh A|B|C}"
cd "$(dirname "$0")/.."
export PYTHONPATH=src MEM0_TELEMETRY=False
PY=.venv/bin/python
OUT=results/p6a/raw
SMOKE=results/p6a/smoke
mkdir -p "$SMOKE"
LOG="$SMOKE/smoke.log"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

cleanup() {
  # stop our own leftovers on the private ports (ownership checked, see kill_own_ports.sh)
  scripts/kill_own_ports.sh 11500 11600 11700 | tee -a "$LOG"
  [ -n "${WATCHDOG:-}" ] && kill "$WATCHDOG" 2>/dev/null
  say "cleanup done"
}
trap cleanup EXIT
LIMIT=$([ "$PART" = A ] && echo 5400 || echo 1800)  # B and C: 30 min
( sleep $LIMIT; echo "$(date -u +%FT%TZ) watchdog: $LIMIT s reached, stopping" >> "$LOG"
  pkill -TERM -P $$; kill -TERM $$ ) &  # only this script's own children
WATCHDOG=$!

scripts/assert_local.sh | tee -a "$LOG" || exit 1
say "start; shared ollama app daemon models loaded: $(curl -s -m 3 http://127.0.0.1:11434/api/ps | tr -d '\n' | cut -c1-300)"
say "host: $(sysctl -n machdep.cpu.brand_string), $(sw_vers -productVersion), mem avail $(( $(vm_stat | awk '/Pages free/{print $3}' | tr -d .) * 16384 / 1048576 )) MiB free pages"

cap_rate() {  # completed requests per second over the capacity run, excluding the first minute
  $PY - "$1" <<'EOF'
import json, sys
r = [json.loads(l) for l in open(f"results/p6a/raw/{sys.argv[1]}/requests.jsonl")]
ok = [x for x in r if x.get("ok") and x["elapsed_s"] > 60]
span = max(x["elapsed_s"] for x in ok) - 60
print(f"{len(ok) / span:.4f}")
EOF
}

if [ "$PART" = A ]; then
say "step 1: R1 capacity"
$PY -m p6a.soak --runtime R1 --mode capacity --concurrency 4 --duration-h 0.1 --run-id smoke-r1-cap >>"$LOG" 2>&1
X1=$(cap_rate smoke-r1-cap); R1RATE=$($PY -c "print(round(0.6*$X1,4))")
say "R1 capacity $X1 req/s -> soak rate $R1RATE"

say "step 2: R1 soak at $R1RATE with kill/resume"
$PY -m p6a.soak --runtime R1 --mode soak --rate "$R1RATE" --duration-h 0.333 --run-id smoke-r1-soak >>"$LOG" 2>&1 &
SOAK=$!
sleep 480
kill -9 $SOAK 2>/dev/null; say "SIGKILLed harness pid $SOAK at ~8 min; resuming"
sleep 5
$PY -m p6a.soak --runtime R1 --mode soak --rate "$R1RATE" --duration-h 0.333 --run-id smoke-r1-soak >>"$LOG" 2>&1
say "R1 soak done"
fi

if [ "$PART" = B ]; then
say "diagnostic: reasoning tokens in replay requests"
$PY -m p6a.think_check --runtime R1 >>"$LOG" 2>&1
$PY -m p6a.think_check --runtime R2 >>"$LOG" 2>&1
say "step 3: R2 capacity"
$PY -m p6a.soak --runtime R2 --mode capacity --concurrency 4 --duration-h 0.1 --run-id smoke-r2-cap >>"$LOG" 2>&1
X2=$(cap_rate smoke-r2-cap); R2RATE=$($PY -c "print(round(0.6*$X2,4))")
say "R2 capacity $X2 req/s -> soak rate $R2RATE"

say "step 4: R2 soak at $R2RATE"
$PY -m p6a.soak --runtime R2 --mode soak --rate "$R2RATE" --duration-h 0.25 --run-id smoke-r2-soak >>"$LOG" 2>&1
say "R2 soak done"
fi

if [ "$PART" = A ]; then
say "step 5: A1 growth + compaction"
$PY -m p6a.agent_run --agent A1 --interactions 155 --rate 0 --probe-start 150 --probe-every 1000 \
  --rejuv compaction --rejuv-every 150 --max-hours 0.42 --run-id smoke-a1-compaction >>"$LOG" 2>&1
say "A1 done"

say "step 6: A2 growth + pruning"
$PY -m p6a.agent_run --agent A2 --interactions 60 --rate 0 --probe-start 30 --probe-every 30 \
  --rejuv pruning --rejuv-every 60 --prune-cap 20 --max-hours 0.42 --run-id smoke-a2-pruning >>"$LOG" 2>&1
say "A2 done"
fi

if [ "$PART" = C ]; then
say "part C: pick an Ollama field that disables thinking, then re-measure R1"
$PY -m p6a.think_check --runtime R1 >>"$LOG" 2>&1
EXTRA=$($PY - <<'EOF2'
import json
rows = json.load(open("results/p6a/smoke/think-check-R1-v2.json"))
for extra in [{"reasoning_effort": "none"}, {"think": False}, {"reasoning": {"effort": "none"}}]:
    r = [x for x in rows if x.get("extra") == extra]
    if r and all("error" not in x and len(x.get("reasoning") or "") <= 2 and x["finish_reason"] == "stop" for x in r):
        print(json.dumps(extra)); break
EOF2
)
if [ -z "$EXTRA" ]; then say "no request field disables thinking on R1; stopping part C"; exit 1; fi
export P6A_R1_EXTRA="$EXTRA"; echo "$EXTRA" > results/p6a/smoke/r1-extra-body.json
say "R1 extra body: $EXTRA"
$PY -m p6a.soak --runtime R1 --mode capacity --concurrency 4 --duration-h 0.1 --run-id smoke-r1-cap-v2 >>"$LOG" 2>&1
X1=$(cap_rate smoke-r1-cap-v2); R1RATE=$($PY -c "print(round(0.6*$X1,4))")
say "R1 capacity (thinking off) $X1 req/s -> soak rate $R1RATE"
$PY -m p6a.soak --runtime R1 --mode soak --rate "$R1RATE" --duration-h 0.167 --run-id smoke-r1-soak-v2 >>"$LOG" 2>&1
say "R1 v2 soak done"
fi

say "smoke part $PART finished"
