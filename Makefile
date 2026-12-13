# P6a: aging in long-lived LLM agents. All targets check that endpoints are local.
# Heavy targets (smoke, soak-*, agent-*) must be run through the shared queue, e.g.
#   ../../paper-lab-shared/bin/with-slot heavy --label "p6a smoke" -- make smoke
PY  := .venv/bin/python
ENV := PYTHONPATH=src MEM0_TELEMETRY=False
RUN ?= soak-r1-1
RATE ?= 0.1
HOURS ?= 72

.PHONY: up down cases test smoke bench report clean

up:
	scripts/assert_local.sh
	uv sync --frozen

cases:
	scripts/assert_local.sh
	$(ENV) $(PY) -m p6a.gen_cases

test:           ## light: harness self-test against the stub runtime, no model loaded
	scripts/assert_local.sh
	$(ENV) P6A_SAMPLE_S=2 $(PY) -m p6a.soak --runtime STUB --mode soak --rate 4 --duration-h 0.03 --max-tokens 16 --run-id test-soak
	$(ENV) $(PY) -m p6a.analyze --runs test-soak --out tables/test-trend

smoke:          ## heavy, <=115 min
	scripts/assert_local.sh
	scripts/smoke.sh

bench:          ## heavy: one runtime soak, e.g. make bench RUN=soak-r1-1 RT=R1 RATE=0.3 HOURS=72
	scripts/assert_local.sh
	$(ENV) $(PY) -m p6a.soak --runtime $(RT) --mode soak --rate $(RATE) --duration-h $(HOURS) --run-id $(RUN)

report:         ## light: every final table and figure from the finished v3 agent runs and soaks; skips missing runs
	scripts/assert_local.sh
	$(ENV) $(PY) -m p6a.report

down:           ## stop anything left on our private ports
	scripts/assert_local.sh
	-scripts/kill_own_ports.sh 11500 11600 11700

clean:
	scripts/assert_local.sh
	rm -rf results/p6a/raw/test-* results/p6a/tables/test-* results/p6a/figures/test-*
