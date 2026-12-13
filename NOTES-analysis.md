# P6a analysis to-dos (found during runs)

- 2026-11-10, agent-a1-none: a 60-fact probe takes about 300 s on A1 (about 6 s per question), and
  open-loop arrivals queue behind it (max queue delay 305 s right after the n=250 probe).
  In the action runs, the pre-action probe directly precedes each action, so
  `analyze.agent_tables` must not count probe-caused backlog as "requests delayed" by the
  action. Fix: count arrivals inside [t_start, t_end], plus only the extra backlog the action adds
  (queue length at t_end minus at t_start, from interactions.jsonl arrival and start times).
  Report probe overhead separately.

Done 2026-11-10: analyze.py now reports requests_delayed = arrivals during [t_start, t_end], plus
backlog_at_start and backlog_at_end as separate columns. Requests already queued at t_start are
also delayed by the downtime; they are reported, not merged, because in production no probe
would have queued them.

- 2026-11-13, hosted batch: with 9 concurrent runs pinned to one provider (DeepInfra via OpenRouter),
  per-chat-call latency was about 6 s, against about 1.7 s in the 2-run pilot. A1 compaction's per-call
  time rose from 3.15 to 6.09 s during the run. A2 runs fell behind their 0.07/s arrival rate
  (per interaction 13–23 s), so queue delays grew to minutes (A2 compaction: 2.7 h). Consequences
  for analysis:
  - The hosted arm's latency trends mix provider load with agent aging. Report per-interaction
    latency against concurrent-run count (from hosted-batch.jsonl), or restrict latency claims to
    the local run and to agent-local terms (retrieval_s, store write time).
  - "Requests delayed" for A2 is dominated by saturation; report it per the backlog columns.
  - Runs cut by the 11.75 h batch cap end with a time_cap event; report their n.

- 2026-11-13, coordinator decision: the hosted batch runs to its own cap (~00:19), with no early stop. Analysis plan:
  (a) Derive, for every interaction, the number of concurrently active runs from hosted-batch.jsonl
      (run_started and run_finished times) and add it to a derived per-interaction table.
  (b) Fit latency trends with concurrency as a covariate, or within stretches of constant concurrency.
  (c) Primary aging measures for the hosted arm: memory footprint, store growth (checkpoint and mem0
      sizes) and probe accuracy. THREATS must say that hosted-call latency is confounded by co-tenant load.
  Correction to the coordinator's note: mem0 write time (mem_write_s) is NOT purely local. It includes
  mem0's hosted LLM extraction calls (api_chat_s), so it is also load-confounded. The agent-local terms
  are retrieval_s and (mem_write_s − hosted call time in that write). Check both against concurrency.
  (d) Runs cut at the cap (expected: A2 compaction, ~800 of 1,000): one later resume job at the same
      concurrency they had near the end (other runs started as load-only companions), noted as a
      discontinuity.
