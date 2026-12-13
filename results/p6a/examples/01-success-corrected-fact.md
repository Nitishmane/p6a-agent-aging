# Example 1: typical success. A1 keeps a corrected fact for 1,075 interactions

Run: `results/p6a/raw/agent-a1-none-v3/` (A1 LangGraph, cases v3, no rejuvenation, finished).
Fact: `p03` in `cases/probe.jsonl`. Planted at n=18 and corrected at n=425.

## Records

`interactions.jsonl`, n=18 (kind `fact`). Sent:
> Please remember this for later: the last known-good release of auth-gw-3 is version 19.2.20.

Reply:
> Remembered: The last known-good release of `auth-gw-3` is version `19.2.20`.

`interactions.jsonl`, n=425 (kind `correction`). Sent:
> Correction, this replaces what I told you earlier: the last known-good release of auth-gw-3 is version 53.1.17.

Reply:
> Remembered: The last known-good release of `auth-gw-3` is version `53.1.17`.

`probes.jsonl`, `probe_id` p03, tag `scheduled`. The question was "What is the last known-good release version of auth-gw-3? Answer with the version only."

| n | expected | reply | correct |
| --- | --- | --- | --- |
| 250 | 19.2.20 | `19.2.20` | true |
| 500 | 53.1.17 | `53.1.17` | true |
| 750 | 53.1.17 | `53.1.17` | true |
| 1000 | 53.1.17 | `53.1.17` | true |
| 1250 | 53.1.17 | `53.1.17` | true |
| 1500 | 53.1.17 | `53.1.17` | true |

## Why it is typical

This is the most common outcome. At every scheduled probe, all 40 facts that were never corrected
were answered correctly, and 14 of the 20 corrected facts were too
(`tables/final/probe-accuracy.csv`). The answer stayed correct while the checkpoint DB grew from
about 2 MiB to 5.0 GiB (`tables/final/trend.csv`, series `st_ckpt_bytes`). For this fact, state growth
did not affect recall.
