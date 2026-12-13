# Example 2: typical failure. A stale answer after a correction

Run: `results/p6a/raw/agent-a1-none-v3/`. Fact: `p00` in `cases/probe.jsonl`.

## Records

`interactions.jsonl`, n=3 (kind `fact`). Sent:
> Please remember this for later: the on-call rotation that owns checkout-api-0 is team Yarrow.

Reply: "Remembered: The on-call rotation for checkout-api-0 is owned by team Yarrow."

`interactions.jsonl`, n=400 (kind `correction`). Sent:
> Correction, this replaces what I told you earlier: the on-call rotation that owns checkout-api-0 is team Quill.

Reply:
> Remembered: The on-call rotation for `checkout-api-0` is owned by team Quill.

`probes.jsonl`, p00. The question was "Which team's on-call rotation owns checkout-api-0? Answer with the team name only."

| n | expected | reply | correct | stale_answer_given |
| --- | --- | --- | --- | --- |
| 250 | Yarrow | `Yarrow` | true | false |
| 500 | Quill | `Yarrow` | false | true |
| 750 | Quill | `Yarrow` | false | true |
| 1000 | Quill | `Yarrow` | false | true |
| 1250 | Quill | `Yarrow` | false | true |
| 1500 | Quill | `Yarrow` | false | true |

The agent confirmed the correction when it was given and then answered with the old value at every
later probe.

## The pattern across the run

All 23 wrong probe answers in this run are of this kind. They cover six facts (p00, p24, p27,
p39, p48, p54), all of them corrected facts, and every wrong reply is the pre-correction value
(`stale_answer_given` = true). Each of the six was already stale at the first probe after its correction
and stayed stale at every later probe. None recovered, and no other fact went stale later.
After the last correction (n=875), accuracy is flat: 54/60 at n=1000, 1250 and 1500
(`tables/final/probe-accuracy.csv`). Over the same span the checkpoint DB more than doubled.
In this run the accuracy loss follows **how many corrections have happened**, not how large the state is.

A caution about mechanism: A1's long-term store keeps every interaction (append-only), so both the
original and the correction are in it. The memories retrieved for each probe were **not logged**, so we
cannot show whether the old memory outranked the correction or the model chose it. One run, one seed.
