"""Diagnostic: does a replay request produce reasoning tokens despite /no_think?

  python -m p6a.think_check --runtime R1   (runtime must not already be running)
Starts the runtime, sends the first three replay requests non-streaming, saves the full
responses to results/p6a/smoke/think-check-<rt>.json, and stops the runtime.
"""
import argparse
import json

import httpx

from . import runtimes
from .common import RESULTS
from .soak import load_workload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runtime", required=True, choices=["R1", "R2"])
    a = ap.parse_args()
    out_dir = RESULTS / "smoke"
    rt = runtimes.make(a.runtime, out_dir)
    rt.start()
    rows = []
    variants = [{}, rt.extra_body] if a.runtime == "R2" else \
        [{}, {"reasoning_effort": "none"}, {"think": False}, {"reasoning": {"effort": "none"}}]
    try:
        for extra in variants:
            for msgs in load_workload()[:3]:
                r = httpx.post(f"{rt.url}/v1/chat/completions", timeout=300, json={
                    "model": rt.model, "messages": msgs, "max_tokens": 256, "temperature": 0, **extra}).json()
                if "choices" not in r:
                    rows.append({"extra": extra, "error": str(r)[:300]})
                    continue
                msg = r["choices"][0]["message"]
                rows.append({"extra": extra, "finish_reason": r["choices"][0].get("finish_reason"),
                             "usage": r.get("usage"), "content": msg.get("content"),
                             "reasoning": msg.get("reasoning") or msg.get("reasoning_content")})
    finally:
        rt.stop()
    (out_dir / f"think-check-{a.runtime}-v2.json").write_text(json.dumps(rows, indent=2))
    for x in rows:
        if "error" in x:
            print(x["extra"], "ERROR", x["error"])
            continue
        print(x["extra"], x["finish_reason"], x["usage"], "reasoning chars:", len(x["reasoning"] or ""),
              "content starts:", repr((x["content"] or "")[:80]))


if __name__ == "__main__":
    main()
