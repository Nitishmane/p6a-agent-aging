"""Hosted backend for the agent arm: OpenRouter chat completions and embeddings.

Every API call (chat and embeddings) goes through `Client.chat` / `Client.embed`, which
  - pins one provider with no fallbacks, sets temperature 0, seed 0 and turns reasoning off;
  - retries 429/5xx/timeouts with backoff and records latency, attempts and HTTP errors;
  - appends one line per call to results/p6a/cost.jsonl (model, tokens, cost_usd from
    OpenRouter's usage accounting, run_id, purpose);
  - refuses new calls once the ledger total reaches BUDGET_USD (raises BudgetExceeded).

The API key is read from OPENROUTER_API_KEY only and is never written anywhere.
`OpenAIShim` exposes the subset of the openai client that mem0 uses, so mem0's own OpenAI
LLM and embedder classes run unchanged on top of this client.
"""
import fcntl
import json
import os
import threading
import time

import openai

from .anon import redact
from .common import RESULTS, utcnow

BASE_URL = "https://openrouter.ai/api/v1"
CHAT_MODEL = "qwen/qwen3-32b"
CHAT_PROVIDER = "deepinfra"          # cheapest of the 3 providers on 2026-11-12; supports seed + json mode
EMBED_MODEL = "perplexity/pplx-embed-v1-0.6b"  # cheapest paid (non-:free) embedding model on 2026-11-12
EMBED_PROVIDER = "perplexity"        # its only provider
EMBED_DIMS = int(os.environ.get("P6A_EMBED_DIMS", "1024"))  # checked against the API by hosted_check
REASONING_OFF = {"enabled": False}
BUDGET_USD = float(os.environ.get("P6A_BUDGET_USD", "40"))
LEDGER = RESULTS / "cost.jsonl"
MAX_ATTEMPTS = 5
TIMEOUT_S = 180


class BudgetExceeded(RuntimeError):
    pass


class _Ledger:
    """Shared append-only ledger. Each process tails the file to keep a running total that
    includes every other process's calls, so the guard is global across parallel runs."""

    def __init__(self, path=LEDGER):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.offset = 0
        self.total = 0.0

    def _refresh(self):
        if not self.path.exists():
            return
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            data = f.read()
        end = data.rfind(b"\n") + 1
        for line in data[:end].splitlines():
            try:
                self.total += float(json.loads(line).get("cost_usd") or 0)
            except (ValueError, AttributeError):
                pass
        self.offset += end

    def spent(self) -> float:
        with self.lock:
            self._refresh()
            return self.total

    def check(self):
        if self.spent() >= BUDGET_USD:
            raise BudgetExceeded(f"BudgetExceeded: P6a ledger total {self.total:.4f} USD >= budget {BUDGET_USD} USD")

    def append(self, rec: dict):
        line = (redact(json.dumps(rec)) + "\n").encode()  # anonymity rule
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            os.write(fd, line)
            os.fsync(fd)
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)


class _Acc:
    """Per-request accumulator of API calls (the agent server serialises requests)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reset()

    def reset(self):
        with self.lock:
            self.calls = []

    def add(self, c):
        with self.lock:
            self.calls.append(c)

    def summary(self) -> dict:
        with self.lock:
            cs = list(self.calls)
        chat = [c for c in cs if c["kind"] == "chat"]
        emb = [c for c in cs if c["kind"] == "embed"]
        return {"api_calls": len(cs), "api_chat_calls": len(chat), "api_embed_calls": len(emb),
                "api_s": round(sum(c["latency_s"] for c in cs), 4),
                "api_chat_s": round(sum(c["latency_s"] for c in chat), 4),
                "api_embed_s": round(sum(c["latency_s"] for c in emb), 4),
                "api_chat_latency_s": [round(c["latency_s"], 4) for c in chat],
                "api_retries": sum(c["attempts"] - 1 for c in cs),
                "http_errors": [e for c in cs for e in c["errors"]],
                "api_in_tokens": sum(c["in"] for c in cs), "api_out_tokens": sum(c["out"] for c in cs),
                "api_reasoning_tokens": sum(c.get("reasoning") or 0 for c in chat),
                "api_cost_usd": round(sum(c["cost"] for c in cs), 8),
                "api_providers": sorted({c["provider"] for c in cs if c.get("provider")})}


def _err_code(e) -> str:
    if isinstance(e, openai.APIStatusError):
        return str(e.status_code)
    return type(e).__name__


def _retryable(e) -> bool:
    if isinstance(e, openai.APIStatusError):
        return e.status_code in (408, 409, 429) or e.status_code >= 500
    return isinstance(e, (openai.APIConnectionError, openai.APITimeoutError, _EmptyResponse))


class _EmptyResponse(RuntimeError):
    pass


class Client:
    def __init__(self, run_id: str | None = None):
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise SystemExit("OPENROUTER_API_KEY is not set")
        self.run_id = run_id or os.environ.get("P6A_RUN_ID", "unknown")
        self.oa = openai.OpenAI(api_key=key, base_url=BASE_URL, max_retries=0, timeout=TIMEOUT_S)
        self.ledger = _Ledger()
        self.acc = _Acc()
        self.purpose = "unspecified"  # set by the agent around each operation

    # ---------------------------------------------------------------------------------------
    def _call(self, kind, purpose, fn):
        self.ledger.check()
        errors = []
        for attempt in range(1, MAX_ATTEMPTS + 1):
            t0 = time.monotonic()
            try:
                resp = fn()
                if kind == "chat" and not getattr(resp, "choices", None):
                    raise _EmptyResponse(str(getattr(resp, "model_extra", {}).get("error"))[:200])
                if kind == "embed" and not getattr(resp, "data", None):
                    raise _EmptyResponse("no embedding data")
                return resp, time.monotonic() - t0, attempt, errors
            except Exception as e:  # noqa: BLE001 - classified below
                errors.append(_err_code(e))
                if not _retryable(e) or attempt == MAX_ATTEMPTS:
                    self._log(kind, purpose, None, time.monotonic() - t0, attempt, errors, failed=repr(e)[:300])
                    if isinstance(e, openai.APIStatusError) and e.status_code == 402:
                        # OpenRouter out of credit (shared account): stop cleanly like the budget guard
                        raise BudgetExceeded("BudgetExceeded: OpenRouter 402 (insufficient credit)") from e
                    raise
                time.sleep(min(30, 2 ** (attempt - 1)))

    def _log(self, kind, purpose, resp, latency, attempts, errors, failed=None):
        u = getattr(resp, "usage", None)
        extra = (getattr(u, "model_extra", None) or {}) if u else {}
        details = getattr(u, "completion_tokens_details", None) if u else None
        reasoning = getattr(details, "reasoning_tokens", None) if details else None
        cost = extra.get("cost")
        rec = {"t": utcnow(), "run_id": self.run_id, "purpose": purpose, "kind": kind,
               "model": getattr(resp, "model", None) or (CHAT_MODEL if kind == "chat" else EMBED_MODEL),
               "provider": (getattr(resp, "model_extra", None) or {}).get("provider") if resp else None,
               "input_tokens": getattr(u, "prompt_tokens", 0) if u else 0,
               "output_tokens": getattr(u, "completion_tokens", 0) or 0 if u else 0,
               "reasoning_tokens": reasoning, "cost_usd": float(cost) if cost is not None else 0.0,
               "cost_reported": cost is not None, "latency_s": round(latency, 4), "attempts": attempts,
               "http_errors": errors, "gen_id": getattr(resp, "id", None)}
        if failed:
            rec["failed"] = failed
        self.ledger.append(rec)
        self.acc.add({"kind": kind, "latency_s": latency, "attempts": attempts, "errors": errors,
                      "in": rec["input_tokens"], "out": rec["output_tokens"], "reasoning": reasoning,
                      "cost": rec["cost_usd"], "provider": rec["provider"]})
        return rec

    # ---------------------------------------------------------------------------------------
    def chat_raw(self, messages, max_tokens, purpose=None, **params):
        """OpenAI-style chat.completions.create with our pinned settings. Returns the response."""
        purpose = purpose or self.purpose
        params.pop("model", None)
        params.pop("reasoning_effort", None)
        params["temperature"] = 0
        params["max_tokens"] = max_tokens
        params["seed"] = 0
        body = {"reasoning": REASONING_OFF, "usage": {"include": True},
                "provider": {"order": [CHAT_PROVIDER], "allow_fallbacks": False}}
        resp, lat, att, errs = self._call("chat", purpose, lambda: self.oa.chat.completions.create(
            model=CHAT_MODEL, messages=messages, extra_body=body, **params))
        self._log("chat", purpose, resp, lat, att, errs)
        return resp

    def chat(self, messages, max_tokens, purpose=None) -> dict:
        r = self.chat_raw(messages, max_tokens, purpose)
        msg = r.choices[0].message
        u = r.usage
        return {"content": msg.content or "", "in_tokens": getattr(u, "prompt_tokens", None),
                "out_tokens": getattr(u, "completion_tokens", None),
                "reasoning": (getattr(msg, "model_extra", None) or {}).get("reasoning")}

    def embed_raw(self, texts, purpose=None):
        purpose = purpose or self.purpose
        body = {"provider": {"order": [EMBED_PROVIDER], "allow_fallbacks": False}, "usage": {"include": True}}
        resp, lat, att, errs = self._call("embed", purpose, lambda: self.oa.embeddings.create(
            model=EMBED_MODEL, input=list(texts), encoding_format="float", extra_body=body))
        self._log("embed", purpose, resp, lat, att, errs)
        return resp

    def embed(self, texts, purpose=None) -> list[list[float]]:
        if not texts:
            return []
        r = self.embed_raw(texts, purpose)
        return [d.embedding for d in sorted(r.data, key=lambda d: d.index)]


class OpenAIShim:
    """The parts of `openai.OpenAI` that mem0's OpenAI LLM and embedder call."""

    def __init__(self, client: Client, purpose_prefix: str, max_tokens: int):
        self.c, self.prefix, self.max_tokens = client, purpose_prefix, max_tokens
        shim = self

        class _Completions:
            def create(self, messages, max_tokens=None, **params):
                return shim.c.chat_raw(messages, shim.max_tokens, purpose=f"{shim.prefix}:{shim.c.purpose}",
                                       **{k: v for k, v in params.items()
                                          if k in ("response_format", "tools", "tool_choice")})

        class _Chat:
            completions = _Completions()

        class _Embeddings:
            def create(self, input, model=None, encoding_format=None, dimensions=None, **_):
                return shim.c.embed_raw(input if isinstance(input, list) else [input],
                                        purpose=f"{shim.prefix}:{shim.c.purpose}")

        self.chat = _Chat()
        self.embeddings = _Embeddings()


def spent() -> float:
    return _Ledger().spent()
