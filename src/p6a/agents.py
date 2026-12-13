"""The two agents under test. Backend "local": both use R1 (our private `ollama serve`).
Backend "hosted": both use qwen/qwen3-32b and a hosted embedder on OpenRouter (hosted.py).

A1  LangGraph 1.2: conversation state in a SqliteSaver checkpointer (one thread, grows every
    turn) plus long-term memory in LangGraph's SqliteStore with semantic search (append-only:
    every interaction is stored). The prompt has the system text, a running summary (if
    compacted), the top-4 retrieved memories and the last 12 messages.
A2  mem0 2.2: an LLM extracts facts from each turn and decides ADD/UPDATE/DELETE against a
    FAISS store. The prompt has the system text, the top-5 retrieved memories and a 6-message
    in-process window, which is lost on restart, as in mem0's own examples.

Shared interface: interact(text), probe(question), stats(), compact(), prune(cap), context_reset().
Probes are read-only: they never write to state or memory.
context_reset drops the short-term window/summary and keeps long-term memory (hosted arm's
replacement for the runtime cache flush, which has no meaning without a local runtime).
"""
import os
import sqlite3
import time
from pathlib import Path

from . import hosted
from .common import EMBED_MODEL, NO_THINK, OLLAMA_MODEL, R1_URL

SYSTEM = ("You are an SRE assistant with long-term memory. Use the memories and conversation to "
          "answer. When asked to remember something, confirm briefly. For incidents, give the "
          "likely cause in one line and at most three next checks.")
NUM_CTX = 8192
NUM_PREDICT = 256
NUM_PREDICT_MEM = 1024  # mem0 extraction and A2 consolidation, as in the local arm


class HostedChatLC:
    """LangChain-style `invoke(messages) -> AIMessage` over the hosted client (A1)."""
    ROLES = {"system": "system", "human": "user", "ai": "assistant"}

    def __init__(self, client: "hosted.Client", max_tokens: int):
        self.c, self.max_tokens = client, max_tokens

    def invoke(self, messages):
        from langchain_core.messages import AIMessage
        r = self.c.chat([{"role": self.ROLES[m.type], "content": m.content} for m in messages], self.max_tokens)
        return AIMessage(r["content"], usage_metadata={"input_tokens": r["in_tokens"] or 0,
                                                       "output_tokens": r["out_tokens"] or 0,
                                                       "total_tokens": (r["in_tokens"] or 0) + (r["out_tokens"] or 0)})


def _fsize(*paths) -> int:
    total = 0
    for p in paths:
        for suffix in ("", "-wal", "-shm"):
            q = Path(str(p) + suffix)
            if q.exists():
                total += q.stat().st_size if q.is_file() else sum(f.stat().st_size for f in q.rglob("*")
                                                                  if f.is_file())
    return total


class A1:
    name = "A1-langgraph"
    WINDOW = 12
    TOP_K = 4

    def __init__(self, workdir: Path, backend: str = "local"):
        from langgraph.checkpoint.sqlite import SqliteSaver
        from langgraph.graph import START, MessagesState, StateGraph
        from langgraph.store.sqlite import SqliteStore

        workdir.mkdir(parents=True, exist_ok=True)
        self.ckpt_path = workdir / "checkpoints.sqlite"
        self.store_path = workdir / "store.sqlite"
        self.backend = backend
        if backend == "hosted":
            self.client = hosted.Client()
            embed, dims = (lambda texts: self.client.embed(texts)), hosted.EMBED_DIMS
            self.llm = HostedChatLC(self.client, NUM_PREDICT)
        else:
            from langchain_ollama import ChatOllama, OllamaEmbeddings
            embed, dims = OllamaEmbeddings(model=EMBED_MODEL, base_url=R1_URL), 768
            self.llm = ChatOllama(model=OLLAMA_MODEL, base_url=R1_URL, temperature=0, reasoning=False,
                                  num_ctx=NUM_CTX, num_predict=NUM_PREDICT, seed=0)
        self.saver = SqliteSaver(sqlite3.connect(self.ckpt_path, check_same_thread=False))
        self.store = SqliteStore(sqlite3.connect(self.store_path, check_same_thread=False,
                                                 isolation_level=None),
                                 index={"dims": dims, "fields": ["text"], "embed": embed})
        self.store.setup()
        self.cfg = {"configurable": {"thread_id": "main"}}
        self.m = {}

        class State(MessagesState):
            summary: str
            n: int

        def respond(state: State):
            last = state["messages"][-1].content
            t0 = time.monotonic()
            hits = self.store.search(("memories",), query=last, limit=self.TOP_K)
            self.m["retrieval_s"] = time.monotonic() - t0
            prompt = self._prompt(state.get("summary", ""), hits, state["messages"][-self.WINDOW:])
            t1 = time.monotonic()
            reply = self.llm.invoke(prompt)
            self.m["llm_s"] = time.monotonic() - t1
            self.m["ctx_tokens"] = (reply.usage_metadata or {}).get("input_tokens")
            self.m["out_tokens"] = (reply.usage_metadata or {}).get("output_tokens")
            return {"messages": [reply], "n": state.get("n", 0) + 1}

        g = StateGraph(State)
        g.add_node("respond", respond)
        g.add_edge(START, "respond")
        self.app = g.compile(checkpointer=self.saver, store=self.store)

    def _prompt(self, summary, hits, window):
        from langchain_core.messages import SystemMessage
        mem = "\n".join(f"- {h.value['text'][:400]}" for h in hits)
        sys = SYSTEM + (f"\n\nSummary of earlier conversation:\n{summary}" if summary else "") + \
            (f"\n\nRelevant memories:\n{mem}" if mem else "")
        return [SystemMessage(sys)] + list(window)

    def interact(self, text: str) -> dict:
        from langchain_core.messages import HumanMessage
        self.m = {}
        t0 = time.monotonic()
        out = self.app.invoke({"messages": [HumanMessage(text + NO_THINK)]}, self.cfg)
        reply = out["messages"][-1].content
        t1 = time.monotonic()
        n = out.get("n", 0)
        self.store.put(("memories",), f"m{n:07d}", {"text": f"User: {text}\nAssistant: {reply}", "n": n})
        self.m["mem_write_s"] = time.monotonic() - t1
        self.m["total_s"] = time.monotonic() - t0
        return {"reply": reply, **self.m}

    def probe(self, question: str) -> dict:
        from langchain_core.messages import HumanMessage
        st = self.app.get_state(self.cfg).values
        t0 = time.monotonic()
        hits = self.store.search(("memories",), query=question, limit=self.TOP_K)
        r_s = time.monotonic() - t0
        reply = self.llm.invoke(self._prompt(st.get("summary", ""), hits,
                                             list(st.get("messages", []))[-self.WINDOW:] +
                                             [HumanMessage(question + NO_THINK)])).content
        return {"reply": reply, "retrieval_s": r_s}

    def stats(self) -> dict:
        st = self.app.get_state(self.cfg).values
        n_mem = self.store.conn.execute("SELECT COUNT(*) FROM store").fetchone()[0]
        n_ckpt = self.saver.conn.execute("SELECT COUNT(*) FROM checkpoints").fetchone()[0]
        return {"state_messages": len(st.get("messages", [])), "summary_chars": len(st.get("summary", "")),
                "interactions": st.get("n", 0), "mem_items": n_mem, "checkpoints": n_ckpt,
                "ckpt_bytes": _fsize(self.ckpt_path), "store_bytes": _fsize(self.store_path)}

    def compact(self) -> dict:
        """Summarise everything older than the window into the running summary, then drop it."""
        from langchain_core.messages import HumanMessage, RemoveMessage, SystemMessage
        st = self.app.get_state(self.cfg).values
        msgs = st.get("messages", [])
        old = msgs[:-self.WINDOW]
        if not old:
            return {"removed": 0}
        t0 = time.monotonic()
        transcript = "\n".join(f"{m.type}: {m.content[:600]}" for m in old)[-24000:]
        summary = self.llm.invoke([
            SystemMessage("Summarise this conversation for your own future use. Keep every fact the user "
                          "asked you to remember: team names, runbook ids, weekdays, versions. Be concise."),
            HumanMessage(f"Earlier summary:\n{st.get('summary', '')}\n\nConversation:\n{transcript}{NO_THINK}")
        ]).content
        self.app.update_state(self.cfg, {"messages": [RemoveMessage(id=m.id) for m in old], "summary": summary},
                              as_node="respond")
        return {"removed": len(old), "summary_chars": len(summary), "seconds": time.monotonic() - t0}

    def prune(self, cap: int) -> dict:
        """Delete the oldest long-term memories beyond `cap`."""
        t0 = time.monotonic()
        keys = [r[0] for r in self.store.conn.execute(
            "SELECT key FROM store WHERE prefix = 'memories' ORDER BY key").fetchall()]
        drop = keys[:-cap] if len(keys) > cap else []
        for k in drop:
            self.store.delete(("memories",), k)
        return {"removed": len(drop), "seconds": time.monotonic() - t0}

    def flush_cache(self) -> dict:
        return {"note": "A1 has no agent-side cache; flush applies to the runtime (R1)"}

    def context_reset(self) -> dict:
        """Drop the conversation window and running summary; keep the long-term store."""
        from langchain_core.messages import RemoveMessage
        t0 = time.monotonic()
        st = self.app.get_state(self.cfg).values
        msgs = st.get("messages", [])
        self.app.update_state(self.cfg, {"messages": [RemoveMessage(id=m.id) for m in msgs], "summary": ""},
                              as_node="respond")
        return {"removed": len(msgs), "summary_chars_dropped": len(st.get("summary", "")),
                "seconds": time.monotonic() - t0}


class A2:
    name = "A2-mem0"
    WINDOW = 6
    TOP_K = 5
    USER = "sre"

    def __init__(self, workdir: Path, backend: str = "local"):
        from mem0 import Memory

        workdir.mkdir(parents=True, exist_ok=True)
        self.workdir = workdir
        self.backend = backend
        self.window: list[dict] = []
        self.n = 0
        if backend == "hosted":
            self.client = hosted.Client()
            # mem0's own OpenAI-compatible LLM and embedder, pointed at OpenRouter. Their openai
            # client objects are then swapped for a shim over hosted.Client, which adds the pinned
            # provider, reasoning off, seed and the cost ledger; the key never enters mem0's config.
            self.m_mem = Memory.from_config({
                "llm": {"provider": "openai", "config": {"model": hosted.CHAT_MODEL, "temperature": 0,
                                                          "max_tokens": NUM_PREDICT_MEM, "api_key": "via-shim",
                                                          "openai_base_url": hosted.BASE_URL}},
                "embedder": {"provider": "openai", "config": {"model": hosted.EMBED_MODEL, "api_key": "via-shim",
                                                               "openai_base_url": hosted.BASE_URL,
                                                               "embedding_dims": hosted.EMBED_DIMS}},
                "vector_store": {"provider": "faiss", "config": {"collection_name": "p6a",
                                                                  "path": str(workdir / "faiss"),
                                                                  "embedding_model_dims": hosted.EMBED_DIMS}},
                "history_db_path": str(workdir / "history.db"),
            })
            self.m_mem.llm.client = hosted.OpenAIShim(self.client, "mem0", NUM_PREDICT_MEM)
            self.m_mem.embedding_model.client = hosted.OpenAIShim(self.client, "mem0", NUM_PREDICT_MEM)
            return
        import ollama
        self.m_mem = Memory.from_config({
            "llm": {"provider": "ollama", "config": {"model": OLLAMA_MODEL, "ollama_base_url": R1_URL,
                                                      "temperature": 0, "max_tokens": 1024}},
            "embedder": {"provider": "ollama", "config": {"model": EMBED_MODEL, "ollama_base_url": R1_URL,
                                                           "embedding_dims": 768}},
            "vector_store": {"provider": "faiss", "config": {"collection_name": "p6a",
                                                              "path": str(workdir / "faiss"),
                                                              "embedding_model_dims": 768}},
            "history_db_path": str(workdir / "history.db"),
        })
        # mem0's Ollama LLM has no switch for Qwen3 thinking. Force it off so extraction
        # calls stay short and their JSON parses. This is our only change to mem0's behaviour.
        orig = self.m_mem.llm.client.chat
        self.m_mem.llm.client.chat = lambda **kw: orig(think=False, **kw)
        self.client = ollama.Client(host=R1_URL)

    def _search(self, q):
        t0 = time.monotonic()
        hits = self.m_mem.search(q, top_k=self.TOP_K, filters={"user_id": self.USER}).get("results", [])
        return hits, time.monotonic() - t0

    def _llm(self, msgs, num_predict) -> dict:
        """One chat call on either backend: {content, in_tokens, out_tokens}."""
        if self.backend == "hosted":
            return self.client.chat(msgs, num_predict)
        opts = {"temperature": 0, "num_predict": num_predict}
        if num_predict == NUM_PREDICT:
            opts.update(num_ctx=NUM_CTX, seed=0)
        r = self.client.chat(model=OLLAMA_MODEL, messages=msgs, think=False, options=opts)
        return {"content": r.message.content, "in_tokens": r.prompt_eval_count, "out_tokens": r.eval_count}

    def _chat(self, hits, window):
        mem = "\n".join(f"- {h['memory']}" for h in hits)
        msgs = [{"role": "system", "content": SYSTEM + (f"\n\nRelevant memories:\n{mem}" if mem else "")}] + window
        return self._llm(msgs, NUM_PREDICT)

    def interact(self, text: str) -> dict:
        t0 = time.monotonic()
        hits, r_s = self._search(text)
        user = {"role": "user", "content": text + NO_THINK}
        t1 = time.monotonic()
        r = self._chat(hits, self.window + [user])
        llm_s = time.monotonic() - t1
        reply = r["content"]
        t2 = time.monotonic()
        res = self.m_mem.add([{"role": "user", "content": text}, {"role": "assistant", "content": reply}],
                             user_id=self.USER)
        mem_s = time.monotonic() - t2
        self.window = (self.window + [user, {"role": "assistant", "content": reply}])[-self.WINDOW:]
        self.n += 1
        events = [e.get("event") for e in res.get("results", [])]
        return {"reply": reply, "retrieval_s": r_s, "llm_s": llm_s, "mem_write_s": mem_s,
                "total_s": time.monotonic() - t0, "ctx_tokens": r["in_tokens"],
                "out_tokens": r["out_tokens"], "mem_events": events}

    def probe(self, question: str) -> dict:
        hits, r_s = self._search(question)
        r = self._chat(hits, self.window + [{"role": "user", "content": question + NO_THINK}])
        return {"reply": r["content"], "retrieval_s": r_s}

    def _all(self):
        return self.m_mem.get_all(filters={"user_id": self.USER}, top_k=1_000_000).get("results", [])

    def stats(self) -> dict:
        return {"state_messages": len(self.window), "interactions": self.n, "mem_items": len(self._all()),
                "store_bytes": _fsize(self.workdir / "faiss"), "history_bytes": _fsize(self.workdir / "history.db")}

    def compact(self) -> dict:
        """Consolidate the memory store: the LLM rewrites each chunk of 40 memories into at most 20."""
        t0 = time.monotonic()
        mems = sorted(self._all(), key=lambda m: m.get("created_at") or "")
        before = len(mems)
        for i in range(0, len(mems), 40):
            chunk = mems[i:i + 40]
            text = "\n".join(f"- {m['memory']}" for m in chunk)
            r = self._llm([{"role": "user", "content":
                            "Merge these notes into at most 20 short, non-overlapping facts, one "
                            "per line starting with '- '. Keep every name, id, weekday and version "
                            f"exactly.\n{text}{NO_THINK}"}], NUM_PREDICT_MEM)
            facts = [ln[2:].strip() for ln in r["content"].splitlines() if ln.startswith("- ")]
            for m in chunk:
                self.m_mem.delete(m["id"])
            for f in facts:
                self.m_mem.add(f, user_id=self.USER, infer=False)
        return {"before": before, "after": len(self._all()), "seconds": time.monotonic() - t0}

    def prune(self, cap: int) -> dict:
        t0 = time.monotonic()
        mems = sorted(self._all(), key=lambda m: m.get("created_at") or "")
        drop = mems[:-cap] if len(mems) > cap else []
        for m in drop:
            self.m_mem.delete(m["id"])
        return {"removed": len(drop), "seconds": time.monotonic() - t0}

    def flush_cache(self) -> dict:
        return {"note": "A2 has no agent-side cache; flush applies to the runtime (R1)"}

    def context_reset(self) -> dict:
        """Drop the in-process conversation window; keep the mem0 fact store."""
        n = len(self.window)
        self.window = []
        return {"removed": n, "seconds": 0.0}


def make(name: str, workdir: Path, backend: str = "local"):
    os.environ["MEM0_TELEMETRY"] = "False"
    return {"A1": A1, "A2": A2}[name](workdir, backend)
