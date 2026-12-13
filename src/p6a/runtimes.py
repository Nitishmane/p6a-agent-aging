"""Start, stop and inspect the two local serving runtimes as our own processes.

R1: `ollama serve` (0.40.5) on 127.0.0.1:11500. It forks a llama-server child per loaded
    model, so process metrics are summed over the whole tree.
R2: `mlx_lm.server` (0.32.2) on 127.0.0.1:11600.
Neither touches the shared Ollama app daemon on :11434.
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx
import psutil

from .common import MLX_REPO, MLX_REVISION, OLLAMA_MODEL, R1_URL, R2_URL, assert_loopback

OLLAMA_BIN = "/usr/local/bin/ollama"
OLLAMA_ENV = {
    "OLLAMA_HOST": "127.0.0.1:11500",
    "OLLAMA_KEEP_ALIVE": "-1",        # never unload on idle; unloading would mask aging
    "OLLAMA_NUM_PARALLEL": "4",
    "OLLAMA_CONTEXT_LENGTH": "8192",
    "OLLAMA_MAX_LOADED_MODELS": "2",  # chat model + embedder for the agents
}
MLX_ARGS = ["--host", "127.0.0.1", "--port", "11600", "--max-tokens", "512"]


def mlx_snapshot() -> str:
    from huggingface_hub import snapshot_download
    return snapshot_download(MLX_REPO, revision=MLX_REVISION, local_files_only=True)


class Runtime:
    name: str
    url: str
    model: str
    # extra request fields that disable Qwen3 thinking. Ollama's /v1 ignores the /no_think
    # soft switch (smoke B think check), so R1 needs an explicit field; set from that check.
    extra_body: dict = {}

    def __init__(self, log_path: Path):
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        assert_loopback(self.url)

    # lifecycle -----------------------------------------------------------
    def cmd(self) -> tuple[list[str], dict]:
        raise NotImplementedError

    def start(self, timeout_s: float = 300) -> float:
        """Start and block until the model answers one request. Returns seconds to ready."""
        t0 = time.monotonic()
        cmd, env = self.cmd()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(self.log_path, "a")
        self.proc = subprocess.Popen(cmd, env={**os.environ, **env}, stdout=logf, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.wait_ready(timeout_s)
        return time.monotonic() - t0

    def wait_ready(self, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        last = None
        while time.monotonic() < deadline:
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(f"{self.name} exited with {self.proc.returncode}; see {self.log_path}")
            try:
                r = httpx.post(f"{self.url}/v1/chat/completions", timeout=120, json={
                    "model": self.model, "max_tokens": 4, "temperature": 0,
                    "messages": [{"role": "user", "content": "ping /no_think"}]})
                if r.status_code == 200:
                    return
                last = r.text[:200]
            except httpx.HTTPError as e:
                last = repr(e)
            time.sleep(1)
        raise TimeoutError(f"{self.name} not ready after {timeout_s}s: {last}")

    def stop(self, timeout_s: float = 30) -> None:
        if not self.proc:
            return
        procs = self.tree()
        for p in procs:
            try:
                p.terminate()
            except psutil.NoSuchProcess:
                pass
        _, alive = psutil.wait_procs(procs, timeout=timeout_s)
        for p in alive:
            p.kill()
        self.proc = None

    def restart(self) -> float:
        self.stop()
        return self.start()

    # inspection ----------------------------------------------------------
    def tree(self) -> list[psutil.Process]:
        if not self.proc:
            return []
        try:
            root = psutil.Process(self.proc.pid)
            return [root] + root.children(recursive=True)
        except psutil.NoSuchProcess:
            return []

    def runtime_stats(self) -> dict:
        return {}

    def flush_cache(self) -> dict:
        raise NotImplementedError


class Ollama(Runtime):
    name = "R1-ollama"
    url = R1_URL
    model = OLLAMA_MODEL
    extra_body = json.loads(os.environ.get("P6A_R1_EXTRA", '{"reasoning_effort": "none"}'))

    def cmd(self):
        return [OLLAMA_BIN, "serve"], OLLAMA_ENV

    def runtime_stats(self) -> dict:
        try:
            ps = httpx.get(f"{self.url}/api/ps", timeout=5).json().get("models", [])
        except (httpx.HTTPError, ValueError):
            return {"rt_ok": False}
        return {"rt_ok": True, "rt_loaded": len(ps),
                "rt_size_bytes": sum(m.get("size", 0) for m in ps),
                "rt_vram_bytes": sum(m.get("size_vram", 0) for m in ps),
                "rt_ctx": [m.get("context_length") for m in ps]}

    def flush_cache(self) -> dict:
        """Unload the model (drops KV and prompt cache), then reload with one request."""
        t0 = time.monotonic()
        httpx.post(f"{self.url}/api/generate", json={"model": self.model, "keep_alive": 0}, timeout=60)
        self.wait_ready(300)
        return {"method": "unload via keep_alive=0, then reload", "seconds": time.monotonic() - t0}


class MLX(Runtime):
    name = "R2-mlx"
    url = R2_URL
    model = "default_model"  # the server maps this to its --model argument

    def __init__(self, log_path: Path):
        self.weights = mlx_snapshot()
        super().__init__(log_path)

    def cmd(self):
        exe = str(Path(sys.executable).parent / "mlx_lm.server")
        return [exe, "--model", self.weights, "--log-level", "INFO", *MLX_ARGS], {"HF_HUB_OFFLINE": "1"}

    def runtime_stats(self) -> dict:
        """mlx-lm exposes cache size only in its INFO log ("Prompt Cache: N sequences, X GB")."""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(max(0, f.seek(0, 2) - 64_000))
                tail = f.read().decode(errors="replace")
        except OSError:
            return {"rt_ok": False}
        m = list(re.finditer(r"Prompt Cache: (\d+) sequences, ([\d.]+) GB", tail))
        if not m:
            return {"rt_ok": True}
        return {"rt_ok": True, "rt_cache_seqs": int(m[-1].group(1)),
                "rt_cache_bytes": float(m[-1].group(2)) * 1e9}

    def flush_cache(self) -> dict:
        # mlx_lm.server keeps a prompt cache but exposes no endpoint to clear it,
        # so the only flush available is a process restart.
        return {"method": "restart (no flush endpoint in mlx-lm 0.32.2)", "seconds": self.restart()}


class Stub(Ollama):
    """Harness self-test only (`make test`); never used for results."""
    name = "STUB"
    model = "stub"

    def cmd(self):
        return [sys.executable, "-m", "p6a.stub_server", "11500"], {}

    def flush_cache(self) -> dict:
        return {"method": "stub", "seconds": 0.0}


def make(name: str, log_dir: Path) -> Runtime:
    if name == "STUB":
        return Stub(log_dir / "stub.log")
    if name in ("R1", "ollama"):
        return Ollama(log_dir / "r1-ollama.log")
    if name in ("R2", "mlx"):
        return MLX(log_dir / "r2-mlx.log")
    raise ValueError(name)
