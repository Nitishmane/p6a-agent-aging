"""Paths, durable JSONL output, and the loopback guard shared by every harness module."""
import json
import os
import time
from pathlib import Path
from urllib.parse import urlparse

from .anon import redact

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results" / "p6a"
RAW = RESULTS / "raw"
CASES = ROOT / "cases"
MODELS = ROOT / "models"

SAMPLE_PERIOD_S = float(os.environ.get("P6A_SAMPLE_S", "30"))
CASE_SEED = 20261110  # case generation seed, separate from model seeds

R1_URL = "http://127.0.0.1:11500"
R2_URL = "http://127.0.0.1:11600"
AGENT_URL = "http://127.0.0.1:11700"

OLLAMA_MODEL = "qwen3:8b"
EMBED_MODEL = "nomic-embed-text:latest"
MLX_REPO = "mlx-community/Qwen3-8B-4bit"
MLX_REVISION = "545dc4251c05440727734bcd94334791f6ab0192"

NO_THINK = " /no_think"  # Qwen3 soft switch; keeps output length stable


def assert_loopback(url: str) -> str:
    host = urlparse(url).hostname
    if host not in ("127.0.0.1", "localhost"):
        raise SystemExit(f"refusing non-local endpoint {url}")
    return url


def utcnow() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class JsonlWriter:
    """Append-only JSONL, flushed and fsynced per record so a crash loses at most one line."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.f = open(path, "a", buffering=1)

    def write(self, rec: dict) -> None:
        self.f.write(redact(json.dumps(rec, default=str)) + "\n")  # anonymity rule
        self.f.flush()
        os.fsync(self.f.fileno())

    def close(self) -> None:
        self.f.close()


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass  # torn final line after a crash
    return out
