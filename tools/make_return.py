"""Collect results into p6a-v2-return.zip. Leaves out agent databases and refuses to pack a key.

  python tools/make_return.py
"""
import json
import os
import platform
import re
import shutil
import sys
import zipfile
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "p6a"
KEY_RE = re.compile(rb"sk-or-[A-Za-z0-9_-]{16,}")


def environment():
    pk = {}
    for p in ["langgraph", "langgraph-checkpoint", "langgraph-checkpoint-sqlite", "langchain-core", "mem0ai",
              "faiss-cpu", "openai", "psutil"]:
        try:
            pk[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pk[p] = None
    try:
        import psutil
        ram = psutil.virtual_memory().total
    except ImportError:
        ram = None
    import sqlite3
    return {"system": platform.system(), "release": platform.release(), "machine": platform.machine(),
            "processor": platform.processor(), "cpus": os.cpu_count(), "ram_bytes": ram,
            "python": platform.python_version(), "sqlite": sqlite3.sqlite_version, "packages": pk,
            "memory_measure": "phys_footprint" if platform.system() == "Darwin" else "rss",
            "free_disk_bytes": shutil.disk_usage(ROOT).free}


def wanted():
    yield from RES.glob("replay/*.json*")
    for pat in ("agent-*-s[1-4]", "smoke-a[12]"):
        for run in RES.glob(f"raw/{pat}"):
            yield from (p for p in run.iterdir() if p.is_file() and p.suffix in (".jsonl", ".json", ".log"))
    yield from RES.glob("tables/*-s[1-4]-checkpoint-sizes.csv")
    for p in (RES / "cost.jsonl", RES / "repeats.jsonl", ROOT.parent / "NOTES.md"):
        if p.exists():
            yield p
    yield from ROOT.glob("tools/*.py")
    yield from ROOT.glob("cases_seeds/*/manifest.json")


def main():
    if not (ROOT.parent / "NOTES.md").exists():
        sys.exit("write NOTES.md next to TASK.md first (see TASK.md step 4)")
    RES.mkdir(parents=True, exist_ok=True)
    key = os.environ.get("OPENROUTER_API_KEY", "").encode()
    files = sorted(set(wanted()))
    for p in files:
        data = p.read_bytes()
        if KEY_RE.search(data) or (key and key in data):
            sys.exit(f"refusing to pack: {p.relative_to(ROOT.parent)} looks like it holds an API key")
    out = ROOT.parent / "p6a-v2-return.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for p in files:
            z.write(p, p.relative_to(ROOT.parent))
        z.writestr("environment.json", json.dumps(environment(), indent=1))
    done = len(list(RES.glob("replay/*.summary.json")))
    runs = len(list(RES.glob("raw/agent-*-s[1-4]")))
    print(f"{out.name}: {len(files) + 1} files, {done} replay cells, {runs} repeat runs, "
          f"{out.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
