"""Write-time redaction (paper-lab anonymity rule, 2026-11-12).

redact(text): the workspace path becomes "$WS/", the home directory becomes "~", and every term in
paper-lab-shared/private/anon-terms.txt becomes "[REDACTED]" (case-insensitive, fixed string).
Terms are loaded at runtime and never copied into this repo or printed.
redact_file / redact_tree rewrite finished files in place (never a file still being written).
"""
import os
import re
from functools import lru_cache
from pathlib import Path

_HERE = Path(__file__).resolve()
WORKSPACE = _HERE.parents[4]  # .../<workspace>/06-.../p6a/src/p6a/anon.py
TERMS_FILE = WORKSPACE / "paper-lab-shared" / "private" / "anon-terms.txt"
TEXT_SUFFIXES = {".jsonl", ".json", ".log", ".out", ".txt", ".md", ".csv", ".tex"}


@lru_cache(maxsize=1)
def _pattern():
    terms = []
    if TERMS_FILE.exists():
        for line in TERMS_FILE.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                terms.append(line)
    if not terms:
        return None
    return re.compile("|".join(re.escape(t) for t in sorted(terms, key=len, reverse=True)), re.IGNORECASE)


def redact(text: str) -> str:
    text = text.replace(str(WORKSPACE) + "/", "$WS/").replace(str(WORKSPACE), "$WS")
    text = text.replace(str(Path.home()), "~")
    pat = _pattern()
    return pat.sub("[REDACTED]", text) if pat else text


def redact_file(path: Path) -> int:
    """Redact one finished text file in place; returns the number of changed characters' spans (0 = untouched)."""
    try:
        old = path.read_text(errors="strict")
    except (UnicodeDecodeError, OSError):
        return 0
    new = redact(old)
    if new == old:
        return 0
    tmp = path.with_name(path.name + ".anon-tmp")
    tmp.write_text(new)
    os.replace(tmp, path)
    return 1


def redact_tree(root: Path, skip: tuple[Path, ...] = ()) -> tuple[int, int]:
    """Redact all text files under root, except paths under any of `skip`. Returns (files scanned, files changed)."""
    scanned = changed = 0
    skip = tuple(p.resolve() for p in skip)
    for p in Path(root).rglob("*"):
        if not p.is_file() or p.suffix not in TEXT_SUFFIXES or ".venv" in p.parts:
            continue
        rp = p.resolve()
        if any(str(rp).startswith(str(s)) for s in skip):
            continue
        scanned += 1
        changed += redact_file(p)
    return scanned, changed


if __name__ == "__main__":
    import sys
    s, c = redact_tree(Path(sys.argv[1]), tuple(Path(x) for x in sys.argv[2:]))
    print(f"anon: scanned {s} text files, redacted {c}")
