"""Record helpers shared by the Phase 3 scripts written from the fifteenth note on.

The conventions are the thirteenth note's (notes/protocol.md, 2026-11-30): records are written once,
with LF line endings, only from a full, clean run at HEAD; dry runs (--limit or --allow-dirty) get
their own file names; links between text records hash the text with CRLF read as LF.
(`experiments/pages.py` keeps its own copies of these helpers, from before this module existed.)
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def git(*args: str, root: Path = ROOT) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def code_state(allow_dirty: bool, root: Path = ROOT) -> dict:
    """HEAD and whether the tree is dirty (untracked files count). A dirty tree is refused unless
    `allow_dirty`, which only dry runs may set."""
    dirty = bool(git("status", "--porcelain", root=root))
    if dirty and not allow_dirty:
        raise SystemExit("uncommitted changes: commit first (or --allow-dirty for a dry run)")
    return dict(commit=git("rev-parse", "HEAD", root=root), dirty=dirty, allow_dirty=allow_dirty)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def text_sha256(path: str | Path) -> str:
    """sha256 of a text file with CRLF read as LF: the same on a Windows (autocrlf) or an LF checkout."""
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def write_json(path: str | Path, obj) -> None:
    """LF line endings on every platform, so the file's bytes equal the committed blob's."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1) + "\n", encoding="utf-8", newline="\n")


def write_once(path: str | Path, obj) -> None:
    if Path(path).exists():
        raise SystemExit(f"{path} exists: it is written once")
    write_json(path, obj)


def run_name(name: str, limit: int, allow_dirty: bool) -> str:
    """Dry runs (--limit or --allow-dirty) never share a name with a full clean run."""
    return f"{name}{'_limit' + str(limit) if limit else ''}{'_dry' if allow_dirty else ''}"


def check_recordable(code: dict, limit: int, head: str) -> None:
    """Refuse to turn a run into a record unless it is a full, clean run at `head` (HEAD re-read at the
    end of the run, so a commit made during the run is caught)."""
    if limit:
        raise ValueError("the run used --limit")
    if code.get("allow_dirty") or code.get("dirty"):
        raise ValueError("the run was a dry run (--allow-dirty or a dirty tree)")
    if code.get("commit") != head:
        raise ValueError(f"the run was made at {str(code.get('commit'))[:7]}, HEAD is {head[:7]}")
