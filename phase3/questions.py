"""MetaQA's vanilla questions, read only through `load_questions`.

Protocol: notes/protocol.md, ninth and tenth notes of 2026-11-30.
  * Files: data/metaqa/{k}-hop/vanilla/qa_{split}.txt and {k}-hop/qa_{split}_qtype.txt, each checked
    against saved/metaqa/questions.json (sha256) before it is parsed.
  * Train and dev are read freely. A test file is read only when notes/protocol.md contains a line
    `G3 test run: commit <40 hex>` naming HEAD or an ancestor of it with no file outside notes/
    changed since, and the working tree is clean (`check_test_allowed`; eleventh note); until then
    nothing here touches a test file.
  * One question per line: `text<TAB>answer|answer|...`, the topic entity in [brackets].
"""
from __future__ import annotations

import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

from phase3.metaqa import sha256_bytes

ROOT = Path(__file__).resolve().parents[1]
HOPS = ("1-hop", "2-hop", "3-hop")
SPLITS = ("train", "dev", "test")
TEST_RUN = re.compile(r"G3 test run: commit ([0-9a-f]{40})\b")


@dataclass(frozen=True)
class Question:
    text: str
    topic: str                     # the bracketed entity name
    answers: tuple[str, ...]       # gold answer names, in file order
    label: str                     # qtype label, e.g. movie_to_actor_to_movie


def _git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, capture_output=True, encoding="utf-8")
    if done.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def check_test_allowed(root: Path = ROOT) -> str:
    """The commit C named by the protocol's last `G3 test run` line, if C is HEAD or an ancestor of it,
    no file outside notes/ differs between C and HEAD, and the working tree is clean. (The line cannot
    name the commit that adds it, so HEAD is the note's commit and C the code's; eleventh note.)
    Raises PermissionError otherwise."""
    text = (root / "notes" / "protocol.md").read_text(encoding="utf-8")
    named = TEST_RUN.findall(text)
    if not named:
        raise PermissionError("no `G3 test run: commit <hash>` line in notes/protocol.md: test questions are closed")
    c = named[-1]
    if _git(root, "status", "--porcelain"):
        raise PermissionError("the working tree is not clean")
    ancestor = subprocess.run(["git", "merge-base", "--is-ancestor", c, "HEAD"], cwd=root, capture_output=True)
    if ancestor.returncode != 0:
        raise PermissionError(f"the G3 test run names {c[:7]}, which is not HEAD or an ancestor of it")
    changed = _git(root, "diff", "--name-only", c, "HEAD", "--", ".", ":(exclude)notes")
    if changed:
        raise PermissionError(f"files outside notes/ changed since {c[:7]}: {changed.splitlines()[:5]}")
    return c


def parse_questions(text: str, labels: str) -> list[Question]:
    lines = [ln for ln in text.split("\n") if ln]
    labs = [ln for ln in labels.split("\n") if ln]
    if len(lines) != len(labs):
        raise ValueError(f"{len(lines)} questions but {len(labs)} qtype labels")
    out = []
    for i, (line, lab) in enumerate(zip(lines, labs), 1):
        q, sep, ans = line.partition("\t")
        topic = re.findall(r"\[([^\]]+)\]", q)
        if not sep or len(topic) != 1 or not ans:
            raise ValueError(f"line {i}: expected one [topic] and a tab before the answers")
        out.append(Question(q, topic[0], tuple(ans.split("|")), lab))
    return out


def load_questions(hop: str, split: str, data: str | Path = ROOT / "data/metaqa",
                   record: str | Path = ROOT / "saved/metaqa/questions.json", root: Path = ROOT) -> list[Question]:
    if hop not in HOPS or split not in SPLITS:
        raise ValueError(f"unknown hop or split: {hop} {split}")
    if split == "test":
        check_test_allowed(root)
    files = json.loads(Path(record).read_text(encoding="utf-8"))["files"][f"{hop}/{split}"]
    raw = {}
    for part in ("questions", "qtype"):
        blob = (Path(data) / files[part]["file"]).read_bytes()
        if sha256_bytes(blob) != files[part]["sha256"]:
            raise ValueError(f"{files[part]['file']} does not match {record}")
        raw[part] = blob.decode("utf-8")
    return parse_questions(raw["questions"], raw["qtype"])
