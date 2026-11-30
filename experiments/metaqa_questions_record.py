"""Fetch MetaQA's vanilla question files and record them: saved/metaqa/questions.json.

    python experiments/metaqa_questions_record.py --fetch    # download the 18 files into data/metaqa/
    python experiments/metaqa_questions_record.py            # write the record, refuses to overwrite
    python experiments/metaqa_questions_record.py --check    # compare the local files with the committed record

Protocol: notes/protocol.md, ninth note of 2026-11-30 (MetaQA vanilla text, 1/2/3-hop, official
train/dev/test; NTM and audio not used). Files keep MetaQA's own layout under data/metaqa/:
`{k}-hop/vanilla/qa_{split}.txt` and `{k}-hop/qa_{split}_qtype.txt`.

Test files are touched only for their size, sha256 and line count. Building the record fails unless
every question file has the line count MetaQA's README gives and its qtype file has one line per
question.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from phase3.metaqa import sha256_bytes  # noqa: E402

HOPS = ("1-hop", "2-hop", "3-hop")
QSPLITS = ("train", "dev", "test")
FOLDER = "0B-36Uca2AvwhTWVFSUZqRXVtbUE"
SOURCE = ("MetaQA (Zhang et al., AAAI 2018): vanilla question files and qtype files from the Google Drive "
          f"folder {FOLDER} linked by github.com/yuyuz/MetaQA; Creative Commons licence per its README")
# Question counts from github.com/yuyuz/MetaQA's README.
README_COUNTS = {"1-hop": {"train": 96106, "dev": 9992, "test": 9947},
                 "2-hop": {"train": 118980, "dev": 14872, "test": 14872},
                 "3-hop": {"train": 114196, "dev": 14274, "test": 14274}}
# Drive file id and resource key of each file, read from the folder listing on 2026-11-30.
DRIVE = {
    "1-hop/qa_dev_qtype.txt": ("0B-36Uca2AvwhNl81b2NRTm1ucEk", "0-s-6BLlZsOCNsl_zY3K13og"),
    "1-hop/qa_test_qtype.txt": ("0B-36Uca2AvwhUFV3eHg5aFZFVkE", "0-Km5aOGQKjnSUYb2VBbxHtA"),
    "1-hop/qa_train_qtype.txt": ("0B-36Uca2AvwhTHE4OWdacDRERDQ", "0-0rIrges_FOwYU2XdSoGIAg"),
    "1-hop/vanilla/qa_dev.txt": ("0B-36Uca2AvwhQVY5VUpVWUxHZk0", "0-siZTBj5tI36u_BeXFjWRKw"),
    "1-hop/vanilla/qa_test.txt": ("0B-36Uca2Avwhcy1BRXpQeWdva1k", "0-SlLgDe-MNTAaSJ8wFaobuw"),
    "1-hop/vanilla/qa_train.txt": ("0B-36Uca2AvwhOGpCMW1LTHlnRkk", "0-0LDRS0LWE819p4LNiD-5SQ"),
    "2-hop/qa_dev_qtype.txt": ("0B-36Uca2AvwhT05YRHAyRlVzNzA", "0-FVMCVg3xOLSw_Tn-XkAIGg"),
    "2-hop/qa_test_qtype.txt": ("0B-36Uca2AvwhYjdZN3FDMjdtOU0", "0-6L5rcC2QLAFmNy8dO2i-qw"),
    "2-hop/qa_train_qtype.txt": ("0B-36Uca2AvwhOEZkaFlRSnhUWEk", "0-4jz4vv_-9O1pzO7t15D2hw"),
    "2-hop/vanilla/qa_dev.txt": ("198vo68K9ebXCSQYdI02GnNo9JV8yfKb_", None),
    "2-hop/vanilla/qa_test.txt": ("1pFZJRANkIfKkOXHTvaDybSuPpRa3R8T3", None),
    "2-hop/vanilla/qa_train.txt": ("13FReSrWs0cu61X6p6xiRUgnYBZfTfz7r", None),
    "3-hop/qa_dev_qtype.txt": ("0B-36Uca2AvwhdUdFUmpLZU1jT2s", "0-ux3o8xuJq4dJ8wsyHaU6jA"),
    "3-hop/qa_test_qtype.txt": ("0B-36Uca2AvwhQlFyalVsY1hIazA", "0-rdqPb29x14ILNirriLTL-w"),
    "3-hop/qa_train_qtype.txt": ("0B-36Uca2Avwhc0V3aGxqdGtoV2s", "0-KU5Mg8MS7JUBCAnS3pR_5A"),
    "3-hop/vanilla/qa_dev.txt": ("0B-36Uca2AvwhUmtGNlNIRUtqUzQ", "0-zbqsm1nB1t-WK-_poO_rDA"),
    "3-hop/vanilla/qa_test.txt": ("0B-36Uca2AvwhMWwyUVh1X0tJSGc", "0-SFbJg0j0NaoYpxZhf3HLkQ"),
    "3-hop/vanilla/qa_train.txt": ("0B-36Uca2AvwhUVczS0JlMFR2bGc", "0-FN_mqjActOcUICShs1_pyQ"),
}
CODE_PATHS = ["experiments/metaqa_questions_record.py"]


def question_file(hop: str, split: str) -> str:
    return f"{hop}/vanilla/qa_{split}.txt"


def qtype_file(hop: str, split: str) -> str:
    return f"{hop}/qa_{split}_qtype.txt"


def download_url(rel: str) -> str:
    fid, key = DRIVE[rel]
    q = {"id": fid, "export": "download", "confirm": "t"}
    if key:
        q["resourcekey"] = key
    return "https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(q)


def fetch(data: Path) -> None:
    """Download every file; refuses an HTML page (Drive's error or warning page) in place of a file."""
    for rel in sorted(DRIVE):
        req = urllib.request.Request(download_url(rel), headers={"User-Agent": "curl/8.0"})
        blob = urllib.request.urlopen(req).read()
        if blob[:200].lstrip().lower().startswith((b"<!doctype", b"<html")):
            sys.exit(f"{rel}: Drive returned an HTML page, not the file")
        path = data / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(blob)
        print(f"{rel:32s} {len(blob):>11,d} bytes")


def file_entry(data: Path, rel: str) -> dict:
    """Size, sha256 and line count only: nothing else of the file is looked at."""
    blob = (data / rel).read_bytes()
    return dict(file=rel, bytes=len(blob), sha256=sha256_bytes(blob), lines=blob.count(b"\n") + (not blob.endswith(b"\n")),
                drive_id=DRIVE[rel][0], resourcekey=DRIVE[rel][1])


def build_files(data: Path, readme_counts: dict = README_COUNTS) -> dict:
    files = {}
    for hop in HOPS:
        for split in QSPLITS:
            q, t = file_entry(data, question_file(hop, split)), file_entry(data, qtype_file(hop, split))
            want = readme_counts[hop][split]
            if q["lines"] != want:
                raise ValueError(f"{q['file']}: {q['lines']} questions, README says {want}")
            if t["lines"] != q["lines"]:
                raise ValueError(f"{t['file']}: {t['lines']} lines for {q['lines']} questions")
            files[f"{hop}/{split}"] = dict(questions=q, qtype=t)
    return files


def git(*args: str) -> str:
    done = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True)
    if done.returncode != 0:
        sys.exit(f"git {' '.join(args)} failed: {done.stderr.strip()}")
    return done.stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=str(ROOT / "data/metaqa"))
    ap.add_argument("--out", default=str(ROOT / "saved/metaqa/questions.json"))
    ap.add_argument("--fetch", action="store_true", help="download the files into --data")
    ap.add_argument("--check", action="store_true", help="compare the local files with the committed record")
    args = ap.parse_args()
    data, out = Path(args.data), Path(args.out)
    if args.fetch:
        fetch(data)
        return
    files = build_files(data)
    if args.check:
        same = json.loads(out.read_text(encoding="utf-8"))["files"] == files
        print("check:", "PASS" if same else "FAIL")
        sys.exit(0 if same else 1)
    if git("status", "--porcelain", "--", *CODE_PATHS):
        sys.exit("this script has uncommitted changes: commit first")
    if out.exists():
        sys.exit(f"{out} exists: the record is written once")
    record = dict(source=SOURCE, rules="notes/protocol.md, ninth note of 2026-11-30", readme_counts=README_COUNTS,
                  files=files, code=dict(commit=git("rev-parse", "HEAD")), created=time.strftime("%Y-%m-%d %H:%M:%S"))
    out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    for key, f in files.items():
        print(f"{key:12s} {f['questions']['lines']:>8,d} questions")


if __name__ == "__main__":
    main()
