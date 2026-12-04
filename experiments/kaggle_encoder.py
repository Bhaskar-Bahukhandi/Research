"""Write a Kaggle notebook (+ kernel-metadata.json) for the Phase 3 question-encoder runs.

    python experiments/kaggle_encoder.py OUT_DIR {trials|seeds} SESSION BUDGET_HOURS
    kaggle kernels push -p OUT_DIR -t SECONDS --accelerator NvidiaTeslaT4      # SECONDS as printed

Protocol: notes/protocol.md, fifteenth note of 2026-12-01. The notebook runs `experiments/encoder.py train`
on one GPU: trials 0..3 (mode `trials`), or seeds 1 and 2 after `select` is recorded (mode `seeds`).
  * It runs the commit checked out here, which must be clean, pushed, and hold the records the mode
    needs (vocab.json; and select.json for seeds) and none of the mode's own records.
  * Sessions form one chain per mode and commit: the slug is rtvm-p3-encoder-<mode>-<commit7>-s<n>, and
    session n > 1 attaches session n-1's output (derived here, never typed). The cell writes
    commit.txt (`<commit> <session>`) before anything else and refuses to continue any output but
    session n-1's at the same commit. Commit the mode's records only after all its runs are recorded,
    from the last session's output (it carries every earlier record). If a session's output is lost,
    stop: the chain does not skip a session.
  * Only MetaQA's train and dev question files are fetched, from the Drive ids in
    saved/metaqa/questions.json, and each is checked against its sha256 there; no test file is fetched.
  * The preflight runs tests/test_encoder.py, which must pass, and checks the clone is still clean.
  * A short GPU smoke run (--limit 300, never recorded) runs twice from scratch; whether the two
    reach the same weights is reported (determinism is warn_only), not required.
  * The clone's runs/phase3/qa/encoder is a link into /kaggle/working (runs/ is ignored by git), so
    checkpoints land in the output as they are written. Each run's record is moved out of the clone as
    soon as it is written (copied to a .tmp, then renamed), so the next run starts from a clean tree;
    records go to /kaggle/working/results/phase3/qa/encoder/.
  * After commit.txt is written, a failure does not raise: it ends the session and is written to
    /kaggle/working/status.json (status complete / incomplete / failed, with the reason), so the
    output is kept either way.
"""
import json
import math
import os
import subprocess
import sys

MODES = {"trials": ["--trial 0", "--trial 1", "--trial 2", "--trial 3"], "seeds": ["--seed 1", "--seed 2"]}
NEEDS = {"trials": ["results/phase3/qa/encoder/vocab.json"],
         "seeds": ["results/phase3/qa/encoder/vocab.json", "results/phase3/qa/encoder/select.json"]}
MIN_BUDGET, MAX_BUDGET = 0.5, 11.5          # hours; Kaggle stops a GPU session at 12 h

if len(sys.argv) != 5 or sys.argv[2] not in MODES:
    sys.exit(__doc__)
try:
    out, mode, session, budget = os.path.abspath(sys.argv[1]), sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
except ValueError:
    sys.exit(__doc__)
if session < 1:
    sys.exit("SESSION starts at 1")
if not MIN_BUDGET <= budget <= MAX_BUDGET:
    sys.exit(f"BUDGET_HOURS must be between {MIN_BUDGET} and {MAX_BUDGET}")
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
os.chdir(git("rev-parse", "--show-toplevel"))
if git("status", "--porcelain"):
    sys.exit("working tree is dirty: commit first")
COMMIT = git("rev-parse", "HEAD")
if not git("branch", "-r", "--contains", COMMIT):
    sys.exit(f"{COMMIT[:7]} is not on any remote branch: push first")
for path in NEEDS[mode]:
    if not git("ls-files", path):
        sys.exit(f"{path} is not committed at {COMMIT[:7]}")
for args in MODES[mode]:
    flag, n = args.split()
    path = f"results/phase3/qa/encoder/{flag[2:]}_{n}.json"
    if git("ls-files", path):
        sys.exit(f"{path} is committed at {COMMIT[:7]}: that run is recorded already")
slug = lambda s: f"rtvm-p3-encoder-{mode}-{COMMIT[:7]}-s{s}"  # noqa: E731
prev = slug(session - 1) if session > 1 else None

cell = r'''# RTVM-100M Phase 3 question encoder: @@MODE@@, session @@SESSION@@ (code at commit @@COMMIT@@). Resumable.
import glob, hashlib, json, os, shutil, subprocess, sys, time, urllib.parse
T0 = time.time()
SESSION, COMMIT, BUDGET_H, RUNS_ARGS = @@SESSION@@, "@@COMMIT@@", @@BUDGET@@, @@RUNSARGS@@
REPO, OUT, REL = "/tmp/repo", "/kaggle/working", "phase3/qa/encoder"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": "0"}

# The chain: only session SESSION-1's output at this commit may be continued. Checked and carried before
# anything else, so every started session leaves commit.txt and the carried state in its output.
bases = sorted({os.path.dirname(os.path.realpath(p)) + "/" for p in glob.glob("/kaggle/input/**/commit.txt", recursive=True)})
if SESSION == 1 and bases:
    raise SystemExit("session 1 has a previous session's output attached; not starting")
if SESSION > 1:
    if len(bases) != 1:
        raise SystemExit(f"session {SESSION} needs session {SESSION - 1}'s output, found {len(bases)} outputs; not starting")
    made = (open(bases[0] + "commit.txt").read().split() + ["?", "?"])[:2]
    if made != [COMMIT, str(SESSION - 1)]:
        raise SystemExit(f"the attached output is session {made[1]} at {made[0][:7]}, not session {SESSION - 1} "
                         f"at {COMMIT[:7]}; not starting")
    for f in glob.glob(f"{bases[0]}results/{REL}/*.json"):
        json.load(open(f, encoding="utf-8"))                # a carried record must be whole
for part in ("results", "runs"):
    os.makedirs(f"{OUT}/{part}/{REL}", exist_ok=True)
    if bases and os.path.isdir(f"{bases[0]}{part}/{REL}"):
        shutil.copytree(f"{bases[0]}{part}/{REL}", f"{OUT}/{part}/{REL}", dirs_exist_ok=True)
open(f"{OUT}/commit.txt", "w").write(f"{COMMIT} {SESSION}\n")
if bases:
    print("carried from", bases[0], ":", sorted(os.listdir(f"{OUT}/results/{REL}")), flush=True)

class Stop(Exception):
    pass

def sh(c, timeout=None):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        print("timed out:", c.split()[0], flush=True)
        return 124
    print((r.stdout + r.stderr)[-3000:], flush=True)
    return r.returncode

def clean():
    return subprocess.run(["git", "-C", REPO, "status", "--porcelain"], capture_output=True, text=True).stdout.strip() == ""

def recorded(name):
    return os.path.exists(f"{OUT}/results/{REL}/{name}.json")

NAMES = [f"{a.split()[0][2:]}_{a.split()[1]}" for a in RUNS_ARGS]

def session_body():
    if all(recorded(n) for n in NAMES):
        return "complete", "every run of this mode is recorded already"
    if sh(f"git clone -q https://github.com/Bhaskar-Bahukhandi/Research {REPO} && git -C {REPO} checkout -q {COMMIT} "
          f"&& git -C {REPO} log --oneline -1", timeout=900):
        raise Stop("clone or checkout failed")
    sh("nvidia-smi -L; python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'",
       timeout=300)
    os.makedirs(f"{REPO}/runs/phase3/qa", exist_ok=True)
    os.symlink(f"{OUT}/runs/{REL}", f"{REPO}/runs/{REL}")  # checkpoints land in the output as they are written

    # MetaQA train and dev question files only (never test), each checked against saved/metaqa/questions.json.
    rec = json.load(open(f"{REPO}/saved/metaqa/questions.json", encoding="utf-8"))
    for key, parts in sorted(rec["files"].items()):
        if key.split("/")[1] not in ("train", "dev"):
            continue
        for part in parts.values():
            q = {"id": part["drive_id"], "export": "download", "confirm": "t"}
            if part["resourcekey"]:
                q["resourcekey"] = part["resourcekey"]
            dest = f"{REPO}/data/metaqa/{part['file']}"
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            code = subprocess.run(["curl", "-sSfL", "--retry", "3", "--connect-timeout", "30", "--max-time", "900",
                                   "-o", dest, "https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(q)]
                                  ).returncode
            if code != 0:
                raise Stop(f"download failed (curl exit {code}): {part['file']}")
            if hashlib.sha256(open(dest, "rb").read()).hexdigest() != part["sha256"]:
                raise Stop(f"{part['file']} is not the file in saved/metaqa/questions.json (sha256 differs)")
            print(part["file"], "ok", flush=True)
    chk = subprocess.run([sys.executable, "-c", "from phase3.questions import HOPS, load_questions\n"
                          "for h in HOPS:\n    print(h, *(len(load_questions(h, s)) for s in ('train', 'dev')))"],
                         cwd=REPO, capture_output=True, text=True)
    print("data check:", (chk.stdout + chk.stderr)[-800:], flush=True)
    want = "".join(f"{h} {rec['readme_counts'][h]['train']} {rec['readme_counts'][h]['dev']}\n"
                   for h in ("1-hop", "2-hop", "3-hop"))
    if chk.returncode != 0 or chk.stdout != want:
        raise Stop("the train and dev questions do not load as recorded")

    pf = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_encoder.py"],
                        cwd=REPO, capture_output=True, text=True)
    print("preflight:", (pf.stdout + pf.stderr)[-1500:], flush=True)
    if pf.returncode != 0:
        raise Stop("preflight failed: tests/test_encoder.py")
    if not clean():
        raise Stop("the clone is not clean after the preflight")

    # GPU smoke run, twice from scratch: never recorded (--limit), reported only.
    os.makedirs(f"{OUT}/smoke", exist_ok=True)
    smoke = []
    for k in ("a", "b"):
        for f in glob.glob(f"{REPO}/runs/{REL}/trial_3_limit300.*"):
            os.remove(f)
        with open(f"{OUT}/smoke/{k}.log", "w") as log:
            r = subprocess.run([sys.executable, "experiments/encoder.py", "train", "--trial", "3", "--limit", "300",
                                "--device", "cuda"], cwd=REPO, env=ENV, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            sh(f"tail -30 {OUT}/smoke/{k}.log")
            raise Stop("the GPU smoke run failed")
        shutil.copy(f"{REPO}/runs/{REL}/trial_3_limit300.json", f"{OUT}/smoke/{k}.json")
        smoke.append(json.load(open(f"{OUT}/smoke/{k}.json", encoding="utf-8")))
    for f in glob.glob(f"{REPO}/runs/{REL}/trial_3_limit300.*"):
        os.remove(f)
    drop = lambda h: [{k: v for k, v in e.items() if k != "seconds"} for e in h]
    same = dict(weights=smoke[0]["weights"]["sha256"] == smoke[1]["weights"]["sha256"],
                history=drop(smoke[0]["history"]) == drop(smoke[1]["history"]),
                epochs=smoke[0]["epochs_run"], device=smoke[0]["devices"])
    json.dump(same, open(f"{OUT}/smoke/determinism.json", "w"), indent=1)
    print("smoke determinism:", same, flush=True)
    sh(f"grep -ih 'deterministic' {OUT}/smoke/a.log | sort | uniq -c | head -10")
    if not clean():
        raise Stop("the clone is not clean after the smoke run")

    for args, name in zip(RUNS_ARGS, NAMES):
        if recorded(name):
            print(name, "is recorded already (earlier session)", flush=True)
            continue
        left = BUDGET_H - (time.time() - T0) / 3600 - 0.25      # keep a quarter hour for the last epoch and saving
        if left <= 0.1:
            return "incomplete", f"out of session time before {name}"
        flag, n = args.split()
        with open(f"{OUT}/{name}.log", "a") as log:
            r = subprocess.run([sys.executable, "experiments/encoder.py", "train", flag, n, "--device", "cuda",
                                "--max-hours", f"{left:.3f}"], cwd=REPO, env=ENV, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            sh(f"tail -8 {OUT}/{name}.log")
            raise Stop(f"{name} exited {r.returncode}; see {name}.log")
        sh(f"grep -E 'epoch|resumed|wrote|recorded' {OUT}/{name}.log | tail -25")
        src, dst = f"{REPO}/results/{REL}/{name}.json", f"{OUT}/results/{REL}/{name}.json"
        if not os.path.exists(src):
            return "incomplete", f"{name} stopped at the deadline; the next session resumes it"
        shutil.copy(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)                       # whole or absent in the output
        os.remove(src)                                      # the next run needs a clean tree
        print(name, "recorded", flush=True)
        if not clean():
            raise Stop(f"the clone is not clean after {name}")
    return "complete", "every run of this mode is recorded"

try:
    status, reason = session_body()
except Stop as e:
    status, reason = "failed", str(e)
json.dump(dict(status=status, reason=reason, session=SESSION, commit=COMMIT,
               recorded=[n for n in NAMES if recorded(n)], hours=round((time.time() - T0) / 3600, 2)),
          open(f"{OUT}/status.json", "w"), indent=1)
sh(f"ls -la {OUT}/results/{REL} {OUT}/runs/{REL}")
print(f"STATUS {status}: {reason}; session wall time {(time.time() - T0) / 3600:.2f} h", flush=True)
'''
for k, v in (("@@RUNSARGS@@", repr(MODES[mode])), ("@@SESSION@@", str(session)), ("@@COMMIT@@", COMMIT),
             ("@@BUDGET@@", repr(budget)), ("@@MODE@@", mode)):
    cell = cell.replace(k, v)
assert "@@" not in cell
compile(cell, "cell", "exec")
nb = {"cells": [{"cell_type": "code", "execution_count": None, "id": "encoder", "metadata": {}, "outputs": [],
                 "source": cell}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(out, exist_ok=True)
open(os.path.join(out, slug(session) + ".ipynb"), "w").write(json.dumps(nb))
json.dump({"id": f"bhaskarbahukhandi/{slug(session)}", "title": slug(session), "code_file": slug(session) + ".ipynb",
           "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
           "enable_internet": True, "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
           "kernel_sources": [f"bhaskarbahukhandi/{prev}"] if prev else []},
          open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
print("wrote", slug(session), f"(push with -t {math.ceil((budget + 0.5) * 3600)})")
