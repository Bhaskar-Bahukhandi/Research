"""Write a Kaggle notebook (+ kernel-metadata.json) for the Phase 3 page retrain.

    python experiments/kaggle_retrain.py OUT_DIR SESSION BUDGET_HOURS [PREVIOUS_SLUG]
    kaggle kernels push -p OUT_DIR -t SECONDS --accelerator NvidiaTeslaT4

Protocol: notes/protocol.md, eighth note of 2026-11-30. The notebook runs
`experiments/bakeoff.py retrain` on one GPU. Its setup is the bake-off notebook's
(experiments/kaggle_bakeoff.py):
  * it runs the commit checked out here, which must be clean and pushed;
  * kb.txt is fetched from MetaQA's own Drive folder and checked against saved/metaqa/manifest.json
    before anything trains;
  * the preflight runs tests/test_phase3.py and must pass;
  * a later session continues from PREVIOUS_SLUG's output (the retrain is resumable).
"""
import json
import os
import subprocess
import sys

out, session, budget = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
prev = sys.argv[4] if len(sys.argv) > 4 else None
git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()  # noqa: E731
if git("status", "--porcelain"):
    sys.exit("working tree is dirty: commit first")
COMMIT = git("rev-parse", "--short", "HEAD")
if not git("branch", "-r", "--contains", COMMIT):
    sys.exit(f"{COMMIT} is not on any remote branch: push first")
KB_URL = ("https://drive.usercontent.google.com/download?id=0B-36Uca2AvwhMUFHeUpTRWp5eUU"
          "&resourcekey=0-rcKwcmfpRl7uH17ZXU_M5g&export=download")
cell = r'''# RTVM-100M Phase 3 page retrain, session SESSION (code at commit COMMIT). Resumable.
import glob, os, shutil, subprocess, sys, time
T0 = time.time()
BUDGET_H = BUDGETH
def sh(c):
    r = subprocess.run(c, shell=True, capture_output=True, text=True)
    print((r.stdout + r.stderr)[-3000:], flush=True)
    return r.returncode
sh("git clone -q https://github.com/Bhaskar-Bahukhandi/Research /tmp/repo && git -C /tmp/repo checkout -q COMMIT && git -C /tmp/repo log --oneline -1")
sh("pip install -q pykeen==1.11.1 2>&1 | tail -2; nvidia-smi -L")
os.makedirs("/tmp/repo/data/metaqa", exist_ok=True)
sh("curl -sSL -o /tmp/repo/data/metaqa/kb.txt 'KBURL' && sha256sum /tmp/repo/data/metaqa/kb.txt")
chk = subprocess.run([sys.executable, "-c", "from phase3.metaqa import load_data; d = load_data(); print(len(d.kb.triples))"],
                     cwd="/tmp/repo", capture_output=True, text=True)
print("data check:", (chk.stdout + chk.stderr)[-800:], flush=True)
if chk.returncode != 0:
    raise SystemExit("kb.txt does not match saved/metaqa/manifest.json; not starting")
pf = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_phase3.py"],
                    cwd="/tmp/repo", capture_output=True, text=True)
print("preflight:", (pf.stdout + pf.stderr)[-1500:], flush=True)
if pf.returncode != 0:
    raise SystemExit("preflight failed: tests/test_phase3.py; not starting")
RUNS = "/kaggle/working/runs/phase3/retrain"
prev = sorted(glob.glob("/kaggle/input/**/runs/phase3/retrain", recursive=True))
if prev:
    shutil.copytree(prev[0], RUNS, dirs_exist_ok=True)
    print("continued from", prev[0], flush=True)
os.makedirs(RUNS, exist_ok=True)
left = BUDGET_H - (time.time() - T0) / 3600
env = {**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONWARNINGS": "ignore"}
with open("/kaggle/working/retrain.log", "a") as log:
    r = subprocess.run([sys.executable, "experiments/bakeoff.py", "retrain", "--device", "cuda", "--out", RUNS,
                        "--max-hours", f"{left:.3f}"], cwd="/tmp/repo", env=env, stdout=log, stderr=subprocess.STDOUT)
print("exit", r.returncode, flush=True)
sh("grep -vE 'Warning|warn' /kaggle/working/retrain.log | tail -15")
sh(f"ls -la {RUNS}")
print(f"session wall time {(time.time() - T0) / 3600:.2f} h", flush=True)
'''
for k, v in (("SESSION", str(session)), ("COMMIT", COMMIT), ("BUDGETH", repr(budget)), ("KBURL", KB_URL)):
    cell = cell.replace(k, v)
compile(cell, "cell", "exec")
slug = f"rtvm-p3-retrain-s{session}"
nb = {"cells": [{"cell_type": "code", "execution_count": None, "id": "retrain", "metadata": {}, "outputs": [], "source": cell}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(out, exist_ok=True)
open(os.path.join(out, slug + ".ipynb"), "w").write(json.dumps(nb))
json.dump({"id": f"bhaskarbahukhandi/{slug}", "title": slug, "code_file": slug + ".ipynb", "language": "python",
           "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
           "machine_shape": "NvidiaTeslaT4", "dataset_sources": [], "competition_sources": [],
           "kernel_sources": [f"bhaskarbahukhandi/{prev}"] if prev else []},
          open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
print("wrote", slug)
