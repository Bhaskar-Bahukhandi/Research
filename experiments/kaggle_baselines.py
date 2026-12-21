"""Write a Kaggle notebook (+ kernel-metadata.json) for baselines A and B (Phase 3 Week 10).

    python experiments/kaggle_baselines.py OUT_DIR {check|contexts}
    python experiments/kaggle_baselines.py OUT_DIR {trials|seeds} SESSION BUDGET_HOURS CONTEXTS_SLUG
    kaggle kernels push -p OUT_DIR -t SECONDS [--accelerator NvidiaTeslaT4]     # as printed

Protocol: notes/protocol.md, fifteenth note of 2026-12-01. Every session runs the commit checked out here,
which must be clean and pushed.
  * `check` (one T4, well under an hour) runs before `contexts` at the same commit: the preflight with its
    CUDA cases, an A smoke run (no contexts needed), and a probe of B on random tokens at micro-batch 32 x
    2,080 tokens (forward, backward and an AdamW step, with dropout 0.1) giving the peak GPU memory and the
    time per micro-batch. B's contexts are keyed to the code in experiments/baselines.py CONTEXT_CODE (all of
    phase3/), so a fix that only a GPU reveals is found before the contexts are built. Output: status.json.
  * `contexts` (CPU only, no GPU quota) builds B's contexts from encoder seeds 0, 1 and 2 with
    `experiments/baselines.py contexts`, plus a --limit 50 set for the GPU smoke runs. It needs the private
    dataset INPUTS (the recorded page store's manifest.json and arrays, and the encoder weights trial_2.pt,
    seed_1.pt, seed_2.pt); phase3.artifacts checks every file against the committed records. Its output
    holds contexts.txt (`<commit> contexts`) and runs/phase3/qa/baselines/contexts/.
  * `trials` (A and B trials 0..3) and `seeds` (A and B seeds 1 and 2, after both select.json are
    committed) run on both GPUs of a T4 x2 session. Sessions form one chain per mode and commit: the slug
    is rtvm-p3-baselines-<mode>-<commit7>-s<n>; every session attaches CONTEXTS_SLUG's output, and session
    n > 1 also attaches session n-1's. The cell writes commit.txt (`<commit> <session>`) first and refuses
    to continue any output but session n-1's at the same commit. Commit a mode's records only after its
    chain has recorded every run, from the last session's output.
  * Only MetaQA's train and dev question files and kb.txt are fetched, each checked against the committed
    sha256 (saved/metaqa); no test file is fetched.
  * The preflight runs tests/test_baselines.py (its CUDA cases too in GPU sessions) and must pass. Session 1
    of a GPU chain then runs A and B smoke runs on GPU 0 (--limit 50 --max-epochs 1, never recorded; B's
    contexts still reach 2,048 tokens) and reports their time and peak GPU memory in smoke/.
  * Each GPU has its own clone; both claim jobs from one list (an O_EXCL file each), unfinished runs first.
    runs/phase3/qa/baselines/{A,B} in each clone link into /kaggle/working, so checkpoints land in the
    output as they are written; contexts link to the attached contexts output. A run's record is moved out
    of its clone as soon as it is written (copied to a .tmp, then renamed), so the next run starts from a
    clean tree; records go to /kaggle/working/results/phase3/qa/baselines/{A,B}/.
  * A worker starts or continues a run only with at least MIN_START hours left; a run stops before an
    epoch it predicts would pass the session's deadline (phase3.baselines.train_run).
  * After commit.txt (or contexts.txt) is written, a failure does not raise: it ends the session and is
    written to /kaggle/working/status.json, so the output is kept either way. A train process that exits
    non-zero makes the session "failed"; status.json lists every process with its job and exit code. A run
    stopped by the deadline exits 0 and is continued by the next session.
  * The generator refuses a CONTEXTS_SLUG whose commit's context-building code (experiments/baselines.py
    CONTEXT_CODE) differs from HEAD's, since load_contexts would refuse those contexts on Kaggle.
"""
import ast
import json
import math
import os
import re
import subprocess
import sys

OWNER = "bhaskarbahukhandi"
INPUTS = f"{OWNER}/rtvm-p3-baseline-inputs"
REPO_URL = "https://github.com/Bhaskar-Bahukhandi/Research"
KB_URL = ("https://drive.usercontent.google.com/download?id=0B-36Uca2AvwhMUFHeUpTRWp5eUU"
          "&resourcekey=0-rcKwcmfpRl7uH17ZXU_M5g&export=download")
JOBS = {"trials": [["B", "--trial", "0"], ["A", "--trial", "0"], ["A", "--trial", "1"], ["A", "--trial", "2"],
                   ["A", "--trial", "3"], ["B", "--trial", "1"], ["B", "--trial", "2"], ["B", "--trial", "3"]],
        "seeds": [["B", "--seed", "1"], ["B", "--seed", "2"], ["A", "--seed", "1"], ["A", "--seed", "2"]]}
NEEDS = {"check": [], "contexts": [],
         "trials": ["results/phase3/qa/baselines/tokenizer.json", "results/phase3/qa/baselines/tokenizer_record.json"],
         "seeds": ["results/phase3/qa/baselines/tokenizer.json", "results/phase3/qa/baselines/tokenizer_record.json",
                   "results/phase3/qa/baselines/A/select.json", "results/phase3/qa/baselines/B/select.json"]}
MIN_START = {"A": 0.25, "B": 1.5}           # hours a worker needs left to start or continue a run
MIN_BUDGET, MAX_BUDGET = 1.0, 11.0          # hours; the session timeout adds MARGIN, and Kaggle stops at 12 h
MARGIN = 1.0

usage = __doc__.split("\n\n")[1]
if len(sys.argv) < 3 or sys.argv[2] not in ("check", "contexts", "trials", "seeds"):
    sys.exit(usage)
out, mode = os.path.abspath(sys.argv[1]), sys.argv[2]
if mode in ("check", "contexts"):
    if len(sys.argv) != 3:
        sys.exit(usage)
    session, budget, contexts_slug = 1, 0.0, None
else:
    if len(sys.argv) != 6:
        sys.exit(usage)
    try:
        session, budget = int(sys.argv[3]), float(sys.argv[4])
    except ValueError:
        sys.exit(usage)
    contexts_slug = sys.argv[5].split("/")[-1]
    if not re.fullmatch(r"rtvm-p3-baselines-contexts-[0-9a-f]{7}", contexts_slug):
        sys.exit("CONTEXTS_SLUG must be rtvm-p3-baselines-contexts-<commit7>, the contexts session's slug")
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
for system, flag, n in JOBS.get(mode, []):
    path = f"results/phase3/qa/baselines/{system}/{flag[2:]}_{n}.json"
    if git("ls-files", path):
        sys.exit(f"{path} is committed at {COMMIT[:7]}: that run is recorded already")
if contexts_slug:
    # The contexts must still be accepted at HEAD: load_contexts refuses them if the code that builds them
    # (experiments/baselines.py CONTEXT_CODE, read here so the two lists cannot drift) changed since.
    try:
        built = git("rev-parse", "--verify", "--quiet", contexts_slug[-7:] + "^{commit}")
    except subprocess.CalledProcessError:
        sys.exit(f"{contexts_slug[-7:]} is not a commit in this clone")
    tree = ast.parse(open("experiments/baselines.py", encoding="utf-8").read())
    context_code = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                        and any(getattr(t, "id", None) == "CONTEXT_CODE" for t in n.targets))
    if not git("branch", "-r", "--contains", built):
        sys.exit(f"the contexts' commit {built[:7]} is not on any remote branch: the Kaggle clone cannot compare it "
                 "with HEAD")
    changed = git("diff", "--name-only", built, "HEAD", "--", *context_code).split()
    if changed:
        sys.exit(f"the contexts were built at {built[:7]}; the code that builds them changed since "
                 f"({', '.join(changed)}): run a new contexts session at HEAD")
if mode in ("check", "contexts"):
    slug = lambda s: f"rtvm-p3-baselines-{mode}-{COMMIT[:7]}"  # noqa: E731
else:
    slug = lambda s: f"rtvm-p3-baselines-{mode}-{COMMIT[:7]}-s{s}"  # noqa: E731
prev = slug(session - 1) if mode in ("trials", "seeds") and session > 1 else None

COMMON = r'''import glob, hashlib, json, os, shutil, subprocess, sys, time, urllib.parse
T0 = time.time()
COMMIT, REPO_URL, KB_URL = "@@COMMIT@@", "@@REPOURL@@", "@@KBURL@@"
OUT = "/kaggle/working"
REL = "phase3/qa/baselines"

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

def clean(repo):
    return subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True).stdout.strip() == ""

def fetch(url, dest, sha=None):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    code = subprocess.run(["curl", "-sSfL", "--retry", "3", "--connect-timeout", "30", "--max-time", "900",
                           "-o", dest, url]).returncode
    if code != 0:
        raise Stop(f"download failed (curl exit {code}): {os.path.basename(dest)}")
    if sha is not None and hashlib.sha256(open(dest, "rb").read()).hexdigest() != sha:
        raise Stop(f"{os.path.basename(dest)} is not the recorded file (sha256 differs)")

def setup(repo):
    """Clone at COMMIT, install the pinned extras, fetch and check train/dev questions and kb.txt."""
    if sh(f"git clone -q {REPO_URL} {repo} && git -C {repo} checkout -q {COMMIT} && git -C {repo} log --oneline -1",
          timeout=900):
        raise Stop("clone or checkout failed")
    pins = [l.split("#")[0].strip() for l in open(f"{repo}/requirements.txt") if l.startswith(("tokenizers==", "faiss-cpu=="))]
    if len(pins) != 2 or sh(f"pip install -q {' '.join(pins)} > /tmp/pip.log 2>&1; rc=$?; tail -3 /tmp/pip.log; "
                            "exit $rc", timeout=900):
        raise Stop(f"could not install {pins}")
    got = subprocess.run([sys.executable, "-c", "import tokenizers, faiss; print(f'tokenizers=={tokenizers.__version__}', "
                          "f'faiss-cpu=={faiss.__version__}')"], capture_output=True, text=True)
    print("installed:", (got.stdout + got.stderr)[-1500:], flush=True)
    if got.returncode != 0 or sorted(got.stdout.split()) != sorted(pins):
        raise Stop(f"the installed versions {got.stdout.split()} are not the pins {pins}")
    rec = json.load(open(f"{repo}/saved/metaqa/questions.json", encoding="utf-8"))
    for key, parts in sorted(rec["files"].items()):
        if key.split("/")[1] not in ("train", "dev"):
            continue                                   # never a test file
        for part in parts.values():
            q = {"id": part["drive_id"], "export": "download", "confirm": "t"}
            if part["resourcekey"]:
                q["resourcekey"] = part["resourcekey"]
            fetch("https://drive.usercontent.google.com/download?" + urllib.parse.urlencode(q),
                  f"{repo}/data/metaqa/{part['file']}", part["sha256"])
    fetch(KB_URL, f"{repo}/data/metaqa/kb.txt")
    chk = subprocess.run([sys.executable, "-c",
                          "from phase3.questions import HOPS, load_questions\n"
                          "from phase3.metaqa import load_data\n"
                          "load_data()\n"
                          "for h in HOPS:\n    print(h, *(len(load_questions(h, s)) for s in ('train', 'dev')))"],
                         cwd=repo, capture_output=True, text=True)
    print("data check:", (chk.stdout + chk.stderr)[-800:], flush=True)
    want = "".join(f"{h} {rec['readme_counts'][h]['train']} {rec['readme_counts'][h]['dev']}\n"
                   for h in ("1-hop", "2-hop", "3-hop"))
    if chk.returncode != 0 or chk.stdout != want:
        raise Stop("kb.txt or the train and dev questions do not load as recorded")
    sh("python -c 'import torch, tokenizers, faiss; print(torch.__version__, torch.version.cuda, "
       "torch.cuda.is_available(), tokenizers.__version__, faiss.__version__)'", timeout=300)

def link(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)

def smoke(repo, systems):
    """Each system for one epoch on --limit 50 (never recorded); time and peak GPU memory, then removed."""
    rep = {}
    for system in systems:
        with open(f"{OUT}/smoke.log", "a") as log:
            t = time.time()
            r = subprocess.run([sys.executable, "experiments/baselines.py", "train", "--system", system, "--trial", "3",
                                "--limit", "50", "--max-epochs", "1", "--device", "cuda"], cwd=repo,
                               env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, stdout=log, stderr=subprocess.STDOUT)
        if r.returncode != 0:
            sh(f"tail -30 {OUT}/smoke.log")
            raise Stop(f"the GPU smoke run of {system} failed")
        files = glob.glob(f"{OUT}/runs/{REL}/{system}/trial_3_limit50_epochs1.*")
        res = json.load(open(f"{OUT}/runs/{REL}/{system}/trial_3_limit50_epochs1.json", encoding="utf-8"))
        rep[system] = dict(seconds=round(time.time() - t, 1), epoch_seconds=res["history"][0]["seconds"],
                           peak_gpu_memory_gib=res["sessions"][-1].get("peak_gpu_memory_gib"),
                           devices=res["devices"], parameters=res["parameters"])
        os.makedirs(f"{OUT}/smoke", exist_ok=True)
        shutil.copy(f"{OUT}/runs/{REL}/{system}/trial_3_limit50_epochs1.json", f"{OUT}/smoke/{system}.json")
        for f in files:
            os.remove(f)
    json.dump(rep, open(f"{OUT}/smoke/summary.json", "w"), indent=1)
    print("smoke:", rep, flush=True)
    if not clean(repo):
        raise Stop("the clone is not clean after the smoke runs")

def preflight(repo, extra=""):
    pf = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_baselines.py", *extra.split()],
                        cwd=repo, capture_output=True, text=True)
    print("preflight:", (pf.stdout + pf.stderr)[-1500:], flush=True)
    if pf.returncode != 0:
        raise Stop("preflight failed: tests/test_baselines.py")
    if not clean(repo):
        raise Stop("the clone is not clean after the preflight")
'''

CHECK_CELL = r'''# RTVM-100M Phase 3 baselines A and B: GPU check before the contexts (code at commit @@COMMIT@@). One T4.
@@COMMON@@
REPO = "/tmp/repo"
PROBE = r"""
import json, time, torch
from phase3 import baselines as B
from phase3.encoder import set_tf32
dev = torch.device("cuda")
torch.manual_seed(0)
torch.use_deterministic_algorithms(True, warn_only=True)            # as train_run
set_tf32(True)
V, L = 8192 + 26, B.CONTEXT + 32                                     # the real vocabulary; prompt and target
model = B.DecoderLM(V, 0.1).to(dev).train()
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=B.BETAS, weight_decay=B.WEIGHT_DECAY)
ids = torch.randint(0, V, (B.MICRO_B, L), device=dev)
mask = torch.zeros(B.MICRO_B, L, dtype=torch.bool, device=dev)
mask[:, -33:-1] = True                                               # 32 target tokens per row
times = []
for _ in range(6):
    torch.cuda.synchronize(); t = time.time()
    B.summed_loss(model, ids, mask).backward()
    opt.step(); opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(); times.append(time.time() - t)
print(json.dumps(dict(rows=B.MICRO_B, length=L, device=torch.cuda.get_device_name(dev), torch=torch.__version__,
                      peak_gpu_memory_gib=round(torch.cuda.max_memory_allocated(dev) / 2 ** 30, 2),
                      seconds_per_micro_batch=sorted(times[1:])[2], seconds_first=round(times[0], 2))))
"""
if glob.glob("/kaggle/input/**/commit.txt", recursive=True) or glob.glob("/kaggle/input/**/contexts.txt", recursive=True):
    raise SystemExit("an earlier output is attached; the check starts from nothing; not starting")
REPORT = {}

def body():
    setup(REPO)
    sh("nvidia-smi -L", timeout=120)
    for system in ("A", "B"):
        os.makedirs(f"{OUT}/runs/{REL}/{system}", exist_ok=True)
        link(f"{OUT}/runs/{REL}/{system}", f"{REPO}/runs/{REL}/{system}")
    preflight(REPO)                                     # CUDA cases included: a GPU is visible
    REPORT["preflight"] = "passed"
    smoke(REPO, ("A",))
    REPORT["smoke_A"] = json.load(open(f"{OUT}/smoke/summary.json"))["A"]
    pr = subprocess.run([sys.executable, "-c", PROBE], cwd=REPO, capture_output=True, text=True,
                        env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})
    print("probe:", (pr.stdout + pr.stderr)[-3000:], flush=True)
    if pr.returncode != 0:
        raise Stop("the probe of B at micro-batch 32 x 2,080 tokens failed (see the cell output)")
    REPORT["probe_B"] = json.loads(pr.stdout.strip().splitlines()[-1])
    if not clean(REPO):
        raise Stop("the clone is not clean after the check")
    return "complete", "preflight with CUDA cases, A smoke run and B probe passed"

try:
    status, reason = body()
except Stop as e:
    status, reason = "failed", str(e)
json.dump(dict(status=status, reason=reason, commit=COMMIT, mode="check", report=REPORT,
               hours=round((time.time() - T0) / 3600, 2)), open(f"{OUT}/status.json", "w"), indent=1)
print(f"STATUS {status}: {reason}; {json.dumps(REPORT)}; session wall time {(time.time() - T0) / 3600:.2f} h", flush=True)
'''

CONTEXTS_CELL = r'''# RTVM-100M Phase 3 baseline B: contexts from encoder seeds 0, 1, 2 (code at commit @@COMMIT@@). CPU only.
@@COMMON@@
REPO = "/tmp/repo"
if glob.glob("/kaggle/input/**/commit.txt", recursive=True) or glob.glob("/kaggle/input/**/contexts.txt", recursive=True):
    raise SystemExit("an earlier output is attached; the contexts session starts from nothing; not starting")
os.makedirs(f"{OUT}/runs/{REL}/contexts", exist_ok=True)
open(f"{OUT}/contexts.txt", "w").write(f"{COMMIT} contexts\n")
DONE = []

def body():
    setup(REPO)
    stores = sorted({os.path.dirname(os.path.realpath(p)) for p in glob.glob("/kaggle/input/**/manifest.json", recursive=True)
                     if os.path.exists(os.path.join(os.path.dirname(p), "states.npy"))})
    if len(stores) != 1:
        raise Stop(f"expected one page store among the inputs, found {len(stores)}")
    link(stores[0], f"{REPO}/runs/phase3/pages")
    runs = subprocess.run([sys.executable, "-c", "from phase3 import artifacts as a; print(*(a.encoder_run(s) for s in a.SEEDS))"],
                          cwd=REPO, capture_output=True, text=True).stdout.split()
    if len(runs) != 3:
        raise Stop(f"could not name the encoder runs of seeds 0, 1, 2: {runs}")
    for run in runs:
        found = sorted({os.path.realpath(p) for p in glob.glob(f"/kaggle/input/**/{run}.pt", recursive=True)})
        if len(found) != 1:
            raise Stop(f"expected one {run}.pt among the inputs, found {len(found)}")
        link(found[0], f"{REPO}/runs/phase3/qa/encoder/{run}.pt")
    link(f"{OUT}/runs/{REL}/contexts", f"{REPO}/runs/{REL}/contexts")
    preflight(REPO)
    for args in ("--seed 0", "--seed 1", "--seed 2", "--seed 0 --limit 50"):
        with open(f"{OUT}/contexts.log", "a") as log:
            log.write(f"=== {time.strftime('%H:%M:%S')} contexts {args}\n"); log.flush()
            r = subprocess.run([sys.executable, "experiments/baselines.py", "contexts", *args.split()], cwd=REPO,
                               stdout=log, stderr=subprocess.STDOUT)
        sh(f"tail -6 {OUT}/contexts.log")
        if r.returncode != 0:
            raise Stop(f"contexts {args} exited {r.returncode}; see contexts.log")
        if not clean(REPO):
            raise Stop(f"the clone is not clean after contexts {args}")
        DONE.append(args)
    return "complete", "contexts for encoder seeds 0, 1, 2 and the --limit 50 smoke set"

try:
    status, reason = body()
except Stop as e:
    status, reason = "failed", str(e)
json.dump(dict(status=status, reason=reason, commit=COMMIT, done=DONE, hours=round((time.time() - T0) / 3600, 2)),
          open(f"{OUT}/status.json", "w"), indent=1)
sh(f"ls -la {OUT}/runs/{REL}/contexts")
print(f"STATUS {status}: {reason}; session wall time {(time.time() - T0) / 3600:.2f} h", flush=True)
'''

GPU_CELL = r'''# RTVM-100M Phase 3 baselines A and B: @@MODE@@, session @@SESSION@@ (code at commit @@COMMIT@@). Resumable.
@@COMMON@@
SESSION, BUDGET_H, MODE, JOBS, MIN_START = @@SESSION@@, @@BUDGET@@, "@@MODE@@", @@JOBS@@, @@MINSTART@@
T_END = T0 + BUDGET_H * 3600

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
    for f in glob.glob(f"{bases[0]}results/{REL}/*/*.json"):
        json.load(open(f, encoding="utf-8"))                # a carried record must be whole
ctx = sorted({os.path.dirname(os.path.realpath(p)) for p in glob.glob("/kaggle/input/**/contexts.txt", recursive=True)})
if len(ctx) != 1:
    raise SystemExit(f"expected one attached contexts output, found {len(ctx)}; not starting")
CTX = f"{ctx[0]}/runs/{REL}/contexts"
for system in ("A", "B"):
    for part in ("results", "runs"):
        os.makedirs(f"{OUT}/{part}/{REL}/{system}", exist_ok=True)
        if bases and os.path.isdir(f"{bases[0]}{part}/{REL}/{system}"):
            shutil.copytree(f"{bases[0]}{part}/{REL}/{system}", f"{OUT}/{part}/{REL}/{system}", dirs_exist_ok=True)
open(f"{OUT}/commit.txt", "w").write(f"{COMMIT} {SESSION}\n")
if bases:
    print("carried from", bases[0], ":", sorted(glob.glob(f"{OUT}/results/{REL}/*/*.json")), flush=True)
print("contexts from", ctx[0], "built at", open(f"{ctx[0]}/contexts.txt").read().strip(), flush=True)

def name(j):
    return f"{j[1][2:]}_{j[2]}"

def recorded(j):
    return os.path.exists(f"{OUT}/results/{REL}/{j[0]}/{name(j)}.json")

WORKER = r"""
import json, os, shutil, subprocess, sys, time
gpu, repo, t_end, jobs, min_start = sys.argv[1], sys.argv[2], float(sys.argv[3]), json.loads(sys.argv[4]), json.loads(sys.argv[5])
OUT, REL, CLAIMS = "/kaggle/working", "phase3/qa/baselines", "/tmp/claims"
env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu}
log = open(f"{OUT}/gpu{gpu}.log", "a")
def name(j):
    return f"{j[1][2:]}_{j[2]}"
def recorded(j):
    return os.path.exists(f"{OUT}/results/{REL}/{j[0]}/{name(j)}.json")
def claim(j):
    try:
        os.close(os.open(f"{CLAIMS}/{j[0]}_{name(j)}", os.O_CREAT | os.O_EXCL)); return True
    except FileExistsError:
        return False
def clean():
    return subprocess.run(["git", "-C", repo, "status", "--porcelain"], capture_output=True, text=True).stdout.strip() == ""
while True:
    left = (t_end - time.time()) / 3600
    job = next((j for j in jobs if not recorded(j) and left >= min_start[j[0]] and claim(j)), None)
    if job is None:
        break
    c = ["experiments/baselines.py", "train", "--system", job[0], job[1], job[2], "--device", "cuda",
         "--max-hours", f"{left:.3f}"]
    log.write(f"=== {time.strftime('%H:%M:%S')} gpu {gpu}: {' '.join(c)}\n"); log.flush()
    r = subprocess.run([sys.executable, *c], cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT)
    log.write(f"=== {time.strftime('%H:%M:%S')} exit {r.returncode}\n"); log.flush()
    with open(f"{OUT}/gpu{gpu}.jsonl", "a") as f:
        f.write(json.dumps(dict(gpu=int(gpu), job=f"{job[0]} {name(job)}", returncode=r.returncode)) + "\n")
    src = f"{repo}/results/{REL}/{job[0]}/{name(job)}.json"
    if os.path.exists(src):
        dst = f"{OUT}/results/{REL}/{job[0]}/{name(job)}.json"
        shutil.copy(src, dst + ".tmp")
        os.replace(dst + ".tmp", dst)                   # whole or absent in the output
        os.remove(src)                                  # the next run needs a clean tree
        log.write(f"=== {job[0]} {name(job)} recorded\n"); log.flush()
    if not clean():
        log.write("=== the clone is not clean: this worker stops\n"); log.flush()
        break
"""

RAN = []                                                # one entry per train process: its job and exit code

def session_body():
    if all(recorded(j) for j in JOBS):
        return "complete", "every run of this mode is recorded already"
    repos = ["/tmp/repo0", "/tmp/repo1"]
    setup(repos[0])
    sh("nvidia-smi -L", timeout=120)
    if sh(f"git clone -q {repos[0]} {repos[1]} && git -C {repos[1]} checkout -q {COMMIT}", timeout=600):
        raise Stop("second clone failed")
    shutil.copytree(f"{repos[0]}/data/metaqa", f"{repos[1]}/data/metaqa", dirs_exist_ok=True)
    for repo in repos:
        for system in ("A", "B"):
            link(f"{OUT}/runs/{REL}/{system}", f"{repo}/runs/{REL}/{system}")
        link(CTX, f"{repo}/runs/{REL}/contexts")
    preflight(repos[0])                                 # CUDA cases included: a GPU is visible
    if SESSION == 1:
        smoke(repos[0], ("A", "B"))
    jobs = sorted(JOBS, key=lambda j: not os.path.exists(f"{OUT}/runs/{REL}/{j[0]}/{name(j)}.ckpt"))  # partial runs first
    open("/tmp/worker.py", "w").write(WORKER)
    os.makedirs("/tmp/claims", exist_ok=True)
    procs = [subprocess.Popen([sys.executable, "/tmp/worker.py", str(g), repos[g], str(T_END), json.dumps(jobs),
                               json.dumps(MIN_START)]) for g in (0, 1)]
    for p in procs:
        p.wait()
    sh(f"grep -hE '^===|epoch [0-9]+:|resumed|Error|Traceback' {OUT}/gpu*.log | tail -80")
    RAN.extend(json.loads(l) for g in (0, 1) if os.path.exists(f"{OUT}/gpu{g}.jsonl") for l in open(f"{OUT}/gpu{g}.jsonl"))
    bad = [f"{r['job']} exited {r['returncode']} (gpu{r['gpu']}.log)" for r in RAN if r["returncode"] != 0]
    bad += [f"worker {g} exited {p.returncode}" for g, p in enumerate(procs) if p.returncode != 0]
    if bad:
        return "failed", "; ".join(bad)
    if all(recorded(j) for j in JOBS):
        return "complete", "every run of this mode is recorded"
    return "incomplete", "the next session continues the unrecorded runs"

try:
    status, reason = session_body()
except Stop as e:
    status, reason = "failed", str(e)
state = {}
for j in JOBS:
    state[f"{j[0]} {name(j)}"] = ("recorded" if recorded(j) else
                                  "partial" if os.path.exists(f"{OUT}/runs/{REL}/{j[0]}/{name(j)}.ckpt") else "not started")
json.dump(dict(status=status, reason=reason, session=SESSION, commit=COMMIT, mode=MODE, runs=state, processes=RAN,
               hours=round((time.time() - T0) / 3600, 2)), open(f"{OUT}/status.json", "w"), indent=1)
sh(f"ls -la {OUT}/results/{REL}/* {OUT}/runs/{REL}/*")
print(f"STATUS {status}: {reason}; session wall time {(time.time() - T0) / 3600:.2f} h", flush=True)
'''

cell = {"check": CHECK_CELL, "contexts": CONTEXTS_CELL}.get(mode, GPU_CELL)
cell = cell.replace("@@COMMON@@", COMMON)
for k, v in (("@@COMMIT@@", COMMIT), ("@@REPOURL@@", REPO_URL), ("@@KBURL@@", KB_URL), ("@@SESSION@@", str(session)),
             ("@@BUDGET@@", repr(budget)), ("@@MODE@@", mode), ("@@JOBS@@", json.dumps(JOBS.get(mode, []))),
             ("@@MINSTART@@", json.dumps(MIN_START))):
    cell = cell.replace(k, v)
assert "@@" not in cell
compile(cell, "cell", "exec")
if mode in ("trials", "seeds"):
    compile(cell.split('WORKER = r"""', 1)[1].split('"""', 1)[0], "worker", "exec")
nb = {"cells": [{"cell_type": "code", "execution_count": None, "id": "baselines", "metadata": {}, "outputs": [],
                 "source": cell}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
os.makedirs(out, exist_ok=True)
open(os.path.join(out, slug(session) + ".ipynb"), "w").write(json.dumps(nb))
gpu = mode != "contexts"
sources = ([f"{OWNER}/{contexts_slug}"] if contexts_slug else []) + ([f"{OWNER}/{prev}"] if prev else [])
meta = {"id": f"{OWNER}/{slug(session)}", "title": slug(session), "code_file": slug(session) + ".ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": gpu,
        "enable_internet": True, "dataset_sources": [] if gpu else [INPUTS], "competition_sources": [],
        "kernel_sources": sources}
if gpu:
    meta["machine_shape"] = "NvidiaTeslaT4"
json.dump(meta, open(os.path.join(out, "kernel-metadata.json"), "w"), indent=1)
seconds = {"check": 2 * 3600, "contexts": 6 * 3600}.get(mode) or math.ceil((budget + MARGIN) * 3600)
print("wrote", slug(session), f"(push with -t {seconds}{' --accelerator NvidiaTeslaT4' if gpu else ''})")
