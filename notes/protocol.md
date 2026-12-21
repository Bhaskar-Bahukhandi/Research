# Experiment protocol (pre-registration)

**Commit this file by Fri Nov 20, 2026, before any G2 result exists. After that, thresholds change only with a dated note explaining why, and the original value stays visible.**

Committed on: 2026-11-06. The frozen version is the commit tagged `prereg-g2` (a file cannot contain its own commit hash, so the tag names it).

## General rules

- Every reported number is the mean ± std over **3 seeds** (0, 1, 2) unless the row says otherwise.
- Hyperparameters are chosen on **validation** splits only. Test splits are run once per final configuration.
- Every comparison holds **parameter count and hardware** fixed (proposal Section 6).
- Indexing time and query time are reported separately.
- A failed gate is reported, not re-run with a moved threshold.

## Gates

| Gate | Date | Measured by | Pass if | Status |
| --- | --- | --- | --- | --- |
| G1 | 2026-12-05 | `pytest -m "week3 or week4"` and `experiments/phase1_sanity.py --full` | All week 3/4 tests pass; max holonomy score on consistent graphs < 1e-4; every cycle through a corrupted edge > 1e-2; log-log time slope < 1.3; single corruption localised in ≥ 16/20 graphs | |
| G2 (H2) | 2027-01-02 | Phase 2 scripts, committed before the test split is first used (see Timing below) | One primary test, defined in full in the G2 section below: on the FB15k-237 test split, adding the holonomy feature to RotatE + structure raises grouped AUC; the 95% relation-cluster bootstrap CI of the seed-averaged gain has lower bound ≥ 0.005, and the gain is positive in each of the 3 seeds. | **Fail, no added information** (decided 2026-11-21): Δ̄ −0.00003, 95% CI −0.00013 to +0.00005. See the note of 2026-11-22. |
| G3 (H1) | 2027-01-30 | Phase 3 scripts | Page recall@k ≥ FAISS recall@k (k = ____ → **10**); MetaQA Hits@1 within ____ → **2.0** points of baseline B; each condition on every hop count (blanks fixed in the note of 2026-11-30, ninth) | |
| G4 (H3–H4) | 2027-02-27 | Phase 4 scripts | Unsupported-claim rate below max-softmax abstention at coverage ____ → **75%** of all test questions (fixed in the note of 2026-12-06, seventeenth), decided as in the note of 2026-12-08 (nineteenth): in every seed at least 75% of test questions carry a claim, the two-way bootstrap CIs of the seed-mean differences from max-softmax and from random rotations both lie below 0, both differences are below 0 in every seed, and both seed-mean point estimates are at most −1 point; parser edge F1 ≥ ____ → **0.97** (nineteenth note) | |
| G5 (H5) | 2027-03-20 | Phase 5 scripts | Verified pass rate above generate-then-verify at equal compute, by ≥ ____ points | |

The blanks are yours to decide **before** the relevant experiment. Choose them from what would convince a skeptical reviewer, not from what you expect to get.

## Dated changes

Each change keeps the original value visible.

- **2026-11-06, G1 slope threshold 1.2 → 1.3.** Changed during scaffolding, after the reference implementation (written with Claude) measured a slope of 1.13, and before my own implementation was run. Reason: cache effects at small sizes push measured slopes above 1 even for a linear-time method.
- **2026-11-06, G1 is not pre-registered in the strict sense.** The G1 thresholds were written in the scaffold, but they were first committed (commit `f4c4c09`) together with my already-working implementation, and G1 was measured the same day. G1 is recorded here for completeness. This file pre-registers G2 onwards.
- **2026-11-06, H2 sharpened.** Proposal Section 2 states H2 as "the cycle holonomy defect separates true from false facts better than existing rotation-based scores", falsified by "AUC no better than RotatE, and no gain when the two scores are combined". That allows two routes to success. Here it becomes one primary test of added information, and graph structure joins the baseline, because the structure checks below showed shortcuts that would otherwise be credited to holonomy. The proposal text will be updated to match.
- **2026-11-06 (after tag `prereg-g2`, before any use of a test split), baseline reproduction may use the test split.** For the plan's baseline reproduction (Dec 7–9), RotatE and QuatE may be trained at their published hyperparameters, and their filtered test MRR and Hits@1/10 computed, solely to check the implementation against published figures. These runs are separate from G2:
  - their numbers are not G2 features;
  - they do not influence any G2 configuration, search range or threshold;
  - no holonomy-model score, negative set or path feature is evaluated on a test split before the G2 timing condition below is met.

  The published-hyperparameter models are larger than the G2 parameter budget, so their MRR is not comparable with the budget-matched G2 models.
- **2026-11-06 (after tag `prereg-g2`, before any tuning), parameter budget fixed at 2.0M; dense rotations become an ablation.** On FB15k-237 the holonomy model's trainable parameters are:
  - 1.92M with rank-1 Cayley rotations;
  - 1.98M with rank 2;
  - 2.10M with rank 4;
  - 3.80M with dense rotations (`experiments/time_budget.py`).

  The plan's rank sweep included "dense", so the budget-matched baseline sizes would change from trial to trial. Changes:
  - **Budget:** fixed at **2.0M ± 5%** (1.90M–2.10M) for every model;
  - **G2 tuning:** sweeps rank r ∈ {1, 2, 4} only;
  - **Baselines:** RotatE (complex dimension 68) and QuatE (dimension 34) are sized once to this budget;
  - **Dense rotations:** run only as secondary ablation S10. It is outside the budget and reported as such, and cannot affect the gate.
- **2026-11-07 (before any G2 code, config or tuning), training cycles, precision and hardware.** Fixed for compute reasons, from the A100 timings in `experiments/time_budget.py`; no G2 model has been trained. Changes:
  - **Training cycles:** the holonomy model's cycle term uses **8 cycles per training triple per epoch**, one corrupted cycle per true one, sampled from that triple's paths with its own edge excluded. This value is fixed, not tuned. (The timing script's default of 32 was a benchmark setting, never a protocol value.)
  - **Precision:** training may use TF32 matrix multiplication where the GPU supports it. Every early-stopping evaluation, feature, combiner fit and test evaluation uses strict FP32 (`torch.backends.cuda.matmul.allow_tf32 = False`). Each run logs its precision.
  - **Hardware:** "parameter count and hardware" fixed (General rules, and Seeds and hardware below) becomes parameter count, training data, tuning budget and evaluation precision fixed. Reason: the available Colab compute covers the holonomy model on an A100 but not all three models, so RotatE and QuatE may train on a different GPU. The tuning budget is counted in trials, not hours, so hardware changes speed but not the search. Each run logs its GPU.
  - **Meaning of "touched" in the Timing rule:** building the saved negatives and paths reads the test triples (their entities, and the known-true set used for filtering), as the structure checks of 2026-11-06 did. "Touched" means computing any model score or metric on a test triple, or summarising saved test features by label. Generating and saving test negatives, paths and path counts is allowed before the timing condition, provided they are not summarised by label until it is met.
- **2026-11-08 (before any G2 code, config or tuning), which RotatE.** "RotatE … via PyKEEN" (Models below) did not say which RotatE. The baseline reproduction (`notes/baseline_reproduction.md`, implementation check under the 2026-11-06 note) found that PyKEEN 1.11.1's stock RotatE is much weaker than the published model (filtered test MRR 0.311 against 0.338 on FB15k-237, and 0.217 against 0.476 on WN18RR), while a PyKEEN model with the official code's definition reproduces it (0.329; and 0.507, about 0.473 on the full published test set). A weak baseline would let holonomy be credited for RotatE's handicap. Changes:
  - **Model:** the G2 RotatE is the official-code definition, `PhaseRotatEInteraction` in `experiments/reproduce_rotate.py`, trained in PyKEEN. The score is γ − Σ|h∘r − t| (L1 over complex moduli). Relations are phases θ = p·π/ρ with ρ = (γ+2)/d. Entity and relation parameters are initialised uniformly in ±ρ, and relations are not renormalised.
  - **Training negatives:** filtered against the training triples, as in the official code. This is a RotatE-only choice and favours the baseline, which is the conservative direction for H2.
  - **Unchanged:** complex dimension 68. The FB15k-237 parameter count is 1,988,796, inside the 2.0M ± 5% budget; stock RotatE at dimension 68 has 2,004,912. The loss (self-adversarial NSSA, margin γ, temperature α) and the shared V₁ evaluation, early-stopping and 1,000-epoch rules are also unchanged. Search ranges go in `configs/g2_rotate.yaml`.
  - **Not carried over:** the official schedule divides the learning rate by 10 at half the training steps. G2 trains every model to early stopping with one shared set of rules, so there is no step decay. The reproduction did not isolate this decay's effect. Adding a schedule needs its own dated note before any G2 config is written.
  - **QuatE:** before QuatE is used in S5 or S6, it gets the same check against its official code. The check could change which QuatE is used. QuatE is not part of the gate.
  - The reproduction runs used published model sizes (dimensions 1000 and 500) with test-split metrics, one seed each. No G2 configuration, search range or threshold is taken from their numbers. They decide only which model definition counts as "RotatE".
- **2026-11-08 (before any negatives or paths were generated), triples with h = t, and how saved paths are committed.** These fill two gaps the protocol did not cover. The evidence is counts only: no model, label summary or feature was computed. Changes:
  - **Triples with h = t:** a simple path from h to t is undefined when h = t. Such triples get no paths and n₁ = n₂ = n₃ = 0, so they are uncovered. The "covered" flag tells the combiners, as for any other uncovered triple.
    - This applies to positives and negatives alike, including a negative whose replacement equals the other entity.
    - Counts: FB15k-237 has 1,625 training, 90 validation and 91 test triples with h = t; WN18RR has 7, 2 and 0.
    - Self-loop training facts are never part of a path, since a simple path cannot use them.
  - **Committing saved data:** the Timing rule requires "the saved negatives and paths" to be committed before the test split is touched. For FB15k-237 validation and test, the path arrays are about 160 MB, above GitHub's 100 MB file limit.
    - **Negatives:** committed to the repository as files.
    - **Paths and path counts:** committed as a manifest giving each file's SHA-256 hash, shape and the commit of the code that generated it, together with the generation script. The files themselves are kept on Google Drive.
    - **Before the first test evaluation:** the files are regenerated from the committed script and must reproduce the committed hashes. `rtvm.g2data.check_no_leakage` must pass on every path file.
    - The Timing rule's "committed" means this manifest for paths.
  - **Random streams (clarifying "seed 0"):** negatives for positive i, and paths for triple i, each use their own generator, `numpy.random.default_rng([0, i])`, with i the triple's position in its split's array. Results are then reproducible and independent of batching.
- **2026-11-10 (before any G2 tuning, config freeze or data build), the holonomy model's tuning and early-stopping metric; random streams for negatives' paths.** Approved by me on 10 Nov 2026; implemented as `rtvm.g2eval.stratified_cycle_auc`.
  - **Evidence.** It comes from a synthetic graph only (`experiments/g2_synthetic_check.py`, a 10 × 10 torus with planted relation compositions); no real dataset was used.
    - The protocol's V₁ metric for the holonomy model is grouped AUC of the triple holonomy score. An **untrained** model scores 0.980 on it.
    - Comparing only cycles of the same length, the untrained model scores 0.67.
    - With the protocol's early stopping, the kept weights came from epoch 10 and scored 0.81 on same-length cycles. Training for 200 epochs reached 1.00.
    - **Why:** with near-identity rotations, a cycle's defect grows with its length, and true triples have more short paths. The triple score averages cycles of mixed lengths, so the metric mostly rewards the path-length mix, which B₀'s length-share features already capture.
    - **Consequence:** this cannot produce a false pass, but it can fail G2 through an early-stopped model, and tuning would select hyperparameters on the shortcut.
  - **Change: a new metric for the holonomy model only.** It replaces "the grouped AUC of its own triple score on V₁" (Models, Tuning budget) for the holonomy model. The new metric is the **length-and-relation-stratified cycle AUC on V₁**:
    - Take the saved cycles of covered V₁ positives and of their covered negatives.
    - Within each stratum (path length L ∈ {1, 2, 3}, relation r), compute the AUC of positive-cycle defects against negative-cycle defects. A lower defect counts as more plausible, and ties count ½.
    - Average the strata, weighted by each stratum's number of positive cycles. Strata with no negative cycle are skipped.
    - Stratifying by relation keeps relation-specific defect levels from counting as information.
  - **Unchanged:**
    - the evaluation schedule (every 10 epochs, stop after 5 evaluations without improvement, at most 1,000 epochs), strict FP32 evaluation, V₁ only, and 20 trials;
    - RotatE's and QuatE's metric (grouped AUC of `score_hrt`);
    - the gate: features, combiners, the holonomy feature (still the triple holonomy score) and the decision rule.

    Every run also logs the old triple-level grouped AUC, for transparency.
  - **What the new metric still contains:** cancelling relation words (for example a path containing r followed by r reversed, or reversed then forward) give small defects even before training. That is part of why the untrained model scores 0.67 rather than 0.5 on same-length cycles. This structural signal is the same for every configuration, so it does not bias the choice between configurations.
  - **Random streams, clarified:** "i the triple's position in its split's array" means the following.
    - For training triples and for positives, i is the row of the training, validation or test array.
    - For negatives, the (m, 10, 3) array is flattened row-major, so negative j of positive i uses stream i · 10 + j. This is what `experiments/g2_build_data.py` does.
- **2026-11-10 (before any G2 tuning trial), WN18RR model sizes; configs committed.** Approved by me on 10 Nov 2026. The note of 2026-11-06 fixed the budget on FB15k-237 only ("2.0M ± 5%", with RotatE dimension 68 and QuatE dimension 34). WN18RR has 40,559 entities, so every model is larger there. Evidence: parameter counts only, from `rtvm.utils.count_parameters`; no model was trained.
  - **Holonomy model on WN18RR:** 5,194,368 (rank 1), 5,197,184 (rank 2), 5,202,816 (rank 4).
  - **At the FB15k-237 dimensions** RotatE has 5,516,772 and QuatE 5,517,520 parameters on WN18RR, about +6%: outside ±5%.
  - **Change:** on WN18RR the budget is **5.2M ± 5%** (4.94M–5.46M), and the dimensions are **RotatE 64** (5,192,256) and **QuatE 32** (5,192,960), the closest match to the holonomy model. They are set by the budget and not tuned, as on FB15k-237. FB15k-237 is unchanged. WN18RR is secondary (S1) and not part of the gate.
  - **Configs:** `configs/g2_holonomy.yaml`, `configs/g2_rotate.yaml` and `configs/g2_quate.yaml` are committed together with this note, before any trial, and are run by `experiments/g2_search.py`, which records each config's SHA-256 and refuses to continue a search if the file changes. Design choices recorded in the holonomy config: corrupted cycles close the true path with a different relation (uniform r′ ≠ r, rejected while (h, r′, t) is a training fact); the single-fact term is self-adversarial NSSA at weight 1, with α₁ and α₂ searched over [0.01, 10].
  - **QuatE stays provisional:** its config uses PyKEEN's QuatE until the official-code check of the 2026-11-08 note. No QuatE trial runs before that check; if the check changes the model, the config changes with a dated note first.
- **2026-11-10 (after the configs were committed, before any trial finished), RotatE's training-negative filter is exact.** The note of 2026-11-08 says RotatE's training negatives are "filtered against the training triples, as in the official code". It did not say how. PyKEEN filters with an approximate Bloom filter by default, and `configs/g2_rotate.yaml` (`filtered_negatives: true`) inherited that.
  - **Evidence:** speed and filter agreement only. No V₁ metric was compared between filters, and no test split was used.
    - **Speed:** a training-throughput profile on a Kaggle T4 (FB15k-237, trial 0's hyperparameters, notebook `rtvm-g2-rotate-profile`) measured 27.6 s per epoch with the Bloom filter and 13.4 s without filtering. The Bloom filter's hashing runs on the CPU for every batch. At that speed the RotatE search would need about 80 GPU-hours.
    - **Agreement:** on one FB15k-237 batch of 262,144 candidate negatives, the Bloom filter caught all 2,980 true training triples, but also dropped 269 valid negatives (about 0.1%). An exact filter, `rtvm.baselines.ExactFilterer` (sorted training-triple keys and a binary search), gives the same answer as PyKEEN's exact `PythonSetFilterer` (tested in `tests/test_g2search.py`).
    - **Speed of the exact filter** (notebook `rtvm-g2-rotate-profile2`, FB15k-237 on a T4): 21.2 s per epoch with the search on the CPU, and 15.2 s with the search on the training GPU, which is what `rtvm.baselines.train` uses. With two runs at once on the two T4s: 16.5 s per epoch each, and WN18RR 5.4 s.
  - **Change:** RotatE's filtered training negatives use `ExactFilterer`. As before, a filtered negative is dropped, not redrawn (a PyKEEN difference from the official code, recorded in `experiments/reproduce_rotate.py`). The official code also filters exactly, so this follows the 2026-11-08 note more closely. Configs, ranges and every other rule are unchanged. QuatE's negatives are not filtered, so it is unaffected.
  - **The timing run is discarded.** RotatE trial 0 was started on Kaggle on 10 Nov 2026 (notebook `rtvm-g2-rotate-timing`, commit `47b3271`) with the Bloom filter, and stopped by its time limit after 40 epochs on FB15k-237 and 120 on WN18RR. Its checkpoints are not resumed: the RotatE search starts again from trial 0 with the exact filter, in a fresh output folder. Its V₁ values were logged but are not used for anything.
- **2026-11-15 (before any holonomy-model training, before the test freeze), the gate's unnamed outcome, its implementation choices, and what the null holonomy controls for.** Approved by me on 15 Nov 2026. The gate scripts were committed as `953308e` (`rtvm/g2gate.py`, `experiments/g2_gate.py`).
  - **Evidence used:** code review and a negative control only.
    - No holonomy model has been trained, and no test split has been touched.
    - The negative control fitted B₀ and B₁ on one half of V₂ and evaluated them on the other half. RotatE seeds 0–2 were used, and Gaussian noise replaced the holonomy feature. It gave Δ̄ = −0.0002, 95% CI −0.0006 to +0.0002, "fail, no added information", as expected.
    - B₀'s grouped AUC on that V₂ half was 0.881–0.884. This is a V₂ number about the baseline only. It is recorded here because it was seen, and it changes nothing below.
  - **Change 1: the outcome the Decision rule does not name.** The rule lists pass, negligible, fail (no added information) and fail (holonomy hurts). It does not name the case where the CI's lower bound is ≥ 0.005 but Δ_s ≤ 0 in at least one seed.
    - This case is **not a pass**: pass requires both conditions.
    - It is reported as its own outcome, **"not pass: not positive in every seed"**, and counts as a failed gate.
    - The other four outcomes are unchanged. "The CI contains 0" includes a bound exactly at 0.
  - **Change 2: implementation choices the protocol left open.** They are fixed as in `rtvm/g2gate.py`, whose module docstring is the full list. The main ones:
    - **Features:**
      - The length shares are 0 for uncovered triples.
      - The null rotations are drawn for relation r = 0, 1, …, R − 1 in order from one generator seeded with 0, as `random_rotation(2, 64)`, in FP32.
      - Holonomy scores, null and learned, are computed once per distinct pair (path steps, closing relation) and copied to every cycle with that pair. This is the protocol's mean over cycles; only the arithmetic is shared.
    - **Combiners:**
      - Standardisation uses the mean and population standard deviation of all V₂ rows, positives and negatives pooled. A constant column keeps scale 1.
      - The logistic regression uses no class weights and lbfgs (tol 1e-6, at most 10,000 iterations). A fit that does not converge is an error.
      - Test rows are ranked by the log-odds.
    - **Bootstrap:**
      - The clusters are the relations that occur among the test positives.
      - All 10,000 resamples are drawn at once with `default_rng(0).integers(0, G, size=(10000, G))`.
      - A cluster drawn twice counts twice.
      - The CI uses `numpy.percentile` (linear) at 2.5 and 97.5.
    - **Timing rule, made mechanical.** The test split is read only when all of these hold:
      - the tree is clean;
      - this file contains a single line "G2 test freeze: commit <40-hex hash>";
      - nothing in `rtvm/`, `configs/`, `saved/g2/` or the G2 scripts has changed since that commit;
      - the manifest equals the committed one.

      In addition:
      - Every feature file records the code that made it, and features made by any other code are refused. V₂ features are therefore recomputed after the freeze.
      - Every model run must carry the committed config's hash, and seeds 1 and 2 must use the best trial's values.
      - `gate.json` is written once.
  - **Change 3, a clarification with no change to the features: what the null holonomy controls for.**
    - **Expected size:** a Haar-random rotation H in SO(64) has E‖H − I‖²_F = 2 · 64 per block. With two blocks, almost every null cycle therefore has a defect near √256 = 16.
    - **The exception:** a cycle has defect 0 when the path's relation word, closed by r backwards, reduces to the empty word. Examples:
      - a parallel training fact with the same relation r;
      - a step along s followed by a step back along another s fact, in a path that then follows r.
    - **What the feature measures:** the null holonomy therefore mostly measures the share of a triple's sampled cycles that close trivially, together with coverage. It does **not** reproduce the path-length effect described in the 2026-11-10 note, which arises for near-identity rotations. In B₀ that effect is absorbed by the path counts and the length shares, not by the null holonomy.
    - **Unchanged:** the feature stays as specified. This is recorded so that the paper describes it correctly.
  - **Unchanged:** the features, combiners, grouped AUC, statistic, bootstrap size and seed, threshold 0.005, and the four named outcomes.
- **2026-11-16 (before any QuatE trial), which QuatE, and how it trains.** Approved by me on 16 Nov 2026. This is the decision the 2026-11-08 note deferred ("before QuatE is used in S5 or S6, it gets the same check against its official code"). QuatE is secondary (S5, S6) and is not part of the gate.
  - **Evidence:** the official-code check in `notes/quate_check.md`, and an implementation check under the 2026-11-06 note.
    - **Code comparison** with github.com/cheungdaven/QuatE `77cdd49f2bc2` (QuatE¹). PyKEEN 1.11.1's QuatE has the official score, but differs in regularisation and initialisation:
      - its relation regulariser is applied after normalisation and has no effect (gradient about 1e-7);
      - its entity regulariser uses the unsquared modulus;
      - it initialises relations √(n_entities/n_relations) times larger than the official code.
    - **Reproduction** of `quate_official` at the official settings (dimension 100, Adagrad 0.1, exact-filtered Bernoulli negatives, 10 on FB15k-237 and 1 on WN18RR, 5,000 / 40,000 epochs; seed 0; Kaggle T4; code `a908e0c`):
      - WN18RR reproduces: MRR 0.480 against the published 0.481, after counting back the test triples PyKEEN drops.
      - FB15k-237 is 0.023 MRR below the published value (0.288 against 0.311), about 7% relative. Validation Hits@10 was still rising at the last validation (epoch 5,000). The causes were not tested.
    - **Not run:** stock PyKEEN QuatE at the official settings. The preference below rests on the code differences and on the reproduction, not on a measured gain over the stock model.
  - **Principle, as for RotatE (2026-11-08):** QuatE follows its official code wherever that does not conflict with a rule shared by every G2 model. The shared rules are:
    - the parameter budget;
    - batch size 1,024;
    - the V₁ metric, the evaluation schedule, patience and the 1,000-epoch cap;
    - TF32 training with strict FP32 evaluation;
    - 20 trials.

    A weak baseline would make S5 and S6 flatter holonomy, so ties go to the choice that favours QuatE.
  - **Change 1, model:** the G2 QuatE is the official-code definition, `rtvm.baselines.build_quate_official` (model name `quate_official`).
    - The score is the official one, with relations normalised to unit quaternions inside the score.
    - Both regularisers use squared moduli of the raw parameters, pooled over every scored row, with one weight λ.
    - Relations are initialised with the entity-count fan-in.
    - Dimensions are unchanged, 34 on FB15k-237 and 32 on WN18RR, and so are the parameter counts (2,004,912 and 5,192,960): the official definition stores the same tensors.
  - **Change 2, training negatives:** they follow the official code.
    - Head or tail is chosen by PyKEEN's Bernoulli sampler (per-relation statistics, as OpenKE's `bern=1`).
    - Negatives are exactly filtered against the training triples with `ExactFilterer`. As for RotatE, a filtered negative is dropped, not redrawn.
    - **10 negatives per positive on FB15k-237, and 1 on WN18RR**, instead of the provisional 256. The provisional comment "filtering is a RotatE-only choice" is withdrawn: the official QuatE code filters too.
    - **Why not 256:** under QuatE's plain mean BCE loss, positives would make up 1/257 of the loss, against 1/11 and 1/2 in the official setting. RotatE's 256 comes from RotatE's own official code, whose self-adversarial loss reweights negatives.
  - **Change 3, optimiser:** **Adagrad**, as in the official code, instead of Adam. The learning rate is searched log-uniform in [0.02, 0.5], around the official 0.1. Adagrad's accumulators are part of the checkpoint, as Adam's are.
  - **Unchanged:**
    - the loss (softplus of the signed score, the mean over positives and negatives);
    - the regulariser-weight range, log-uniform in [0.001, 1], which contains the official 0.3 (FB15k-237) and 0.1 (WN18RR);
    - batch 1,024 and every other shared rule above;
    - V₁ metric = grouped AUC of `score_hrt`.

    The official schedule (batch = train/10; 5,000 or 40,000 epochs; validation Hits@10) is not carried over, because G2 trains every model to early stopping under one set of rules.
  - **Config:** `configs/g2_quate.yaml` changes with this note, before any QuatE trial:
    - `model: quate_official`;
    - `num_negatives` per dataset;
    - `filtered_negatives: true`;
    - `optimizer: adagrad`;
    - the new lr range.

    The 20 trials are drawn again from the new ranges with trial seed 0. No QuatE trial has been run, so nothing is discarded.
  - **Before the search:** a timing run of QuatE trial 0 on a Kaggle T4, as for the other models. Its run continues as part of the search.
- **2026-11-17 (before the test freeze; the test split has not been used), what the primary CI measures, and a two-way bootstrap as secondary analysis S11.** Approved by me on 17 Nov 2026.
  - **Evidence:** a reply to my question on Cross Validated (stats.stackexchange.com, 17 Nov 2026), which described the primary test but did not link this repository. The reply raised no flaw in the rule. It made two points:
    - with the combiners fixed, the interval reflects only which relations land in the test set, which is fine if the paper says so;
    - shared entities make relation clusters somewhat dependent, so an entity-level or two-way bootstrap is worth running as a sensitivity check.

    No test-split data was read for this note. The number of relation clusters (at most 237) is not yet known.
  - **Clarification, no change to the gate: what the primary CI measures.** It is the variation of Δ̄ over which relations appear in the test set, given the combiners fitted on V₂ and the three trained seeds. It does not include combiner-fitting variance or training variance. Seed variation is handled separately, by the requirement Δ_s > 0 in each seed. The paper states this wherever it reports the CI.
  - **Change: new secondary analysis S11, a two-way (relation × entity) bootstrap** of the primary statistic on FB15k-237. This is the "pigeonhole" bootstrap for crossed random effects (Owen, 2007, *The Annals of Applied Statistics*).
    - **Inputs:** the per-seed, per-positive differences of the primary test (the `diffs` of `rtvm.g2gate.primary_test`), unchanged, and each test positive's (h, r, t).
    - **Entities:** those that occur as h or t among the test positives. A negative's replacement entity is not a cluster. Reason: a negative is defined relative to its positive, and the statistic is a mean over positives.
    - **Each resample:**
      - relation multiplicities w_r: the same draws as the primary bootstrap, `default_rng(0).integers(0, G, size=(10000, G))`;
      - entity multiplicities v_e: drawn the same way from a separate generator, `default_rng(1).integers(0, E, size=(10000, E))`;
      - each positive (h, r, t) gets weight w_r · v_h · v_t. If h = t, the weight is w_r · v_h², by the same product rule;
      - for each seed, the weighted mean of that seed's per-positive differences; then the mean over the 3 seeds;
      - a resample whose total weight is 0 is an error, not skipped.
    - **Interval:** the 95% percentile interval (`numpy.percentile`, linear, at 2.5 and 97.5), as for the primary test.
    - **It cannot change the gate.** The decision uses only the primary CI and the per-seed signs.
    - **Reporting, fixed now:** both intervals are reported side by side. If the gate passes but S11's lower bound is below 0.005, the result is reported as "pass, not robust to entity dependence". If S11's interval is narrower than the primary one, that is reported too, and the primary interval is still the one used.
    - **Code:** implemented and tested in `rtvm/g2gate.py`, and committed before the G2 test freeze commit, like the rest of the G2 scripts.
  - **Unchanged:** the primary test, its bootstrap, threshold, decision rule and the four named outcomes, and S1–S10.
- **2026-11-18 (before the test freeze; the test split has not been used), S11's reporting label states that S11 is conservative; further replies recorded.** Approved by me on 18 Nov 2026.
  - **Evidence:**
    - **Owen (2007), "The pigeonhole bootstrap", *Annals of Applied Statistics* 1(2): 386–411, read in full (arXiv 0712.1111).** For a mean over a two-factor crossed design, the true variance is about (ν_A σ²_A + ν_B σ²_B + σ²_E)/N. The pigeonhole bootstrap's expected variance is about ((ν_A + 2) σ²_A + (ν_B + 2) σ²_B + 3 σ²_E)/N.
      - ν is the average number of observations sharing a level, and σ²_E is the observation-specific variance.
      - The paper calls it "mildly conservative" when each ν ≫ 2 and σ²_E does not dominate.
    - **What this means for S11:**
      - S11 resamples three slots (relation, head entity, tail entity), not two. The three-slot case was not derived here; the direction (too wide, not too narrow) is assumed to carry over.
      - Per-positive AUC differences may well have a large triple-specific component. That is the term the pigeonhole bootstrap overstates most (×3 in the two-factor case), so here S11 may be more than mildly conservative.
      - A wider S11 interval therefore need not mean entity dependence. The label fixed on 2026-11-17 would attribute it to entity dependence.
    - **Four further replies on Cross Validated, 18 Nov 2026:**
      - two agreed with the primary relation bootstrap;
      - one preferred a multiway bootstrap as the primary test;
      - one said an interval needs a stated target population.
  - **Change: S11's label.** "pass, not robust to entity dependence" becomes **"pass; not robust under the conservative two-way bootstrap (S11)"**.
    - The condition is unchanged: the gate passes and S11's 95% lower bound is below 0.005.
    - The paper describes S11 as a conservative check on the interval's width, citing Owen (2007), and does not read a wider S11 interval as evidence of entity dependence by itself.
    - The S11 entry in the list of secondary analyses refers to this note as well as to the note of 2026-11-17.
  - **Considered and not adopted:**
    - **Owen's correction**, subtracting twice the naive-bootstrap variance. It gives a variance, not an interval, and the paper notes it can be negative.
    - **A multiway bootstrap as the primary test.** S11 already reports it, and changing the gate because of one reviewer's preference among reasonable choices is what pre-registration exists to prevent.
    - **A BCa interval as an extra check.** It is second-order accurate, but with about 200 relation clusters and a paired difference it is expected to differ little from the percentile interval, and it would add one more interval to reconcile.
  - **Write-up, no change to the protocol:** the primary CI generalises over relations drawn from a population like FB15k-237's, with the fitted models held fixed (see also the note of 2026-11-17).
  - **Code:** `rtvm.g2gate.s11_report` returns the new label; its test changes with it.
  - **Unchanged:** the primary test and its decision, S11's computation and its condition, and S1–S10.
- **2026-11-21 (the test split has not been used), the G2 test freeze.** Approved by me on 21 Nov 2026.
  - Superseded by the second note of 2026-11-21. The original line read: `G2 test freeze: commit 7210e1e3744d181d2a21aca21fbc1875b72296ed`.
  - **What this fixes:** at that commit, `rtvm/`, `configs/`, `saved/g2/`, `experiments/g2_build_data.py`, `experiments/g2_gate.py` and `experiments/g2_search.py`, the paths `experiments/g2_gate.py` checks. The commit that adds this note changes only this file.
  - **Searches finished.** Every run carries the committed config's hash and ran on Kaggle T4s.
    - **RotatE** (code `c5c44e2`, `71bf0a7`, `3c5ba66`): FB15k-237 best trial 17, V₁ 0.8801; seeds 1 and 2: 0.8764, 0.8815.
    - **Holonomy model** (code `32ecffc`, `9cac9a2`). Between these commits the only training-code change is `rtvm.g2search.fixed_values`, which returns the same values for configs without per-dataset entries, as the holonomy and RotatE configs are.
      - FB15k-237: best trial 4, V₁ 0.5676; seeds 1 and 2: 0.5672, 0.5669.
      - WN18RR: best trial 14, V₁ 0.7372; seeds 1 and 2: 0.7273, 0.7267.
      - The holonomy model's V₁ is the stratified cycle AUC (note of 2026-11-10), not the baselines' grouped AUC of `score_hrt`. The two are not compared.
    - **QuatE**, secondary, S5 and S6 only (code `d59679e`, `7210e1e`): FB15k-237 best trial 8, V₁ 0.8737; WN18RR best trial 13, V₁ 0.9395.
  - **Checks before the freeze.** None of them read the test split.
    - `experiments/g2_build_data.py --check` and `--verify` on both datasets, with library versions equal to the manifests': every file regenerated from the committed code matches the committed manifest (16 files per dataset).
      - FB15k-237: 20,438 test positives; 5.79% of test negatives come from the fallback.
      - WN18RR: 2,924 test positives; none from the fallback.
    - `experiments/g2_gate.py` accepts the runs: for RotatE and the holonomy model, seed 0 is the best trial, and seeds 1 and 2 match its values and the committed config.
    - A dry run of the V₂ features from this commit's code, with the real models, wrote finite features with clean provenance. The noise negative control (`smoke`) was rerun on them, now with S11. Its CI contains 0 (−0.00056 to +0.00021), and S11's interval is wider (4,781 entities). These files were written outside `runs/g2gate/` and are not used. The V₂ features are recomputed after this note is committed.
  - **For the write-up (no change):**
    - On WN18RR, QuatE's best learning rate (0.496) lies at the top of its search range [0.02, 0.5].
    - 6 of the 20 WN18RR QuatE trials reached the 1,000-epoch cap.
    - Both the range and the cap were fixed before the search (note of 2026-11-16 and the shared rules) and are kept. S5 and S6 on WN18RR may therefore understate QuatE.
  - **Next, in this order:**
    1. V₂ features, then test features, for RotatE and the holonomy model;
    2. `g2_gate.py decide --dataset fb15k237`, once;
    3. the secondary analyses.
  - **Unchanged:** everything in the protocol.
- **2026-11-21, second note (the test split has not been used): two bugs in the gate script's git helper; the freeze moves to the fix.** Approved by me on 21 Nov 2026.
  - G2 test freeze: commit e7ee64237012457f79499832ea3d12d4141c1ea2
  - **What happened.** After the first note was committed (`e4c5626`), the V₂ features were recomputed. `g2_gate.py features --split test` then stopped at its manifest check, before any test data was loaded. No test feature file and no `gate.json` were written.
  - **Bug 1, the manifest check.**
    - `git()` strips its output, so the committed manifest lost its final newline.
    - The manifest on disk ends with one, so the byte comparison could never succeed, on any platform.
    - The contents were otherwise identical.
  - **Bug 2, decoding.**
    - `git()` decoded git's output with the locale's encoding.
    - On Windows that is cp1252, which cannot decode this file. The first guard check failed this way, and was then run with `python -X utf8`.
  - **Fix** (`experiments/g2_gate.py`, commit `e7ee642`):
    - `git()` decodes UTF-8 whatever the locale;
    - committed files are read unstripped (`committed_file`);
    - the manifest comparison is the function `check_manifest`, unchanged in what it compares.

    Nothing in the features, combiners, bootstrap, S11 or the decision changes.
  - **Tests:**
    - The scratch-repository guard test now uses a UTF-8 protocol.
    - A new test reads a committed manifest through `git show` and checks that the check accepts it, also with CRLF line endings, and rejects a changed manifest, including one with a missing or extra final newline.
    - Both tests fail on the code of `7210e1e`; the full suite passes (225 passed, 3 skipped).
  - **A dry run of `decide`, which disclosed a V₂ result.** To find any further bug before freezing again, `decide` was run end to end outside `runs/g2gate/`, with the guard stubbed and the V₂ feature files copied in as stand-ins for the test files. It wrote a complete `gate.json`, including S11.
    - Because V₂ served as both the fitting and the evaluation set, the run printed an in-sample V₂ result: Δ̄ −0.00002, 95% CI −0.00016 to +0.00010 (S11: −0.00031 to +0.00022).
    - This is not the G2 result: the gate is evaluated on the test split only.
    - It was seen after every choice had been fixed, and nothing is changed because of it. It is recorded here so that it is not hidden.
  - **Freeze:** the line above replaces the one in the first note of 2026-11-21, which is kept visible but no longer read as a freeze line. `e7ee642` differs from `7210e1e` only in `experiments/g2_gate.py` and its tests. The data verification and the run checks of the first note still apply: the build code, the configs, `saved/g2/` and the training code are unchanged.
  - **Next:** recompute the V₂ features with the fixed code, then compute the test features and run `decide` once.
  - **Unchanged:** everything else in the protocol.
- **2026-11-22, the G2 result: fail, no added information.** A record, not a change. Approved by me on 22 Nov 2026.
  - **How it was run:**
    - after the freeze at `e7ee642` (second note of 2026-11-21), from HEAD `725feba` with a clean tree;
    - the V₂ features were recomputed, then the test features computed;
    - `experiments/g2_gate.py decide --dataset fb15k237` ran once, on 21 Nov 2026.
  - **Inputs:** both combiners use each model's best trial as seed 0, with seeds 1 and 2: RotatE trial 17 and holonomy-model trial 4 (FB15k-237).
  - **Result** on the FB15k-237 test split (224 relations, 20,438 positives, 10 negatives each):
    - grouped AUC of B₀ by seed: 0.8851, 0.8818, 0.8842; of B₁: 0.8851, 0.8817, 0.8842;
    - Δ_s = −0.00002, −0.00008, +0.00001; Δ̄ = −0.00003;
    - 95% relation-cluster CI: −0.00013 to +0.00005, which contains 0. **Decision: fail, no added information.**
    - S11, the two-way bootstrap over 10,317 entities: −0.00023 to +0.00013, reported as the same decision.
  - **Size of the null:**
    - The CI's upper end is about one hundredth of the smallest effect of interest (0.005). A gain of that size is ruled out on this split, not merely undetected.
    - In B₁ the holonomy feature's standardised coefficient is 0.04–0.07, against about 2.4 for RotatE's score.
  - **What this does and does not show:**
    - The learned triple holonomy score of this model adds no measurable information to RotatE + untyped structure on FB15k-237. "This model" means the 2.0M-parameter budget, 2 blocks of 64, and paths of length ≤ 3.
    - It does not test dense rotations (S10), typed path rules (S3), or other uses of holonomy such as G1's localisation of corrupted edges.
  - **Records:** `results/g2/gate/fb15k237/gate.json` is the decide record, with model paths made repository-relative (otherwise identical; the written file's sha256 is `d4087fb8ae3b…`). The run records of all three searches are under `results/g2/`, summarised in its README.
  - **What follows, under the General rules:**
    - The failed gate is reported and not re-run.
    - The secondary analyses S1–S11 are still run and reported, and cannot change the decision.
  - **Unchanged:** everything in the protocol.
- **2026-11-22, second note (no secondary result exists yet): how S2, S3, S6, S7 and S9 are computed, and two analyses added to explain the null.** Approved by me on 22 Nov 2026.
  - **Why now:** these analyses decide what the paper may say about the failed gate. Their remaining choices are fixed here, before any of them is computed on any split.
  - **Shared rules:**
    - **Code:** lives outside the frozen paths, in `experiments/g2_secondary.py`. It imports the frozen gate code unchanged, so the test-split guard of `experiments/g2_gate.py` keeps holding. Outputs go to `runs/g2secondary/`.
    - **Inputs:** the gate's V₂ and test feature files, models and seed pairing, unless stated. Combiners are fitted on V₂ exactly as in the primary test.
    - **Intervals:** the primary relation bootstrap (10,000 resamples, `default_rng(0)`, percentile 95%) unless stated.
    - **Reporting:** each analysis reports its Δ per seed, Δ̄ and CI; none of them has a pass rule. FB15k-237 only, unless stated.
  - **S2:**
    - **(a) Covered subset:** covered positives, each compared against its covered negatives; a positive with no covered negative is skipped. The combiners are those of the primary test, not refitted. The counts of positives and negatives used are reported.
    - **(b) Pooled AUC on the full set:** the ROC AUC over all test positives and negatives per combiner and seed, with ties counting ½. Its CI uses the first 1,000 rows of the primary resample matrix, because each resample needs a full AUC.
  - **S7, FB15k-237 part:**
    - Per relation, Δ̄ (the mean over seeds of B₁'s minus B₀'s grouped AUC over that relation's positives), with its number of positives.
    - **Summary:** the counts of relations with Δ̄ > 0, < 0 and = 0, and a table of the relations with at least 100 test positives.
    - No per-relation intervals: with 224 relations they would mostly reflect multiplicity.
    - The WN18RR part (reverse in training against the rest) waits for S1.
  - **S9:**
    - **(a) Fallback excluded:** grouped AUC with flagged fallback negatives removed; a positive left with no negative is skipped.
    - **(b) Binned holonomy:** B₁ with the holonomy feature replaced by decile indicators.
      - The bin edges are the deciles of the holonomy values of covered V₂ rows, positives and negatives together, so no labels are used.
      - A covered row gets one of 10 indicators, and an uncovered row gets none. The lowest decile is the reference: 9 columns, because the covered flag is already in B₀.
      - Reported: Δ̄ and CI against B₀, and the fitted coefficients by decile, which show any non-monotone effect.
  - **S3, typed path rules,** as specified in the secondary-analysis list, with these choices:
    - **Estimation set:** for each relation in id order, up to 300 training triples drawn uniformly without replacement, with one generator `default_rng(0)`.
    - **Their negatives:** 5 head and 5 tail replacements with the protocol's sampler and fallback. They are filtered against **training triples only**, so that no validation or test label shapes a rule's confidence.
    - **Their paths:** the protocol's sampler (L ≤ 3, K = 32, length tiers, `default_rng([0, i])` per row), with the own edge excluded for the positives.
    - **Pattern:** a path's sequence of (relation, direction) steps from h to t.
    - **Confidence of (r, p):** among r's estimation triples whose sampled paths contain p, the fraction that are positives. It is defined only when at least 5 such triples exist; otherwise p is unrated for r.
    - **Rule features of a triple:** the maximum and the mean confidence over the distinct rated patterns on its sampled paths, plus a flag "rated". All three are 0 when no pattern is rated. The flag is needed because a covered triple can have no rated pattern, which the covered flag cannot express.
    - **Tests:**
      - (i) As pre-registered: B₀′ = B₀ + rule features, against B₁′ = B₀′ + holonomy.
      - (ii) **Added now:** B₀′ against B₀. This asks whether typed rules add information beyond RotatE + structure. If they do not, FB15k-237 may hold no path-rule signal beyond those features for holonomy to find, and the paper says so. If they do, holonomy failed where an explicit rule feature succeeds.
  - **S6, holonomy from the baselines' own rotations,** on the same saved paths, with the same transport rules (Rᵀ for reversed steps) and the same score: the mean of ‖H_c − I‖_F, 0 when uncovered.
    - **RotatE:** each relation's phases θ = r·π/range become 2 × 2 rotation blocks, oriented as the score's h·e^{iθ}. Seed s uses RotatE run s.
    - **QuatE:** each relation's normalised quaternion per coordinate becomes the 4 × 4 orthogonal matrix of right multiplication, h ↦ h ⊗ r̂, which is the action in the official score. Seed s uses QuatE run s. Its checkpoints are downloaded from the QuatE search's Kaggle output first.
    - **Tests:** B₀ against B₀ + each of these holonomy features. The holonomy model's own result (the gate) sits beside them in one table.
    - **Interpretation, fixed now:** a gain from RotatE's commutative rotations would point to the holonomy model's training rather than to holonomy. A gain from QuatE's rotations only would point to noncommutativity.
  - **Collapse check, exploratory, not a secondary analysis.** For each dataset's best holonomy model: the distribution over relations of ‖U_r − I‖_F, against a fresh draw at the trained initial scale and the maximum for its rank.
    - A first look, before this note: on FB15k-237 the trained median is 1.35 (at initial scale 0.54; rank-2 maximum about 5.7). On WN18RR it is 0.07 (at initial scale 2.1; rank-4 maximum about 8.0).
    - So on WN18RR the rotations moved toward the identity. This is the risk the proposal lists as "rotations collapse to the identity".
  - **Order:** S2, S7 and S9 first, because they reuse the gate's features. Then S6 with RotatE, S3, and S6 with QuatE.
  - **Not covered here:** S1, S4, S5, S8 and S10 keep their specifications and follow later.
  - **Unchanged:** the gate, its decision, and every other part of the protocol.
- **2026-11-22, third note: results of S2, S3, S6, S7, S9 and the collapse check (FB15k-237; collapse also on WN18RR).** A record, not a change. Approved by me on 22 Nov 2026.
  - **How they were run:**
    - each command was committed before it ran: S2, S7 and S9 at `19e15b4`, S6 with RotatE at `1174f45`, S3 at `71ce571`, S6 with QuatE at `3993849`, and the collapse check at the commit just before this note;
    - each passed the gate's guard (freeze `e7ee642`) and reproduced the gate's per-seed grouped AUCs exactly before computing anything new; S3 and S6 also reproduced Δ̄ and its CI;
    - the QuatE checkpoints (best trial 8, seeds 1 and 2) were downloaded from the QuatE search's Kaggle output and passed the gate's run checks.
  - **Records:** `results/g2/secondary/`, summarised in `results/g2/README.md`, with model paths made repository-relative.
  - **Results:**
    - **The null is robust.**
      - Covered subset (S2a): Δ̄ −0.00004, CI −0.00016 to +0.00005.
      - Pooled AUC (S2b): +0.00003, CI −0.00009 to +0.00016.
      - Fallback negatives removed (S9a): +0.00001, CI −0.00007 to +0.00008.
      - By relation (S7): Δ̄ is exactly 0 in 145 of 224 relations, and no relation reaches 0.005 (largest +0.0048).
    - **Non-linear holonomy hurts slightly.** Decile indicators (S9b) give Δ̄ −0.00102, CI −0.00168 to −0.00045. The fitted decile effects are not monotone: deciles 2–9 lie below decile 1, and decile 10 is back near it.
    - **Holonomy from the baselines' own rotations does not help (S6).**
      - RotatE (commutative): Δ̄ −0.00032, CI −0.00055 to −0.00011.
      - QuatE (noncommutative): Δ̄ −0.00042, CI −0.00086 to −0.00005.
    - **Typed path rules add information that holonomy does not capture (S3).**
      - (ii) Rules added to B₀: Δ̄ +0.0107, CI +0.0067 to +0.0157, positive in every seed.
      - (i) Holonomy added to B₀ + rules: Δ̄ +0.00000, CI −0.00014 to +0.00012.
      - (ii) was added on 2026-11-22, before any secondary result existed. It has no pass rule, and it is not a G2 result.
    - **Collapse check (exploratory):** the median ‖U_r − I‖_F, against a fresh draw at the initial scale.
      - On WN18RR it is 3% of the fresh draw in all three seeds: the rotations collapsed toward the identity.
      - On FB15k-237 it is 2.1–2.5 times the fresh draw.
  - **Reading, by the rules fixed in the second note of 2026-11-22:**
    - FB15k-237 holds path-rule signal beyond RotatE + structure, so the failed gate is not a ceiling of the dataset. Holonomy failed where an explicit rule feature succeeds.
    - The failure is not explained by the holonomy model's training alone, because RotatE's rotations fail too.
    - It is not explained by the lack of noncommutativity, because QuatE's rotations fail too.
  - **Not tested, and for the paper to state only as hypotheses:**
    - Low-rank capacity: S10, dense rotations, would test this.
    - Averaging the defect over all sampled cycles, where rules weight each pattern per relation and take the maximum.
    - Training for cycle consistency rather than for separating true from false.
  - **Still owed:** S1, S4, S5, S8 and S10, and the WN18RR part of S7.
  - **Unchanged:** everything in the protocol.
- **2026-11-22, fourth note (none of these analyses has been computed): how S1, S4, S5, S7 (WN18RR part), S8 and S10 are computed.** Approved by me on 22 Nov 2026.
  - **Shared rules:** as in the second note of 2026-11-22.
    - The code lives outside the frozen paths, and outputs go to `runs/g2secondary/`.
    - Combiners are fitted on V₂, with the primary relation bootstrap.
    - No analysis here has a pass rule.
    - FB15k-237 only, unless stated.
  - **S1, WN18RR:** the gate's own procedure, `g2_gate.py features` then `decide --dataset wn18rr`.
    - It writes `runs/g2gate/wn18rr/gate.json` once.
    - It uses the WN18RR RotatE checkpoints (best trial 8, seeds 1 and 2), downloaded from the RotatE search's final Kaggle output.
    - Its decision label is reported as S1's result, with the CI's width stated (11 relations). It is not a gate. S11 stays FB15k-237 only.
  - **S7, WN18RR part:**
    - Δ̄ separately for the test positives whose exact reverse (t, r, h) is a training triple, and for the rest.
    - Each with the relation bootstrap restricted to that group's positives, and its count of positives.
  - **S5:** QuatE's `score_hrt` takes RotatE's place in both combiners: B₀ᵠ = structure + QuatE, B₁ᵠ = B₀ᵠ + holonomy.
    - Seed s uses QuatE run s and holonomy run s.
    - QuatE's features are computed as the gate computes RotatE's (`rtvm.baselines.score_triples`, strict FP32).
  - **S4:**
    - **(a) By path length:** for k = 1, 2, 3 (cycles of length 2, 3, 4), holonomyₖ is the mean defect over the triple's sampled cycles whose path has length k, and 0 when it has none.
      - Each is tested as B₀ against B₀ + holonomyₖ.
      - B₀'s length shares already tell the combiner when a length is missing.
    - **(b) The whole test with L ≤ 2:** every path feature is recomputed from the saved sample restricted to paths of length ≤ 2, and n₃ is set to 0. This covers structure, covered flag, null holonomy and holonomy.
      - This equals sampling with L ≤ 2. Under the tier rule, a tier taken whole uses no random numbers, so a sample that reached length 3 holds every path of lengths 1 and 2. A sample whose length-2 tier overflowed holds no length-3 path.
      - Then B₀ against B₁, as in the primary test.
  - **S8, filtered link prediction, test split, both datasets:**
    - **Models:** RotatE, QuatE, and the holonomy model's single-triple score −‖U_r ψ_h − ψ_t‖.
    - **Scoring:** each test triple is scored against every entity, for head and for tail. Other known true triples (train, validation, test) are filtered out.
    - **Ranks:** realistic, the mean of the optimistic and pessimistic ranks.
    - **Reported:** MRR, Hits@1 and Hits@10 over both directions, per seed and as the mean ± std.
    - **Comparison:** with published values, stating the dimensions (FB15k-237: RotatE 68, QuatE 34; WN18RR: 64, 32), which are far below the papers'.
    - The WN18RR QuatE checkpoints (best trial 13, seeds 1 and 2) are downloaded first.
  - **S10, dense rotations, FB15k-237:**
    - **Model:** the holonomy model at rank 32. Its generator U Vᵀ − V Uᵀ then has full rank 64 in each block, and its parameter count is exactly the 3.80M of the note of 2026-11-06.
    - **Settings:** every other value is the best trial's (trial 4), including `rotation_init`. There is no new search: this tests capacity at fixed settings and is stated as such. The size difference (3.80M against 1.98M) is stated.
    - **Training:** seeds 0, 1 and 2 under the shared rules (V₁ early stopping, 1,000-epoch cap, TF32 training, FP32 evaluation), on Kaggle T4s, from a committed script outside the frozen paths.
    - **Test:** the primary test with the dense model's holonomy in place of the rank-2 model's. The collapse check is also reported for it.
  - **Order:** S1 and S7 (WN18RR), S5, S4, S8, then S10.
  - **Unchanged:** everything in the protocol.
- **2026-11-22, fifth note: results of S1, S4, S5, S7 (WN18RR part), S8 and S10.** A record, not a change. Approved by me on 22 Nov 2026.
  - **How they were run:**
    - each command was committed before it ran: S1 at `16a783b`, S5 and S7 (WN18RR) at `4f7e405`, S4 at `8605233`, S8 and S10 at `2981339`;
    - each passed the gate's guard (freeze `e7ee642`);
    - S4, S5, S7 and S10 reproduced their dataset's gate exactly before computing anything new;
    - S8's two attempts at `251738e` did not finish: the first ended with the local session, and Windows killed the second for lack of memory. Both S8 records come from the rerun at `2981339`, which scores in slices; a test checks that sliced and unsliced scoring give the same scores.
    - The S10 models were trained in one Kaggle session (`rtvm-g2-s10-s1`), in about 1.8 h. All three seeds stopped early (best V₁ AUC 0.5657 / 0.5662 / 0.5659; the rank-2 runs reached about 0.567).
  - **Records:** `results/g2/gate/wn18rr/gate.json` and `results/g2/secondary/`, summarised in `results/g2/README.md`, with model paths made repository-relative.
  - **Results:**
    - **S1, WN18RR:** decision label "fail, no added information" (not a gate).
      - Δ̄ +0.00015, CI −0.00035 to +0.00122, over 11 relations and 2,924 positives.
      - The CI is about nine times wider than on FB15k-237.
    - **S7, WN18RR part:**
      - For the 1,086 positives whose exact reverse is a training triple (4 relations), Δ is exactly 0 in every seed.
      - For the other 1,838 (10 relations): Δ̄ +0.00024, CI −0.00055 to +0.00200.
    - **S5, QuatE in RotatE's place:**
      - B₀ᵠ 0.873–0.875, below B₀ with RotatE (0.882–0.885).
      - Δ̄ −0.00102, CI −0.00201 to +0.00018, negative in every seed.
    - **S4, path length:**
      - (a) Holonomy from cycles of a single path length adds nothing at any length: Δ̄ between −0.00003 and 0, with every CI within ±0.00012.
      - (b) With paths of length ≤ 2 throughout: Δ̄ −0.00001, CI −0.00004 to +0.00002. B₀ itself is about 0.001 higher than with L ≤ 3.
    - **S8, filtered realistic MRR (mean over seeds):**
      - RotatE 0.311 (FB15k-237) and 0.472 (WN18RR).
      - QuatE 0.305 and 0.363.
      - The holonomy model's single-triple score 0.096 and 0.0002, so it is not a link predictor.
      - These models are budget-matched and far smaller than the papers' models (published values in `results/g2/README.md`).
    - **S10, dense rotations (rank 32, 3.80M parameters, outside the budget):**
      - Δ̄ +0.00001, CI −0.00004 to +0.00006.
      - The rotations moved as far from the identity as at rank 2 (median ‖U_r − I‖_F 1.03–1.35).
  - **Reading:**
    - Holonomy adds no information in any analysis of G2: on either dataset, from any rotation source (the holonomy model at rank 2 or rank 32, RotatE, QuatE), and at any path length. Where Δ̄ is clearly non-zero (S6, S9b), it is negative.
    - Low-rank capacity, the first hypothesis left open in the third note, is not the explanation: S10 at almost twice the parameters gives the same null.
    - The S3 result stands: typed path rules add +0.0107 over B₀ on FB15k-237. The path signal is there, and the holonomy defect does not carry it.
    - On WN18RR the null is less informative: the rotations collapsed toward the identity (collapse check), the test has 11 relations, and for the third of its positives whose reverse is in training, holonomy changes nothing.
  - **Still open, for the paper to state only as hypotheses:** averaging the defect over all sampled cycles (rules weight each pattern per relation and take the maximum), and training for cycle consistency rather than for separating true from false.
  - **Owed:** nothing. Every secondary analysis listed in the G2 section has now been run.
  - **Unchanged:** everything in the protocol.
- **2026-11-22, sixth note: direction after the failed G2.** A decision, made before any Phase 3 work or result exists. Approved by me on 22 Nov 2026.
  - **Decision:** the project follows the day-by-day plan as written, and the 100M model is still built.
    - The alternative considered and not chosen: a narrower project (the G2 negative result, then G4 as the deciding test before any scaling).
    - The plan's rule for a failed gate applies: "A failed gate changes what goes into the 100M model, not whether it gets built."
  - **What the plan's G2 row requires, and how it is applied:**
    - **"Keep it as a negative result for the report."**
      - G2 and every secondary analysis are reported, as recorded in the notes of 2026-11-22.
      - The Phase 2 report (plan, Week 8) is still owed.
    - **"RotatE-style scoring replaces holonomy for ranking."** From this note on, no ranking in the project uses the holonomy defect. That covers answer candidates, retrieved pages, and any reported Hits@k or MRR.
      - First use: Phase 3, Week 10 ("ranking candidates by defect") becomes ranking by a RotatE-style distance −‖h ∘ r − t‖ after applying the predicted relations.
      - The holonomy model's own single-triple score (S8: MRR 0.096 on FB15k-237, against RotatE's 0.311) is not used for ranking either.
    - **"The defect is kept only if it still helps abstention."** The defect stays in the pipeline for one purpose only: deciding whether to emit or abstain. G4 (H3) decides whether it stays at all.
      - If H3 fails at G4 (the defect gate does not lower unsupported claims below its abstention baseline), the defect is dropped and the 100M model has no consistency gate. This is separate from the plan's G4 row, which covers a weak parser (H4). Its ablation "no consistency gate" (plan, Apr 14) is then the model as built.
  - **Open choices, each fixed in its own dated note before the work it affects starts:**
    - **Before Phase 3 (Week 9):** which parametrisation supplies the page rotations and entity states. One option is RotatE's (per-dimension 2 × 2 rotations); the other is the holonomy model's rank-r rotations, scored RotatE-style. Week 12's rank sweep r ∈ {1, 2, 4, 8} applies only to the second. Evidence so far, from FB15k-237 at the 2.0M budget, favours RotatE's (S8).
    - **Before Phase 3's experiments:** the blanks of G3 (k in recall@k; the Hits@1 margin against baseline B).
    - **Before Phase 4:** the blanks of G4. Also whether G4 compares the defect against a path-rule abstention score as well as max-softmax. S3 found typed path rules carry signal the defect does not.
    - **Before Phase 5:** whether the Stage III potential the solver minimises (plan, Mar 2) is a use of the defect beyond abstention, and so falls under this note's rule.
  - **The proposal is updated to match.** Its "the project succeeds if H2 holds" and "scale up only after H2–H3 hold" contradict this decision, and are reworded in the proposal document.
  - **Unchanged:** every pre-registered rule, threshold and gate, including G2's result.
- **2026-11-22, seventh note: how the page rotations are chosen (the Phase 3 bake-off).** A decision made before any MetaQA file is downloaded and before any Phase 3 work. It settles the first open choice of the sixth note. Approved by me on 22 Nov 2026.
  - **The question:** which relation rotations and entity states fill the Phase 3 pages, and so answer questions and give the defect that G4 tests.
  - **Candidates**, each with 128 real numbers per entity:
    - **A. RotatE:** the G2 definition (`rotate_official`), complex dimension 64.
    - **B. Rank-r Cayley blocks:** the holonomy model's rotations (`rtvm.holonomy_model`), d = 128 as two blocks of 64. It is trained on the single-triple loss only: self-adversarial negative sampling on −‖U_r ψ_h − ψ_t‖, with no cycle terms. B tests the proposal's page parametrisation, not the G2 holonomy model.
    - **C. QuatE:** the G2 definition (`quate_official`), quaternion dimension 32.
    - Relation parameters differ between candidates; their counts are reported.
  - **Data:**
    - The knowledge base `kb.txt` from the MetaQA repository (github.com/yuyuz/MetaQA; one `subject|relation|object` triple per line). Its sha256 and its numbers of entities, relation types and triples go into a manifest committed before any training. No published counts were found, so none are assumed here.
    - The bake-off reads no MetaQA question file (train, dev or test).
    - **Split:** no official link-prediction split exists. Duplicates are removed, then a seed-0 shuffle puts 5% of the triples in V_tune, 5% in V_select, and the rest in training. A held-out triple whose head or tail is absent from training goes back to training, and the number moved is reported.
    - Ranks are filtered against every triple in the knowledge base.
  - **Tuning, the same for each candidate:**
    - 20 random-search trials (trial seed 0, model seed 0), scored by filtered MRR on V_tune.
    - Search spaces and fixed values are those of `configs/g2_rotate.yaml`, `g2_quate.yaml` and `g2_holonomy.yaml`, with three changes: B's rank is searched over {1, 2, 4, 8} and its cycle-term values (α₁, α₂, margin) are dropped; QuatE's number of negatives is 10 (its FB15k-237 value); early stopping uses V_tune MRR (every 10 epochs, patience 5, cap 1,000).
    - TF32 training and FP32 evaluation, as in G2.
  - **Selection:**
    - Each candidate's best trial is seed 0. It is trained again with seeds 1 and 2.
    - Each of the 9 runs is scored on V_select by filtered MRR with realistic ranks in both directions (the S8 code).
    - **Rule:** the pages use **RotatE (A)**, unless B or C has a mean V_select MRR at least **0.01** above A's mean, with each of its three seeds above A's mean. If both qualify, the higher mean wins.
    - Why RotatE is the default: it is the simplest and was the strongest in G2 (S8).
    - Why 0.01: seed standard deviations of MRR in G2 were 0.001 to 0.013 (S8), and a smaller gain would not pay for a more complex page format.
  - **Reported but not used for the choice:** Hits@1 and Hits@10, MRR per relation type, B's chosen rank, and training time.
  - **After the choice:**
    - The chosen candidate is retrained with its tuned values on every triple of the knowledge base (seed 0), so that no fact is missing from the pages.
    - The result and the choice are recorded in a dated note before Week 9's work starts.
    - Week 12's rank sweep runs only if B is chosen.
  - **Code and compute:**
    - The trainer for B (single-triple loss on the holonomy model's rotations) is new code outside the frozen paths. It is tested and committed before any training.
    - The runs go on Kaggle T4s. The cost is set once the knowledge base's size is known.
  - **Unchanged:** every pre-registered rule, threshold and gate. The MetaQA question splits stay untouched until Phase 3's own experiments.
- **2026-11-30, eighth note: the bake-off result, and how the chosen candidate is retrained.** A record of the seventh note's result. It also fixes the one choice that note left open, the retrain's length, before the retrain starts. Approved by me on 30 Nov 2026.
  - **How it was run:**
    - Every training run used code at `e73600f`. They ran in five Kaggle sessions on 2× T4 (`rtvm-p3-bakeoff-s1` to `-s5`), each continuing from the previous session's output.
    - An earlier first attempt at `ba67f5f` stopped at the preflight before any training: the split record check compared zip bytes, which differ under Kaggle's NumPy. `e73600f` fixed this.
    - The bake-off used about 40 hours of GPU quota. The 60 trials took 66 GPU-hours of training, split over two GPUs.
    - Eight trials were split across sessions and resumed from checkpoints: RotatE 1, 9, 15; B 1, 7; QuatE 7, 9, 15.
      - None of RotatE's or B's selected runs was resumed. QuatE's best trial (15) was.
      - A test checks that a resumed B run equals an uninterrupted one. Resuming a PyKEEN run restores its saved random states, but exact equality is not tested.
    - The decision was computed once, locally on CPU, at `e73600f` with a clean tree, on 30 Nov 2026. It read the knowledge base and its split only; no MetaQA question file was read.
  - **Data** (`saved/metaqa/manifest.json`, committed at `ba67f5f`):
    - 134,741 lines, giving 133,582 unique triples, 43,234 entities and 9 relation types.
    - Split: 121,579 training, 5,995 V_tune and 6,008 V_select triples. 684 and 671 held-out triples went back to training.
  - **Parameters:** RotatE 5,534,528; B at rank 8 5,552,384; QuatE 5,535,104.
  - **Selected runs** (V_select filtered MRR, seeds 0 / 1 / 2):
    - **A, RotatE:** trial 2. 0.2774 / 0.2760 / 0.2714, mean 0.2749.
    - **B, Cayley blocks:** trial 16, rank 8. 0.3008 / 0.3003 / 0.2982, mean 0.2997.
    - **C, QuatE:** trial 15. 0.2556 / 0.2569 / 0.2487, mean 0.2537.
  - **The rule applied:**
    - B qualifies: its mean is 0.0248 above A's, and its lowest seed (0.2982) is above A's mean.
    - C does not qualify: its mean is below A's.
    - **The pages use B, the rank-r Cayley blocks.**
  - **Reported, not used for the choice** (means over the three seeds):
    - Hits@1: A 0.214, B 0.234, C 0.194. Hits@10: A 0.390, B 0.425, C 0.371.
    - MRR per relation type, A / B / C, with the number of V_select triples in brackets:
      - `directed_by` (740): 0.558 / 0.577 / 0.565
      - `has_genre` (757): 0.273 / 0.324 / 0.312
      - `has_imdb_rating` (20): 0.380 / 0.305 / 0.128
      - `has_imdb_votes` (6): 0.323 / 0.233 / 0.032
      - `has_tags` (1,356): 0.254 / 0.281 / 0.208
      - `in_language` (195): 0.359 / 0.400 / 0.261
      - `release_year` (879): 0.059 / 0.065 / 0.039
      - `starred_actors` (1,355): 0.152 / 0.177 / 0.118
      - `written_by` (700): 0.501 / 0.522 / 0.484
    - B's best V_tune MRR by rank: r = 1, 0.2613 (4 trials); r = 2, 0.2664 (4); r = 4, 0.2603 (4); r = 8, 0.2902 (8). The search drew rank 8 twice as often as each other rank, so this does not show that rank 8 is best.
    - Training time of the selected runs, seeds 0 / 1 / 2: A 3,521 / 2,343 / 2,874 s; B 4,584 / 4,521 / 3,338 s; C 2,186 / 3,571 / 2,956 s.
  - **Limitations:**
    - **Epoch cap:** 11 of B's 20 trials, 7 of QuatE's and 2 of RotatE's ran to the 1,000-epoch cap with their best score in the last 50 epochs, so they were still improving.
      - The cap was the same for every candidate, but it may understate B and QuatE.
      - It did not hold back RotatE's selected runs, which stopped early (best epochs 180–310).
    - **Early stopping:** with evaluation every 10 epochs and patience 5, a trial still near MRR 0 after about 60 epochs stops.
      - This ended B's trials 3, 9 and 15 (MRR 0.0002, at 60–70 epochs) and RotatE's trial 16 (0.004, at 70).
      - Some of these may have been slow starters rather than failures.
    - **Late best trial:** B's best trial was the 17th of 20 and beat its previous best by 0.017. More trials might find better values for B, and perhaps for the others.
    - **Rank range:** rank 8 is the top of the searched range {1, 2, 4, 8}. Higher ranks were not tried.
    - **Small relations:** A's lead on `has_imdb_rating` and `has_imdb_votes` rests on 20 and 6 V_select triples.
    - **One dataset:** the result holds for MetaQA's knowledge base with this split. It says nothing about FB15k-237.
      - There, S8 found RotatE far ahead of the holonomy model's single-triple score (0.311 against 0.096).
      - That model was trained with cycle terms at the 2.0M budget; B was not.
  - **Reading:**
    - B's win shows that the proposal's page parametrisation (rank-r Cayley rotations scored RotatE-style) fits MetaQA's knowledge base better than RotatE or QuatE, at equal entity size.
    - It is not evidence for holonomy: B was trained with no cycle terms, and G2's null result stands.
    - Ranking stays RotatE-style, as the sixth note requires. Week 10 ranks candidates by −‖U_r ψ_h − ψ_t‖ with B's rotations.
    - The defect that G4 tests will come from B's rotations, which were not trained for cycle consistency.
    - Week 12's rank sweep (r ∈ {1, 2, 4, 8}) runs, as the seventh note requires. Extending it past rank 8 needs its own note.
  - **The retrain, fixed here before it starts:**
    - **What:** B with trial 16's values (in the decision record) and seed 0, on all 133,582 triples.
    - **Length:** with no held-out triples, early stopping is impossible. It trains for exactly **630 epochs**, the best epoch of the selected seed-0 run. Seed 1's was also 630; seed 2's was 450.
      - An epoch has about 10% more batches than in the bake-off.
    - **Checks, not results:**
      - The loss stays finite.
      - Filtered MRR on V_select is reported. Those triples are now part of training, so it is not a measure of quality. It must be at least the bake-off's seed-0 value, 0.3008; if it is lower, the weights are not used until the cause is found.
    - **Code:**
      - A `retrain` command in `experiments/bakeoff.py`, outside the frozen paths, tested and committed before it runs.
      - The weights go to `runs/` (git-ignored, about 22 MB). Their sha256 and the run record go to `results/phase3/`.
    - **Compute:** about 75 minutes on one T4, in one Kaggle session. B took about 6.7 s per epoch on 121,579 triples, evaluation included.
  - **Records:** the decision record is copied to `results/phase3/bakeoff/decision.json` and committed with this note.
  - **Unchanged:** every pre-registered rule, threshold and gate. The MetaQA question splits stay untouched until Phase 3's own experiments, and G3's blanks are fixed before those experiments start.
- **2026-11-30, ninth note: the blanks of G3 (H1), and what G3 measures.** A decision made before any MetaQA question file is downloaded and before any Phase 3 experiment. Approved by me on 30 Nov 2026.
  - **The blanks:**
    - **k = 10** in "page recall@k ≥ FAISS recall@k".
    - **2.0 points** in "MetaQA Hits@1 within ____ points of baseline B". This is the proposal's own falsification rule for H1 ("accuracy below the retrieval baseline by more than 2 points") and its evaluation target ("within 2 points of same-size Transformer + retrieval"), now written into the gate.
  - **Data:**
    - MetaQA's vanilla text questions (github.com/yuyuz/MetaQA), 1-, 2- and 3-hop, with the official train / dev / test split. The README gives test sizes of 9,947, 14,872 and 14,274 questions. These are checked against the downloaded files and recorded in a manifest with sha256, as for `kb.txt`.
    - The NTM (paraphrased) and audio versions are not used.
    - Tuning and every choice use train and dev only. Each test split is run once per final configuration, by a script committed before it runs.
  - **What is measured, on each test split (1-, 2- and 3-hop) separately:**
    - **Hits@1:** the share of questions whose top-ranked answer is one of the gold answers (MetaQA lists them separated by `|`). This is what the proposal calls exact match.
    - **Recall@k** (retrieval), defined per question:
      - A question counts as recalled if the triples of its k retrieved pages contain a gold answer path: a path from the topic entity (the bracketed entity) to a gold answer, with as many edges as the question has hops, each edge allowed in either direction.
      - Where MetaQA's question-type labels give the relation sequence, a gold path must also follow it. The label format is checked on the train labels only, and the Week 9 page-format note records which form of the definition applies, before any recall is measured.
      - Recall@k is the share of recalled questions.
    - **The two retrieval systems at the gate:**
      - the page system's own loading (plan, Jan 8);
      - FAISS exact search (a flat index, so no approximation error is on FAISS's side) over the same pages, keyed by the mean of their entity states (plan, Jan 6).
      - Both get the same k, the same pages, the same entity states (the retrained B, `results/phase3/retrain/`) and the same question-encoder outputs. How the FAISS query vector is formed is fixed in the Week 9 page-format note, before any recall is measured.
    - Recall at k = 1, 5, 20 and 50, LSH's recall, and the pages loaded per question are reported but not used for the gate.
  - **Seeds:** the question encoder (and so the page system), baseline A and baseline B are each trained with seeds 0, 1 and 2. Every gate quantity is the mean over the three seeds, per hop count.
  - **Same size:**
    - Baselines A and B have the same number of trainable parameters as the page system's question encoder and answerer, to within 1%.
    - External memory is not counted on either side: for the page system, the page store (entity states, rotations, subgraphs); for baseline B, the FAISS index and the retrieved facts.
    - This follows H1's wording: knowledge outside the weights against knowledge in the weights. The counts are reported.
  - **Pass rule:** G3 passes only if, for each of the 1-, 2- and 3-hop test splits:
    - the page system's mean recall@10 ≥ FAISS's mean recall@10 (ties pass), **and**
    - the page system's mean Hits@1 ≥ baseline B's mean Hits@1 − 2.0 points.
    - Baseline A is reported, not gated.
  - **Why these values:**
    - **k = 10:**
      - A 3-hop question needs pages along at least three entities, so k must leave room for multi-hop paths.
      - k must also stay small enough that retrieval is a real test. At large k both systems approach recall 1.0 and the comparison would pass by ties.
      - The other k values are reported, so a reader can see whether the result depends on the choice.
    - **Every hop count separately, not an average:** H1 is about multi-hop questions, and an average could hide a 3-hop loss behind 1-hop gains.
    - **2.0 points:** chosen when the proposal was written, before any result, as the size of loss that would falsify H1.
  - **If it fails:**
    - **The recall condition:** the plan's G3 row applies ("Pages lose to FAISS": Stage II uses FAISS over plain vectors, and its budget moves to Stage I).
    - **The Hits@1 condition:** H1 is falsified as the proposal states, and this is reported. What that changes in the 100M model is fixed in a dated note before Phase 4.
  - **Still open, each fixed in its own note before the work it affects:**
    - **Before Week 9:** the page format, the gold-path form above, and the FAISS query.
    - **Before Week 10's baselines:** how baseline B's context is built from retrieved facts (how many, in what order, the context length).
  - **Unchanged:** every pre-registered rule, threshold and gate; G4's and G5's blanks are still open.

- **2026-11-30, tenth note: the page format, the gold-path form, the two retrieval systems, and the guard on MetaQA's test questions.** This settles the three choices the ninth note left open "before Week 9", before any page is built and before any recall is measured. Approved by me on 30 Nov 2026.
  - **What had been looked at when this was written:**
    - The question files are downloaded and recorded: `saved/metaqa/questions.json`, commit `2623f31`. All nine question counts equal MetaQA's README, and every qtype file has one line per question. The test and dev files were read only for size, sha256 and line count.
    - From `kb.txt`: entity degrees (number of triples touching an entity) have median 4, 99th percentile 30 and maximum 4,176 (`Drama`). 144 of the 43,234 entities have more than 64.
    - From the **train** files only:
      - the qtype label set (13, 21 and 15 labels for 1-, 2- and 3-hop);
      - two example questions per hop count;
      - every train topic entity and every train answer is an exact `kb.txt` entity name;
      - a path following the label's relation sequence (defined below) exists in `kb.txt` for 99.99% of 1-hop and 100% of 2- and 3-hop train questions.
    - No dev question was looked at, and no page, key or recall exists.
  - **Entity states and rotations:**
    - From the retrained B (eighth note): `runs/phase3/retrain/cayley.pt`, raw sha256 `a8f0c149…` (`results/phase3/retrain/weights.json`).
    - Entity state ψ_e: 128 reals per entity.
    - Rotations: rank 8 Cayley block rotations U_r (2 blocks of 64), one per relation. They are computed from the stored rank-8 factors by the frozen `rtvm.rotations` code.
    - Step s = (r, direction): moving forward applies U_r and moving backward applies U_rᵀ, matching the model's score ‖U_r ψ_h − ψ_t‖.
  - **Page format** (plan, Jan 4):
    - **One page per anchor entity, holding the triples that touch it.**
      - Every `kb.txt` triple (133,582 after duplicates are removed) whose head or tail is the anchor.
      - Sorted by relation id, then with the anchor as head before the anchor as tail, then by the other entity's id.
      - Cut into consecutive pages of at most 64 triples.
      - So every triple is on two pages (its head's and its tail's). The store has 43,791 pages holding 267,164 triples. The 144 entities with more than 64 triples get several pages each (`Drama`: 66).
    - **Why this shape:**
      - Hub entities are split rather than truncated. Truncating would make some gold paths unreachable for every system.
      - Pages hold one hop around their anchor, not more, so a multi-hop question has to load several pages. Multi-hop loading is then a real test.
    - **Storage:** memory-mapped `.npy` arrays:
      - each page's anchor;
      - page offsets;
      - the pages' triples as `kb.txt` ids;
      - the entity states;
      - each relation's rank-8 factors, stored once for the whole store and not copied into pages.
    - **Record:** a manifest with every array's sha256, the weights' raw sha256, `triples_sha256` from `saved/metaqa/manifest.json`, the page count and the size on disk. The store goes in `runs/phase3/pages/` (git-ignored) and the manifest in `results/phase3/pages/`.
    - **Tests:** a write-then-read round trip must give identical arrays.
  - **Gold paths (the definition the ninth note left to this note):**
    - A qtype label is a chain of entity types, e.g. `movie_to_actor_to_movie_to_year`.
    - Every step has a movie on one side, and the other type names the relation:

      | Type | Relation |
      | --- | --- |
      | actor | `starred_actors` |
      | director | `directed_by` |
      | writer | `written_by` |
      | year | `release_year` |
      | genre | `has_genre` |
      | language | `in_language` |
      | tag, tags | `has_tags` |
      | imdbrating | `has_imdb_rating` |
      | imdbvotes | `has_imdb_votes` |

    - movie → X is the relation forward, and X → movie is it backward.
    - **Gold answer path:** a walk e₀ = topic entity, e₁, …, e_h, with e_h a gold answer, whose j-th edge is a triple with relation r_j between e_{j−1} and e_j.
      - The relation sequence must follow the label.
      - Each edge may be in either direction, as the ninth note says. Because movies are always heads in `kb.txt`, the direction matters only when two entities share a name.
    - **Recall:** a question is recalled when the union of its retrieved pages' triples contains a gold answer path.
    - **Questions with no gold answer path in the full `kb.txt`** count as not recalled for every system. Their number is reported per split.
  - **The step sequence that both systems receive:**
    - The question encoder (Week 10) outputs a step sequence s₁ … s_h, a relation and a direction per hop. h is the predicted hop count.
    - Predicted states: x₀ = ψ_topic, and x_j = U_{s_j} x_{j−1}.
    - In Week 9, before the encoder exists, the dev labels supply the step sequence (an oracle encoder). Every Week 9 recall is measured on dev in this way and is a diagnostic. The gate's recall uses the encoder's predicted steps on test.
  - **The page system's loading** (plan, Jan 8), for a budget of k pages:
    - **Level 0:** load the topic's pages that contain a triple with relation r₁ touching the topic, in page order, at most k. If none does, load the topic's first page.
    - **Budget for the next levels:** the pages left are split as evenly as possible over levels 1 … h−1, with earlier levels taking any remainder. For example, 3-hop with one page used at level 0 gives 5 and 4. Budget a level doesn't use passes to the next level.
    - **Level j:**
      - The candidates are the entities reached from level j−1's loaded entities by step s_j, through triples in the loaded pages.
      - They are ranked by ‖x_j − ψ_e‖, ties broken by entity id.
      - In that order, each candidate's pages containing relation r_{j+1} are loaded, until the level's budget is spent.
    - A 1-hop question loads only level 0. A question can load fewer than k pages, and the number loaded is reported.
    - The rotations enter retrieval through the ranking at each level; that ranking is what the ablation of Jan 26 tests.
    - This rule has no tuned settings.
  - **The FAISS system** (plan, Jan 6):
    - **Keys:** each page's key is the mean of the states of the distinct entities in its triples, anchor included.
    - **Index:** an exact flat L2 index (`faiss.IndexFlatL2`, float32). The FAISS version is pinned in `requirements.txt` before any key is built.
    - **Queries:** FAISS gets the same predicted states. Its k pages are split as evenly as possible over its query vectors, earlier ones taking any remainder. Each query takes its nearest pages not already taken, so FAISS always returns exactly k distinct pages. This is never fewer than the page system loads.
    - **Query sets:** to give the baseline its best form, one of three query sets is chosen per hop count on dev recall@10, with the oracle step sequence:
      - (a) x₀ only;
      - (b) x₀ … x_{h−1}, the states whose anchor pages cover a gold path;
      - (c) x₀ … x_h.
      Ties go to the earlier set. The choice is recorded in a dated record before Week 10 and then fixed. The page system has nothing to choose.
  - **LSH** (plan, Jan 7):
    - Random-hyperplane LSH with multi-probe, implemented in `phase3/`.
    - It uses the same keys and queries as FAISS's chosen set; its parameters (tables, bits, probes) are chosen on dev.
    - It is reported only: recall@k and lookup time against FAISS.
  - **Guard on MetaQA's test questions:**
    - Every question file is read through one loader in `phase3/` (plan, Jan 11).
    - That loader reads train and dev freely. It reads a test file only when `notes/protocol.md` contains a line `G3 test run: commit <40 hex>` naming the current HEAD, with a clean working tree.
    - That line is added in a dated note when every Phase 3 system is final, as G2's freeze line was.
    - Until then, the only code that has touched the test files is `experiments/metaqa_questions_record.py` (size, sha256 and line count).
  - **Code:** `phase3/pages.py` and a command-line script in `experiments/`, both outside the frozen paths, with tests committed before any page is built.
  - **Still open:**
    - **Before Week 10:** how baseline B's context is built; the question encoder; the answerer.
    - **Found on train, for the answerer note:** for 47.5% of 3-hop train questions, the set of entities that the label's walk reaches is not the gold set, even with the topic removed. MetaQA's 3-hop answers apparently exclude some reachable entities, and how is to be checked on train before Week 10. This does not affect recall, which needs one gold answer path.
  - **Unchanged:** every pre-registered rule, threshold and gate; G3's blanks (ninth note); G4's and G5's blanks are still open.

- **2026-11-30, eleventh note: two corrections to the tenth note, found while writing its code.** Made before any page store is built for the record and before any dev question is read. Approved by me on 30 Nov 2026.
  - **The test guard:**
    - **The problem:** the tenth note's guard requires the `G3 test run` line to name the current HEAD with a clean working tree. That can never be met: the line has to be committed for the tree to be clean, and a commit cannot contain its own hash.
    - **The corrected rule, as for G2's freeze:**
      - the line names commit C, the code that will run on test;
      - C must be HEAD or an ancestor of HEAD;
      - no file outside `notes/` may differ between C and HEAD;
      - the working tree must be clean;
      - the last such line in the protocol counts.
    - Implemented as `phase3.questions.check_test_allowed`, with a test that it opens for the named code and refuses a dirty tree, a code change after C, or a commit that isn't an ancestor.
  - **The store's triple count:**
    - The tenth note's 267,164 was the sum of entity degrees. That sum counts each of `kb.txt`'s 11 self-loops (head = tail) twice.
    - The note's own definition stores a triple once on each page of an anchor it touches, and a self-loop touches its anchor once. So the store holds 2 × 133,582 − 11 = 267,153 triples.
    - The page count, 43,791, is unchanged. Found in a dry build into a scratch folder; nothing was recorded.
  - **Also recorded:** the dry runs before the code commit were these, and nothing from them goes into any record:
    - the page build;
    - a `recall` smoke test on the first 300 **train** questions of each hop count.
  - **Unchanged:** everything else in the tenth note.

- **2026-11-30, twelfth note: a gold answer path is a path, not a walk.** This corrects the tenth note's definition after the first dev recall. No test question has been read. Approved by me on 30 Nov 2026.
  - **What went wrong:**
    - The ninth note asked for "a path from the topic entity to a gold answer". The tenth note wrote it as a walk, which may visit an entity twice.
    - Example: for `movie_to_actor_to_movie_to_year`, the walk topic → actor → topic → year counts whenever the topic's own year is a gold answer. All of that walk's edges sit on the topic's own page.
    - So recall overstated what was retrieved. On dev, the topic's single page gave a 3-hop recall@1 of 0.371.
  - **The corrected definition:**
    - A gold answer path is e₀ = topic entity, e₁, …, e_h, with e_h a gold answer and **no entity appearing twice**.
    - The j-th edge is a triple of relation r_j between e_{j−1} and e_j, in either direction. The relation sequence follows the label, as before.
    - This also matches MetaQA's own answers: on train, every 2-hop question's gold set equals the entities that its label reaches, minus the topic.
  - **What it costs:** on train, against the full `kb.txt`, the questions that have a gold walk but no gold path are:
    - 1-hop: 12 of 96,106, all where the answer is the topic itself through a self-loop;
    - 2-hop: 34 of 118,980;
    - 3-hop: 2,908 of 114,196 (2.5%).
    Such questions count as not recalled for every system, and their number is reported (`no_gold_path_in_kb`).
  - **The superseded run:**
    - **What it was:** dev recall under the walk definition, run at `d15a317`, and the FAISS query sets chosen from it: c for 1-hop, a for 2-hop, c for 3-hop.
    - **Where it is:** moved uncommitted to `runs/phase3/pages/superseded/`. Neither is a record.
    - **Its recall@10, pages vs the chosen FAISS set:**
      - 1-hop: 1.000 vs 0.921
      - 2-hop: 0.9988 vs 0.9888
      - 3-hop: 0.9996 vs 0.736
    - **What happens next:** dev recall and the query-set choice are run again under this definition, and only that run is recorded.
  - **Unchanged:**
    - The page format and the store, `results/phase3/pages/store.json`.
    - The page system's loading. It still ranks every entity reached, the topic included. For a step followed by its reverse (actor, then back to a movie), the predicted state returns exactly to x₀, because each U_r is orthogonal. This holds for both systems: FAISS's query sets (b) and (c) then repeat x₀.
    - FAISS, the choice rule, the gate.

- **2026-11-30, thirteenth note: an independent review of the Week 9 code, its fixes, and the LSH record.** A record of fixes; no rule, threshold or gate changes. No test question has been read. Approved by me on 1 Dec 2026.
  - **The review:**
    - Four reviewers, one lens each: conformance to the tenth to twelfth notes; the LSH; test-data safety and the records; edge cases.
    - Each finding was then checked by two independent skeptics trying to refute it.
    - The review covered the code at `001df3e`, and all reviewers were read-only and barred from the test files.
    - **Result:** 12 findings. 11 were confirmed and 1 refuted. Every verifier judged that none changes a committed number.
  - **What was confirmed, and the fix for each:**
    - **Record provenance:**
      - **What was wrong:**
        - A `recall` dry run (`--allow-dirty`) wrote the same file as a clean run, with nothing marking it dirty, and `choose` would have turned it into a record.
        - `choose` and `lsh` never checked that the store was the recorded one.
        - `lsh` neither checked the weights nor named its store.
      - **The fix:**
        - Dry runs (`--allow-dirty` or `--limit`) get their own file names (`…_dry`, `…_limitN`) and record `dirty` and `allow_dirty`.
        - A record is written only from a full, clean run at HEAD on the recorded store.
        - `recall` and `lsh` record the store's identity, and `lsh` also records the hash of the query-set record it used.
    - **Hashes across line endings:**
      - On Windows, records are written with CRLF line endings, but git stores them with LF. So a raw-byte hash links two records only on a Windows checkout.
      - Records are now written with LF line endings, and the links hash text with CRLF read as LF.
      - The committed `recall_dev.json` names the store by its raw hash, `2de9f7db…`, which is that of the CRLF file. With CRLF read as LF, `store.json` on disk, the store's own `manifest.json` and the committed blob of `store.json` all hash to `3a0d25e3d5e7f463…`. So that record does refer to the recorded store.
      - **A limit on the old record:** that record was written by the old code, which kept no dirty-tree flag, so the record itself can't show that its run was clean. The evidence it was:
        - it names commit `8d9e42c`;
        - it was created 4 minutes after that commit, the time the run takes;
        - `choose` ran 10 seconds after it at the same commit, and passed a clean-tree check that counts untracked files.
    - **A test that would read test questions later:**
      - `test_real_test_questions_are_closed` called the real loader on the 1-hop test split. Once a `G3 test run` line exists, that call would have read the test file, and the eleventh note allows no change outside `notes/` after that line.
      - It now calls only the guard, and it skips once such a line exists.
      - A new test checks that the guard refuses before any file is read.
    - **Weak tests:**
      - New tests now cover these rules:
        - the level-0 relation filter, and the fallback taking only the topic's first page;
        - the carry of unused budget, and the cap of a candidate's pages at the level's budget;
        - ties broken by entity id;
        - loading only a candidate's pages with r_{j+1};
        - the frontier being the loaded entities, and candidates reached only through loaded pages;
        - backward steps, both in `_reached` and inside the loader;
        - the exact contents of query sets (a), (b) and (c);
        - the LSH probe order.
      - The reviewers had checked the code itself against the tenth note and found it matches.
  - **The refuted finding, adopted anyway:**
    - The LSH ranked bits for probing by |projection|. Its planes are not unit length, so that is not the distance to the hyperplane that the docstring promises.
    - It was refuted as a bug, since the tenth note doesn't define the probe order. It is adopted anyway: bits are now ranked by |projection| / plane length.
    - The plane lengths enter only that ranking. The sign bits come from the same float32 planes as before, so every bucket is identical by construction (tested at 10 and 16 bits with 16 tables).
    - Only which buckets are probed, and in what order, can change.
  - **A second check of the fixes,** by two more independent reviewers (read-only), with mutation testing:
    - It confirmed the provenance, line-ending and test-file fixes.
    - It found two problems, both now fixed:
      - **No test really checked the frontier rule.** Three wrong frontier rules passed every test.
      - **Normalising the planes changed one key's bucket** through float32 rounding, at 16 bits and 16 tables, on synthetic keys of the store's size. That fix was replaced by the ranking-only use of plane lengths above.
    - It also listed five more wrong loader variants that still passed the tests.
    - Each of those seven wrong variants (ties by distance only; frontier = all candidates; reaching through the whole knowledge base; backward steps ignored in the loader; a fallback loading all pages; no cap at the level budget; probing by raw |projection|) now fails at least one test.
  - **The LSH dev run at `001df3e`:** superseded before being committed, because the probe order changed. It is moved to `runs/phase3/pages/superseded/` and is not a record.
    - **Selected setting:** 10 bits, 16 tables, 8 probes. It found 0.934 of the exact top 10 and examined 7,363 of 43,791 pages on average.
    - **Recall@10, LSH vs FAISS:**
      - 1-hop: 0.902 vs 0.921
      - 2-hop: 0.987 vs 0.989
      - 3-hop: 0.620 vs 0.626
    - **Median lookup per vector:** 8.0 ms vs 2.2 ms. The LSH is Python and FAISS is C++.
    - **Consistency check:** its FAISS recall equals `recall_dev.json`'s exactly.
    - **What happens next:** the dev LSH run is repeated from the commit with these fixes, and only that run is recorded.
  - **Unchanged:** every rule in the ninth to twelfth notes, and the committed records (`store.json`, `recall_dev.json`, `faiss_query_set.json`).
- **2026-12-01, fourteenth note: the dev LSH record, and corrections to the eighth, twelfth and thirteenth notes.** A record of a result, and of corrections found by an independent fact-check. No rule, threshold or gate changes, and no choice made in those notes changes. No test question has been read. Approved by me on 1 Dec 2026.
  - **The fact-check:**
    - Four independent read-only checkers tested every figure in this note and audited the eighth to thirteenth notes against their records. Two skeptics then tried to refute each discrepancy found.
    - Each correction below was also recomputed from the records before this note was written.
    - The approved notes' text stays as it is; this note corrects it.
  - **Corrections to the thirteenth note:**
    - **Two figures rounded twice.** Its list for the superseded LSH run at `001df3e` rounds two values from four decimals to three. From the full values in `runs/phase3/pages/superseded/lsh_dev_001df3e.json`:
      - 2-hop LSH recall@10 is 0.98648, so **0.986**, not 0.987;
      - 3-hop FAISS recall@10 is 0.62547, so **0.625**, not 0.626.
      - The list's other figures are right. 0.62547 is also the value stored in full in `recall_dev.json`, `faiss_query_set.json` and `lsh_dev.json`, and the 3-hop query-set choice used it. Only the note's rounding was wrong, and no choice used the rounded figures.
    - **The count of wrong variants.**
      - The note says three wrong frontier rules passed every test, then lists five more loader variants, then speaks of "those seven".
      - The second check had found three wrong frontier rules: the frontier is every ranked candidate; every entity on the loaded pages; or the previous frontier kept and added to. Only the first was run against the new tests. The second fails them; the third still passed.
      - A new test, `test_load_pages_frontier_is_only_the_previous_level`, now catches it.
      - All nine wrong variants now fail at least one test: the three frontier rules; ties broken by distance only; reaching through the whole knowledge base; backward steps ignored in the loader; a fallback that loads all of the topic's pages; no cap at the level's budget; and probing by raw |projection|.
      - The loader's code was right throughout; only the test was missing. No record changes.
  - **Corrections to the eighth note.** These figures were reported, not used for the choice, and the choice of B is unchanged:
    - **C's Hits@1** is **0.193**, not 0.194. The mean over the three seeds in `results/phase3/bakeoff/decision.json` is 0.19346; 0.194 came from rounding twice.
    - **GPU-hours:** the 60 trials took about **74** GPU-hours of training, not 66.
      - 66 is the sum of the trial records' `train_seconds`. That field counts only the last session of each of the eight resumed trials.
      - By their logs, those trials' first sessions add about 7.4 hours. The trial records and logs are in `runs/bakeoff/`, which git ignores.
    - **C's seed-0 training time** (trial 15, resumed at epoch 300) is about **3,270 s**, not 2,186 s.
      - 2,186 s covers only epochs 300 to 880; the log puts the first session at about 1,080 s.
      - The other eight times are right.
    - **Epoch cap:** **6** of QuatE's trials, not 7, ran to the cap with their best score in the last 50 epochs.
      - A seventh, trial 17, reached the cap with its best at epoch 950. It had gone five evaluations without improving, so patience would have stopped it at epoch 1,000 anyway; it was not still improving.
      - B's 11 and RotatE's 2 are right.
  - **Correction to the twelfth note.**
    - It says that on train, every 2-hop question's gold set equals the entities its label reaches, minus the topic.
    - That holds, for 118,980 of 118,980 questions, when each step follows the label's direction, with the movie as head.
    - Under the note's own definition (edges in either direction, no entity twice), the two sets are equal for 118,783 questions and differ for 197.
    - The definition stands; the sentence overstated how exactly it matches MetaQA's answers.
  - **Rounding from here on:** a figure in these notes is rounded once, from the full value in its record.
  - **The record:** `results/phase3/pages/lsh_dev.json`, committed `d38acdf`, from a full, clean run at `325e431` on the recorded store. It is reported only (tenth note).
    - **The setting, chosen on dev:** 10 bits, 16 tables, 8 probes, as in the superseded run.
      - **The rule,** in the code since `001df3e`, before either dev run: of 60 settings (bits 8, 10, 12, 14, 16 × tables 4, 8, 16 × probes 0, 2, 4, 8), the one with the fewest candidates on average among those that find at least 0.90 of the exact top 10, on 2,000 dev query vectors drawn with seed 0. Grid order breaks ties.
      - The chosen setting finds 0.934 of the exact top 10 and examines 7,366 of 43,791 pages on average.
      - Six settings reach 0.90. The next cheapest (8 bits, 8 tables, 4 probes) examines 8,081 pages, 9.7% more.
    - **Recall@10, LSH vs FAISS** (FAISS with the chosen query set; k = 1, 5, 20 and 50 are in the record):
      - 1-hop (c): 0.902 vs 0.921
      - 2-hop (a): 0.986 vs 0.989
      - 3-hop (c): 0.620 vs 0.625
    - **Share of the exact top 10 found, per hop:** 0.933, 0.955, 0.929.
    - **Median lookup per vector** (k = 50, one thread): 7.8 ms vs 2.1 ms. The LSH is Python and NumPy; FAISS is a C++ flat index. One machine, one run.
    - **Against the superseded run:**
      - All 15 grid rows without probes are identical, as unchanged buckets require.
      - The 42 rows that changed all use probes, and differ by at most 0.0021 in the share of the exact top 10 and 4.8 in mean candidates.
      - At every k and hop, LSH recall differs by at most 5 questions, and FAISS recall is identical.
  - **How the record was checked,** before it was committed: four independent read-only reviewers and a critic, barred from the test files.
    - **Provenance:** the run's commit was HEAD and is on GitHub's `main`, and the tree was clean. The record's store and query-set hashes match the committed `store.json` and `faiss_query_set.json`, and the store's weights hash matches `weights.json`. The file has no local path.
    - **Consistency:** FAISS recall equals `recall_dev.json`'s exactly, at every k and hop. Rerunning the code reproduced all 60 grid rows of both runs exactly.
    - **The rule and the protocol:** the selection, recomputed from the grid, gives the same setting. No rule of the ninth to thirteenth notes is broken.
    - **An LSH written from the specification alone,** without `phase3/lsh.py`, matched the chosen setting and every hop's recall at every k exactly. It matched 54 of the 60 grid rows exactly; for the other 6, see float32 rounding below.
    - The critic found nothing that should stop the record being committed.
  - **What to read with these numbers:**
    - **Float32 rounding:**
      - The buckets are identical between the old and new code, which compute projections the same way.
      - A different float32 computation of the same specification (a BLAS matrix product instead of `einsum`) puts two page keys on the other side of a hyperplane at 14 bits; their |projection| is below 6 × 10⁻⁷.
      - That adds 2 candidates in each of 6 grid rows (14 bits; 8 and 16 tables; 2, 4 and 8 probes), 12 in all: the same page, for the same 2 of the 2,000 vectors. It has no effect on recall or on the choice.
      - At 10 bits no key changes side. The smallest |projection| is 2.8 × 10⁻⁶ as the code computes it (float32 `einsum`), and 3.5 × 10⁻⁶ in float64.
      - So the record's grid, chosen setting and recalls reproduce exactly with the code at `325e431` and the recorded versions (NumPy 2.3.3, FAISS 1.16.0), and to within a few candidates with another build. Its timings do not reproduce: they come from one machine and one run.
    - **2-hop recall@1:** LSH 0.3592 against FAISS 0.3590, 5,342 against 5,339 of 14,872 questions.
      - For 16 questions the two top pages differ. In all 16, the LSH missed the nearest page (it was not among its candidates) and returned the second nearest, which is strictly farther. There are no ties.
      - The LSH's page holds a gold path for 5 questions where FAISS's does not, and FAISS's for 2 where the LSH's does not.
      - So the 3 extra questions come from which pages happen to hold gold paths, not from better search. A 5-to-2 split is far from significant (two-sided sign test, p ≈ 0.45).
    - **Seeds:**
      - One draw of planes and one selection sample, both with seed 0, and oracle steps, so no question encoder is involved.
      - Every page key and query vector comes from the one retrained B (eighth note: seed 0; weights `a8f0c149…`).
      - The figures are single values, not a mean ± std over 3 seeds. How they vary across plane seeds, or across B's training seeds, is not measured.
    - **Timing:**
      - For each system, only lookup time per vector is recorded (`lookup_time_us`).
      - Each hop's `seconds` is one wall time covering both searches and the gold-path checks together, so it does not time either system on its own.
      - The time to build the LSH tables and the FAISS index was not measured.
    - **Pages returned:** the LSH returns fewer than k pages when it finds fewer candidates. How often that happens over all dev query vectors was not counted. On the selection sample, the chosen setting never found fewer than 5,175 candidates.
    - **The record's `rules` field** names only the tenth and twelfth notes. The probe order is the thirteenth note's; the commit fixes the code.
  - **A known gap, closed with the next change to `experiments/pages.py`:** `lsh` hashes `faiss_query_set.json` at the end of the run rather than when it reads it, and the record check does not compare that hash with the committed file. Here the hash equals the committed file's, so this record is unaffected.
  - **Unchanged:**
    - every rule in the eighth to thirteenth notes, and the eighth note's choice of B;
    - the records `decision.json`, `store.json`, `recall_dev.json` and `faiss_query_set.json`.
- **2026-12-01, fifteenth note: Week 10, the question encoder, the answerer, and baselines A and B.** This settles the tenth note's open items (the encoder, the answerer, MetaQA's 3-hop answers) and the ninth note's (how baseline B's context is built). It is made before any encoder, answerer or baseline code is committed, and before any of them is trained. No test question has been read. Approved by me on 3 Dec 2026.
  - **What has been run so far:** read-only scratch code outside the repository, with nothing recorded:
    - untrained draft builds of the encoder and of A and B, to count their parameters, and CPU timings of earlier drafts of these networks on random tokens;
    - the data checks below (train, and dev where stated), and B's context statistics on dev with the true steps, which this note does not use;
    - while this draft was reviewed, the answerer run on dev with the true steps, with its own ranking and with entity-id ranking (in loading and answering), as a diagnostic, by two independent implementations that agree exactly.
    - These figures are reasons for the choices below, not results. Nothing is gated on them.
  - **What the data show** (train; dev only where stated):
    - **Labels:** 13, 21 and 15 question-type labels for 1-, 2- and 3-hop, 49 in all, none shared between hop counts. Each maps to its own step sequence.
    - **Templates:**
      - With the bracketed topic replaced by one placeholder, the train questions fall into 521 templates (161, 210, 150). They are written with 124 distinct words (lowercased, split on spaces). Two of those are the placeholder: alone, and with a trailing comma in three 1-hop templates (1,990 questions).
      - Each template has exactly one label.
      - Every dev question uses a train template with the same label (39,138 of 39,138), and no dev word is outside the train words.
      - So on dev the relation path is exactly a lookup from the question's wording. The encoder's accuracy is not evidence for H1.
    - **MetaQA's answer rule:** A₁ = step₁(topic), and A_j = step_j(A_{j−1}) minus the topic for j ≥ 2, each step taken in the label's direction (the movie as head).
      - It reproduces every 2- and 3-hop gold set: on train 118,980 of 118,980 and 114,196 of 114,196, on dev 14,872 of 14,872 and 14,274 of 14,274.
      - 1-hop matches 90,931 of 96,106 on train and 9,478 of 9,992 on dev. MetaQA's 1-hop questions come from WikiMovies (MetaQA's README). The mismatches fit gold sets built per film, while `kb.txt` merges films that share a title. Of the 5,175 train mismatches:
        - 5,134 have a film as topic and a gold set strictly inside the rule's; 5,033 of them have a topic with two or more release years;
        - 38 are titles with a comma that the gold set splits ('Paris, Texas');
        - 3 are other inconsistencies, all tags.
      - This closes the tenth note's open item. The 47.5% of 3-hop train questions whose reach is not the gold set are those where some of the topic's own last-relation values (its director, its year and so on) are reached only through the topic itself.
    - **Rotations alone:**
      - For every 3-hop label, and for 6 of the 21 2-hop labels, a step is followed by its reverse, so the predicted state cancels it (twelfth note).
      - Ranking every KB entity by ‖x_h − ψ_e‖, the topic excluded, with the true steps, gives Hits@1 0.931, 0.828 and 0.447.
      - The sample is 5,000 train questions per hop, drawn without replacement by `numpy.random.default_rng(0)`, a fresh generator for each hop count. The same sample is used under "Why 2,048" below.
  - **The question encoder:**
    - **Input:** the question, lowercased and split on spaces, with the bracketed topic replaced by a placeholder. The vocabulary is 127 tokens: the 124 words of the train templates, the placeholder among them, plus padding, unknown and a classification token. The topic entity is given by the brackets.
    - **Network:** a Transformer encoder with d = 320, 8 heads, 4 layers, feed-forward 1,280, pre-layer-norm with a final layer norm, and 32 learned positions. The classification token's output goes to one linear layer over the 49 train labels.
    - **Size:** about 5.0M trainable parameters: 4,999,089 in a draft build. The exact count, by `rtvm.utils.count_parameters` (trainable only, tied tensors once), is recorded when the code is committed.
      - **Why about 5M:** it is the plan's size. The task needs far less. The size matters because A and B are matched to it (ninth note), so a larger encoder would only give the baselines more capacity.
    - **Output:** the predicted label, which gives the hop count h and the steps s₁ … s_h through `label_steps`. So h and every step are predicted, as the tenth note requires.
      - The label set is closed: no dev label is outside the 49, and MetaQA's question types are fixed by its construction.
    - **Training:** cross-entropy on the train labels, the three hop counts pooled.
    - **Reported:** dev accuracy per hop and per label, with the accuracy of the template lookup (each train template's label) beside it. On dev the lookup scores 100%.
  - **The answerer** (the page system's; it has no trainable parameters):
    - **Input:** the pages the page system loads (tenth note: k = 10, from the encoder's predicted steps), the topic t and the predicted steps.
    - **Candidates:** MetaQA's rule over the triples of the loaded pages: A₁ = step(s₁, {t}), and A_j = step(s_j, A_{j−1}) minus t for j ≥ 2. A forward step goes from head to tail, a backward step from tail to head.
    - **Ranking:** by ‖x_h − ψ_e‖, ascending, ties broken by entity id, where x₀ = ψ_t and x_j = U_{s_j} x_{j−1} (Uᵀ for a backward step).
      - This is the RotatE-style distance of the sixth and eighth notes. No ranking uses the holonomy defect.
      - The top candidate is the answer.
    - **When the traversal reaches nothing:** rank, the same way, the entities on the answer side of the last step's relation in the loaded pages (tails for a forward step, heads for a backward one), the topic excluded when h ≥ 2. If there are none, the question gets no answer and counts as a miss.
    - **What this means for reading Hits@1:**
      - With the true steps, every candidate the traversal reaches on 2- and 3-hop is a gold answer: on train and dev the rule over all of `kb.txt` gives the gold set, and over a subset it can only give less.
      - So the page system's Hits@1 is set by the encoder's steps and by whether the loaded pages reach an answer. The rotations matter through page loading (the recall condition), through 1-hop title collisions and through the fallback.
      - Hits@1 is therefore not evidence for the rotations' ranking.
      - Nor is Week 12's ablation (the same answerer over the page system's pages and over FAISS's). It compares the whole loading rule with FAISS, not the ranking: a 1-hop question's loading uses no rotation while FAISS's 1-hop query set (c) does, FAISS's 2-hop set (a) is x₀ alone, and only the page system filters by relation and follows triples. This corrects the tenth note's "that ranking is what the ablation of Jan 26 tests".
      - The ranking is tested instead by a run, reported and not gated, in which the page system's loading and the answerer rank by entity id alone, with no entity state or rotation.
      - **Its dev outcome with the true steps is already known** from the scratch run (below): entity-id ranking gave Hits@1 of about 0.973, 0.9998 and 0.9999, against 0.976, 0.9988 and 0.9996 with the rotations.
        - On 1-hop, where the ranking orders the answers, the rotations won 25 questions.
        - On 2- and 3-hop, where it orders what is loaded, entity-id ranking missed fewer questions: 3 and 1, against 18 and 6.
        - So on dev with the true steps, the rotations' ranking did not help loading. This is disclosed before any result. The loading rule stays as the tenth note fixed it.
    - **What this means for G3:**
      - With the true steps, wherever the loaded pages held a gold path on dev, the traversal reached a gold answer (below). The recorded dev recall@10 of the page system's loading with the true steps is 1.000, 0.9987 and 0.9702 (`recall_dev.json`).
      - The scratch run of this answerer on dev with the true steps gave Hits@1 of about 0.976, 0.999 and 1.000, and its traversal reached a gold answer in all 9,992, 14,853 and 13,849 questions whose pages hold a gold path. It is not a record.
      - With a wrong predicted step this can fail: the pages can still hold the label's gold path, for instance through level 0's fallback to the topic's first page, while the traversal follows the predicted relation.
      - Hits@1 cannot exceed 1. So on a hop where the page system reaches 0.98, the condition "page Hits@1 ≥ B's − 2.0 points" holds whatever B scores. With an encoder as accurate as the template lookup, that is expected on 2- and 3-hop.
      - On 1-hop the page system's figure, about 0.976, is below 0.98. That is not a limit of the rule: over all of `kb.txt` its candidates hold a gold answer for every 1-hop dev question.
        - In that run, 242 of the 243 misses are among the 512 questions whose rule set strictly contains the gold set, all with a film as topic (the title collisions above), where the ranking must choose among several films' answers. The other is a title with a comma that the gold set splits ('Suddenly, Last Summer').
        - So if the page system's 1-hop Hits@1 is close to this, as an encoder as accurate as the template lookup would make it, the 1-hop condition fails only if B scores above about 0.996.
      - G3 in practice therefore tests the recall condition and the encoder.
      - **How a pass is reported:** page loading recalls at least as well as FAISS, and a fixed MetaQA traversal over the loaded pages answers within 2 points of B or better. It is not reported as evidence that knowledge outside the weights matches knowledge in the weights at equal size.
      - **Reported beside it, not gated:** the same answerer over FAISS's 10 pages, against B. The two get the same pages, but B reads only the facts that fit in its 2,048 tokens (its truncation is reported beside it). So apart from that cut, the comparison separates retrieval from reading.
    - **The rule is MetaQA's construction, found on train.**
      - It is built into the answerer, which computes each set A_j explicitly.
      - A and B have to learn the rule from their training answers, which follow it. They also have to compose the hops inside the network, without writing out the intermediate entities.
      - Both are asymmetries in the page system's favour, recorded here.
    - **Any page set:** the answerer takes any set of pages, so Week 12's ablation (the page system's pages against FAISS's, feeding the same answerer) uses it unchanged, and the entity-id run uses it with entity-id ranking in place of the distance.
    - **Reported per hop, for every page set it is given** (the page system's pages; FAISS's pages):
      - Hits@1;
      - the share of questions answered by traversal, by the fallback, and not at all, with Hits@1 within each;
      - as a dev diagnostic, Hits@1 with the true steps used for both loading and answering.
  - **Baselines A and B:**
    - **One network for both:** a decoder-only Transformer with pre-layer-norm, a final layer norm, tied input and output embeddings (no output bias) and sinusoidal positions. Sinusoidal positions have no trainable parameters, so A and B are the same network at any context length.
      - d = 256, 4 heads, 4 layers, feed-forward 896: 5,000,704 trainable parameters in a draft build with the vocabulary below, 0.03% above the encoder's draft count.
      - The exact count is recorded when the code is committed. If it is not within 1% of the encoder's, the width changes in a dated note before any training.
    - **Tokenizer:**
      - A byte-level BPE of 8,192 tokens with no normaliser, so case is kept: 3,081 groups of KB names (6,164 of the 43,234) differ only by case, e.g. the actor 'Aamir Khan' and the tag 'aamir khan'.
      - It is trained once, on train data only: the train questions as they are, and one sentence per KB triple. A and B share it.
      - Added to it, beyond the 8,192, are 26 tokens: the 18 step tokens (9 relations × 2 directions), and ⟨q⟩, ⟨steps⟩, ⟨ans⟩, ⟨end⟩, ⟨fact⟩, ⟨topic⟩, ⟨/topic⟩ and padding.
      - The library is pinned in `requirements.txt` before the tokenizer is trained, and the tokenizer file's sha256 is recorded with A's and B's runs.
    - **Sequences:**
      - A question example is ⟨q⟩ question ⟨steps⟩ s₁ … s_h ⟨ans⟩ answer ⟨end⟩.
      - The question is the file's text with ⟨topic⟩ … ⟨/topic⟩ in place of its brackets, so A and B are told the topic, as the encoder and the answerer are.
      - A fact sentence is head relation tail ⟨end⟩, the relation written as in `kb.txt`. In B's question examples the facts come first, each written head relation tail ⟨fact⟩, with ⟨fact⟩ in place of ⟨end⟩.
      - Text is split at the added tokens, and each piece is BPE-encoded with one leading space, so an entity name has the same tokens everywhere.
    - **Training data** (2026-11-07 note: training data fixed):
      - A and B train on the same data: every KB triple as a fact sentence (133,582), and every train question as a question example, its steps being the label's and its answer one gold answer, drawn anew for each question in each epoch (seeded).
      - The step tokens are the auxiliary target that gives A and B the same path supervision as the encoder.
      - The page system uses the same two sources and nothing else. Its store is the retrained Cayley-block model (the bake-off's candidate B, eighth note), trained on every KB triple. Its encoder trains on the train questions and their labels. Neither sees a train answer. The answers reach it only through MetaQA's rule, written into the answerer by hand from train.
      - For all three, dev is used only for early stopping and tuning.
    - **Loss:** next-token cross-entropy, on the target for question examples (everything after ⟨steps⟩, ⟨end⟩ included) and on every token for fact sentences. The output layer is computed only where the loss is.
      - A step's loss is the sum of the cross-entropies over all its loss tokens, divided by their number, taken over all the step's sequences (256, or 16 in an epoch's last step). For B, each micro-batch's summed cross-entropy is divided by the step's total number of loss tokens before its gradient is added.
      - The dev loss is the same token-weighted mean over all dev question examples, each with its first gold answer in file order.
    - **Answering:**
      - The steps are decoded greedily through a prefix tree of the 49 train labels' step sequences, each closed by ⟨ans⟩. So A and B choose from the same closed set as the encoder, and their decoded h is always 1, 2 or 3.
      - The answer is decoded by beam search of width 10 through a prefix tree of the names of the `kb.txt` entities on the answer side of the last decoded step's relation (tails for a forward step, heads for a backward one). Each name is closed by ⟨end⟩, because 1,907 names begin another (e.g. '12' and '12 Angry Men').
      - When the decoded h is 2 or more, the topic's name cannot be closed, as MetaQA's 2- and 3-hop gold sets never hold the topic. Longer names through the topic's node stay.
      - The complete name with the highest log-probability is the top-ranked answer. Hits@1 counts it if it equals a gold answer exactly.
      - A's or B's steps are correct when the decoded sequence equals the label's, the same definition as the encoder's label accuracy.
  - **Baseline B's context:**
    - **Retrieval:**
      - B uses the gate's FAISS system: the same 10 pages as the recall comparison, queried with the predicted states of the encoder with the same seed (its kept weights).
      - The query set is the one chosen for the encoder's predicted hop count h (1-hop c, 2-hop a, 3-hop c), never the file's hop count. This holds on train, dev and test, and for every use of FAISS in Phase 3: the gate's recall, LSH, and Week 12's FAISS pages. Week 9 chose the set by the file, which is the same thing with oracle steps.
      - Training contexts are built the same way, from that encoder's predictions on train, once per encoder seed. B's 4 tuning trials use encoder seed 0, so B's tuning starts after the encoder's is final.
    - **Facts:**
      - The distinct triples of those pages, in the order FAISS takes the pages (`take_pages`: each query's share in turn, x₀'s first, each share nearest first) and each page's own order. A triple on two of the pages is kept at its first occurrence.
      - The facts that touch the topic (as head or tail) are then moved to the front, keeping that order.
    - **Length:** 2,048 tokens for the facts, their separators and the question together, with the facts first and the question after them. Whole facts are dropped from the end until these fit. The target follows and is not counted.
    - **Why 2,048:** on the same 5,000 train questions per hop, with the true steps:
      - The 10 pages hold a median of 109, 68 and 112 distinct facts (95th percentile 238, 349 and 224; at most 339, 585 and 335).
      - An estimated 8k BPE, trained only for this estimate on the train questions and one sentence per KB triple, with the relation written as in `kb.txt` (fixed above), gives about 10.6 tokens per fact, its separator included.
      - Where the pages hold a gold path, the facts up to and including it number at most about 14, 83 and 201 for 99% of questions, in this order.
      - So the limit cuts some contexts at every hop count, most often 2-hop: by that estimate, about 10%, 15% and 8% of 1-, 2- and 3-hop contexts. Counted directly, it cuts a gold path for 0, 3 and 30 of the 4,563, 4,954 and 3,106 questions whose pages hold one: under 1%, though 3-hop is close to it (0.97%).
      - With the real tokenizer, how often facts are dropped, and how often a gold path was among them, is reported per hop.
    - **Not counted:**
      - B's FAISS index and the retrieved facts are external memory (ninth note).
      - The encoder whose predicted states B's retrieval uses is a trained network, not memory. It is not counted in B either; this is new here, as the ninth note left B's retrieval open. So B uses more trained parameters than the page system: its own network plus that encoder, about 10.0M, reported beside its own count.
      - That is the conservative direction for H1 in raw counts. The answerer's built-in rule is an asymmetry the other way (above), so equal counts do not mean equal capacity for the task.
  - **Same size:** A and B are each within 1% of the encoder's trainable count, counted by the same function. The answerer has none. External memory is not counted (ninth note): the page store, FAISS's index and the retrieved facts. Nor is the encoder that B's retrieval uses (above).
  - **No label at inference** (dev and test):
    - The encoder reads only the question text.
    - The page system's loading, FAISS (for recall and for B) and the answerer get only the encoder's predicted steps and h.
    - A and B get only their input and decode their own steps.
    - None of them gets the label, its steps or the file's hop count. These reach only the scoring code: the label for the gold path (recall's, and B's count of dropped gold paths) and for the steps' accuracy of the encoder, A and B, overall and, for the encoder, per label; the file's hop count to group results and to count the questions whose predicted hop count differs from it.
    - The exception is this note's dev diagnostics with the true steps (an oracle encoder, as in Week 9). They are run by separate code and reported only as diagnostics.
    - Tests check that the inference code cannot reach the label or the file's hop count.
    - A question whose topic is not a `kb.txt` entity (none on train or dev) gets no pages and counts as a miss for the page system and for the answerer over FAISS's pages; B's context holds no facts, only the question. Their number is reported per split and hop count.
  - **Tuning, seeds and runs:**
    - **The same tuning budget for the encoder, A and B** (2026-11-07 note: counted in trials): 4 trials, the same 4 settings for each system.
      - The learning rate is log-spaced from 10⁻⁴ to 2 × 10⁻³: 10⁻⁴ × 20^(i/3) in trial i, that is 1.0 × 10⁻⁴, 2.7 × 10⁻⁴, 7.4 × 10⁻⁴ and 2.0 × 10⁻³ in trials 0 to 3. A fixed grid replaces a random draw because the seeded draws fell mostly at the low end of the range. Dropout is 0 in trials 0 and 2 and 0.1 in trials 1 and 3. Each trial trains with model seed 0.
      - **Fixed for all:** AdamW (β 0.9, 0.98), weight decay 0.01, 1,000 warm-up steps, then a constant rate.
      - **Batch sizes,** fixed per system and not tuned: the encoder 256 questions; A and B 256 sequences per optimizer step. B accumulates gradients over 8 micro-batches of 32 (one of 16 in an epoch's last step), with the loss defined above.
      - **An epoch** is every fact sentence and every train question example once (462,864 sequences), shuffled together, in a new order each epoch, by one generator seeded once with the run's seed.
        - The shuffled sequences are cut, in that order, into chunks of 25,600. Each chunk is sorted by token length (a stable sort) and cut in that order into batches of 256; the last chunk's final batch holds the remaining 16. The batches' order is then shuffled with the run's seed.
        - B takes each batch as consecutive micro-batches of 32: 8 for a batch of 256, and one of 16 for the batch of 16. A's batches and B's micro-batches are each padded to their longest sequence.
        - So A and B both take ⌈462,864 / 256⌉ = 1,809 steps per epoch.
      - **The budget is equal in count only.** The encoder's task is a lookup, and the page store's own tuning (eighth note) is not counted. For every trial of A and B, the learning rate, dropout, best epoch and dev Hits@1 per hop are reported. If B's chosen trial has the lowest or the highest learning rate of the four, that is reported as a limit of B's tuning.
    - **Each run** trains for up to 20 epochs, with early stopping on the dev metric checked after each epoch (patience 3).
      - No run stops before epoch 5. The cap is fixed here and is not extended after any result is seen.
      - The dev metric is label accuracy (pooled over hop counts) for the encoder, and the mean of the three hop counts' Hits@1 for A and B, over all of dev.
      - An epoch improves a run only if its dev metric is strictly higher than the run's best so far. A run keeps the weights of its best epoch, the earliest with the highest dev metric.
      - Each run records its dev metric after every epoch and its best epoch. A run whose best epoch is among its last 3 at the cap is reported as still improving.
      - A's Hits@1 is reported with the fact that it saw each fact sentence at most 20 times.
    - **Selection:**
      - Each system's chosen trial has the highest dev metric at its best epoch. Ties go to the lower dev loss there, then to the earlier trial. The encoder's trials are expected to tie at 1.0.
      - The chosen trial's run is seed 0. Seeds 1 and 2 then run at its settings.
    - **Precision:**
      - Training uses TF32 or bf16 autocast, fixed for each system before its first trial and kept for every trial and seed. bf16 is new here: the 2026-11-07 note allowed only TF32 in training.
      - Every dev and test evaluation, and the encoder's predictions on train that build B's contexts, run in strict FP32 (TF32 off), as in G2 and the bake-off.
      - Each run logs its GPU and precision.
    - **Seeds:**
      - Seed s of the page system is encoder seed s. Its store, loading and answerer are deterministic, so its spread over seeds comes from the encoder alone.
      - Every seed uses the one store, from the retrained Cayley-block model (the bake-off's candidate B; eighth note: seed 0), and baseline B's FAISS keys come from the same model. How the results vary with that model's training seed is not measured. A's and B's spread also covers the training of the knowledge in their weights, so the spreads are not like for like. The gate uses the means (ninth note).
      - Seed s of B retrieves with encoder seed s.
  - **Reported in Week 12,** per hop count, as the mean ± std over seeds (the template lookup and the true-step diagnostics are single values, not means over seeds):
    - Hits@1 of the page system, A and B;
    - the run with entity-id ranking in place of the rotations (above), loading and answering;
    - the steps' accuracy of the encoder, A and B, and how many questions' predicted hop count differs from their file's;
    - B's truncation, and how often a gold path was dropped;
    - the answerer's figures for each page set (above), including the same answerer over FAISS's pages against B;
    - the parameter counts, B's with its retrieval encoder beside it;
    - Hits@1 on the 1-hop questions whose topic has two or more release years in `kb.txt`, flagged from `kb.txt` alone. This flag stands in for the title collisions but is not the same set: on train it flags 6,798 questions, 5,033 of them mismatches of the rule, and it misses the 101 film-topic mismatches whose topic has one release year;
    - indexing time and query time, separately, for the page system, A and B, on one machine named in the record with its thread count.
      - **Indexing**, once (it does not depend on the seed): building the page store; computing FAISS's page keys and building its index; A has none.
      - **Query time:** the wall time per question, one at a time, from the question text to the top answer, as median and mean per hop. For the page system and B, the encoder, the retrieval (loading, or the FAISS search and the context) and the answering or decoding are also timed separately.
      - The split this is measured on is fixed with the test-run script.
  - **Recall's gold path stays as the twelfth note defines it.**
    - MetaQA's rule lets the step-1 entity come back as the answer, e.g. a writer who also directed another film they wrote. The twelfth note's path (no entity twice) does not count these: they are 2,907 of the 2,908 3-hop train questions it finds with no gold path.
    - Recall compares two systems under one definition, and its dev records are made, so it stays.
    - Hits@1 uses MetaQA's own gold sets, so these questions can still be answered.
  - **Code and records:** in `phase3/` and `experiments/`, outside the frozen paths, with tests committed before any training.
    - Every run (each trial and seed of the encoder, A and B) writes its record under `results/phase3/qa/` once, with LF line endings, only from a full, clean run at HEAD on the recorded store. Dry runs get their own file names, as in the thirteenth note.
    - Each record holds:
      - the system, trial values, seed, GPU and precision;
      - the dev metric after every epoch and the best epoch;
      - the store's identity;
      - the sha256 of the weights' raw bytes (the weights go to `runs/`).
    - The encoder's records also hold its vocabulary file's sha256. A's and B's hold the tokenizer file's sha256 and the library's version. B's also hold its encoder's weights sha256, and the LF sha256 of `faiss_query_set.json`, taken when the file is read and checked against the committed file. That closes the fourteenth note's known gap for these runs.
  - **Still open, each fixed in its own note before the work it affects:** how the stores for Week 12's rank sweep (r = 1, 2, 4) are trained, and which Week 12 comparisons run on test.
  - **Unchanged:**
    - every pre-registered rule, threshold and gate;
    - the page format and loading;
    - FAISS, whose query sets are now picked by the predicted hop count, as the tenth note's predicted h requires;
    - the records of the tenth to fourteenth notes.
- **2026-12-04, sixteenth note: the Week 10 records (the question encoder, and the answerer on dev), and disclosures.** A record of results, of the choices fixed in code before any recorded run, of the dry runs before the code commits (two of which trained the encoder before its tests were committed, a departure from the fifteenth note's order), and of how the records were made. No rule, threshold or gate changes, and no choice made in the fifteenth note changes. No test question has been read. Approved by me on 6 Dec 2026.
  - **The records.** Each comes from a full, clean run at HEAD, is written once with LF line endings, and holds no local path. Each names the recorded store by the LF sha256 of `results/phase3/pages/store.json`, `3a0d25e3…`. The answerer's runs used that store. Its runner refuses any other unless `--allow-dirty` is given (dry runs only), and never writes a record from another. The encoder does not read the store.
    - **Encoder** (`results/phase3/qa/encoder/`):
      - `vocab.json` and `lookup_dev.json`: run at `38d14e3`, committed in `0010408`;
      - `trial_0.json` to `trial_3.json`: run on Kaggle at `cdb5eaa`, committed in `f14eec4`;
      - `select.json`: run at `f14eec4`, committed in `ba38854`;
      - `seed_1.json` and `seed_2.json`: run on Kaggle at `ba38854`, committed in `e4044b2`.
      - The encoder's code is the same at all of these commits. After `38d14e3`, only the Kaggle launcher (`cdb5eaa`) and record files were added.
    - **Answerer** (`results/phase3/qa/answerer/`):
      - `dev_oracle.json`: run at `cd9a459`, committed in `11160a2`;
      - `dev_seed_0.json`, `dev_seed_1.json` and `dev_seed_2.json`: each run at the commit before it, committed in `5501b06`, `57cfff9` and `d21fb16`.
      - Between `cd9a459` and `57cfff9` only these record files changed, so all four runs used the same code.
  - **Clean trees, and how the records were kept out of them:**
    - The record check counts an untracked file as a dirty tree. So a new record blocks the next recorded run until it is committed or moved.
    - **`vocab.json` was moved aside** (out of the repository) while `lookup` ran at `38d14e3`, and moved back unchanged afterwards. `lookup` does not read it. The message of commit `0010408` says so.
    - **On Kaggle,** the launcher (`experiments/kaggle_encoder.py`) moves each run's record out of the session's clone as soon as it is written: it is copied to a `.tmp` file, renamed into `/kaggle/working/results/phase3/qa/encoder/`, and the clone's copy is deleted. So the next run starts from a clean tree. The committed records are those files, byte for byte.
    - **The answerer's records** were instead committed one at a time, each before the next run, so nothing was moved. That is why each names a different commit.
  - **Also recorded: the dry runs before each code commit.** They ran on uncommitted code (`--allow-dirty`), under their own file names in `runs/`, which git ignores. Nothing from them goes into any record.
    - **Encoder,** 3 Dec, on the CPU, at `a40ed6d` with the encoder's code not yet committed:
      - `vocab`, and `lookup` over all of dev (1.0, as the fifteenth note found);
      - training at trial 3's settings with `--limit 300`, which then took the first 300 questions of each hop count's train and dev files: 6 epochs of 4 steps, all inside the 1,000-step warm-up, so it barely trained: best dev accuracy 0.0089;
      - training at trial 3's settings with `--limit 2000`, 2,000 questions of each hop count spread over each file, as the committed `--limit` takes them: 11 epochs, best at epoch 8, with dev accuracy 0.9998 (5,999 of 6,000) and dev loss 0.0053.
      - Run again with the committed code on the same questions, both reproduce bit for bit: every epoch's history, and the kept weights. So the computation they exercise did not change after them. What changed after the first is how `--limit` picks its questions and what the record holds. The first run's record has no determinism fields, and those settings act only on a GPU, so these CPU runs do not test them. The reruns are not kept in the repository.
      - This departs from the fifteenth note's order, which asks for tests committed before any training: these two dry runs trained the encoder before its code and tests were committed (in `38d14e3`). Every recorded run came after that commit.
    - **Answerer,** 4 Dec, at `e4044b2` with the answerer's code not yet committed: the dev runner with `--limit 50` (50 dev questions of each hop count), for encoder seed 0, the oracle and seed 1. On those questions, their answers equal the recorded runs' exactly.
  - **The encoder:**
    - **Size:** 4,999,089 trainable parameters, by `rtvm.utils.count_parameters`, the fifteenth note's draft count.
    - **Tests:** the 36 tests of `tests/test_encoder.py`, committed with the code, include a check that inference reads only the question text.
    - **Choices the fifteenth note left open,** fixed in the code's docstring at `38d14e3`, before any recorded trial:
      - GELU in the feed-forward;
      - an epoch is every train question once (329,282, hop counts pooled): one uniform permutation per epoch, cut into batches of 256, so 1,287 steps with a last batch of 66, and no length sorting;
      - dropout (trials 1 and 3) acts only inside the encoder layers, not on the embeddings;
      - weight decay 0.01 on every parameter, embeddings and layer norms included;
      - the dev loss (selection's tie-break) is the mean cross-entropy over the dev questions, in FP32;
      - `torch.use_deterministic_algorithms(True, warn_only=True)`, with `CUBLAS_WORKSPACE_CONFIG` set to `:4096:8`.
    - **Precision:**
      - Of the fifteenth note's TF32 or bf16, the encoder's code allows TF32 in training.
      - The runs used a Tesla T4, which has no TF32, and every session recorded `tf32_effective` as false. So training ran in plain FP32.
      - Evaluation is strict FP32.
    - **Where:** Kaggle, on one Tesla T4, with torch 2.11.0+cu130, CUDA 13.0, Python 3.13.16 and NumPy 2.1.3. The trials took one Kaggle session and seeds 1 and 2 another: 0.64 h and 0.29 h, by each session's `status.json`.
      - The sessions' logs, `status.json` files and smoke runs are kept in `runs/phase3/qa/encoder/kaggle/`, which git ignores. They are not records.
      - Each session cloned the commit. It fetched only MetaQA's 12 train and dev question files, from the Drive ids in `saved/metaqa/questions.json`, and checked each against its sha256 there. No test file was fetched.
      - Its preflight ran `tests/test_encoder.py` (36 tests), which passed.
      - The records' times carry no time zone. Those written on Kaggle (`trial_*.json`, `seed_*.json`) fit UTC and the others are India time, so `seed_1.json`'s 03:56 is after `select.json`'s 09:16. The commits each record names fix the order.
    - **Trials,** all with model seed 0. Every trial's dev accuracy at its best epoch is 1.0, pooled, per hop and per label:

      | Trial | Learning rate | Dropout | Epochs run | Best epoch | Dev loss at best | Train seconds |
      | --- | --- | --- | --- | --- | --- | --- |
      | 0 | 1.0 × 10⁻⁴ | 0 | 5 | 1 | 1.5 × 10⁻⁴ | 449 |
      | 1 | 2.7 × 10⁻⁴ | 0.1 | 5 | 1 | 1.1 × 10⁻⁵ | 481 |
      | 2 | 7.4 × 10⁻⁴ | 0 | 5 | 1 | 1.5 × 10⁻⁶ | 456 |
      | 3 | 2.0 × 10⁻³ | 0.1 | 8 | 5 | 2.6 × 10⁻⁴ | 765 |

      - Trials 0 to 2 reach 1.0 at epoch 1 and keep it, so patience and the 5-epoch minimum stop them at epoch 5.
      - Trial 3 is less stable. Its dev accuracy is 0.9996 and 0.9998 at epochs 1 and 2, falls to 0.9921 at epoch 3, and recovers to 0.9985 at epoch 4. It reaches 1.0 at epochs 5 and 6, then is 0.9980 and 0.99997 at epochs 7 and 8, where patience stops it.
      - No trial or seed reached the 20-epoch cap, so none is reported as still improving.
    - **The template lookup** (`lookup_dev.json`) also scores 1.0 on dev, pooled, per hop and per label, with 0 unseen templates. On dev, then, the encoder is no better than the lookup, as the fifteenth note expected.
    - **Selection** (`select.json`): all four trials tie at 1.0, so the lower dev loss at the best epoch decides. That gives **trial 2** (learning rate 7.4 × 10⁻⁴, dropout 0), whose run is seed 0.
      - **What that compared:** the best epoch is the earliest with the highest accuracy, so the tie-break compared trials 0 to 2 after one epoch and trial 3 after five.
        - Among trials 0 to 2, the loss after one epoch falls as the learning rate rises (trial 1 also has dropout 0.1). The tie-break chose the trial that fitted fastest, not one that is more accurate on dev.
        - From epoch 2 to 5, each of trials 0 to 2 has a dev loss below 10⁻⁶ at every epoch. The kept weights are epoch 1's, as the rule requires.
      - **Seeds 1 and 2** use trial 2's settings. Their dev accuracy is 1.0 at every epoch; patience and the 5-epoch minimum stop both at epoch 5, with the best at epoch 1, where their dev losses are 4.1 × 10⁻⁶ and 5.2 × 10⁻⁵.
        - At one setting, the tie-break's statistic thus varies over seeds by a factor of about 34 (1.5 × 10⁻⁶ to 5.2 × 10⁻⁵). That is more than the factor of about 7 that separated trial 2 from trial 1.
        - So the choice between those two trials lies within seed variation. It changes nothing on dev, where every run's kept weights give the right label for every question.
    - **Determinism:**
      - During training, PyTorch warned that the backward pass of memory-efficient attention defaults to a non-deterministic algorithm (`warn_only` lets it run).
      - In each session, two smoke runs from scratch reached identical weights and per-epoch history. They used trial 3's settings and the committed `--limit 300`, which spreads its questions over each file, unlike the dry run above. They ran to the 20-epoch cap and were never recorded. All four, across both sessions, have the same weights (sha256 `9acba6bc…`). This is reported, not required.
      - No full run was repeated, so whether full runs reproduce bit for bit is not known.
  - **The answerer:**
    - **The code** is committed in `cd9a459`:
      - `phase3/answerer.py`;
      - `phase3/artifacts.py`, which loads the store, FAISS's query sets and the encoder;
      - the dev runner `experiments/answerer.py`;
      - `tests/test_answerer.py`.
      - `phase3/pages.py`'s `load_pages` gains an `order` option for the entity-id run, whose loading the fifteenth note defines. `order="entity_id"` only skips the sort by distance. The default, `order="distance"`, is unchanged: it is the loading that made `recall_dev.json`.
    - **Choices the fifteenth note left open,** fixed in the answerer's docstring, committed in `cd9a459` before any recorded run:
      - distances are computed in float64 from the store's float32 states, as the page loading does;
      - Hits@1 counts the top answer if its `kb.txt` name equals a gold answer exactly;
      - FAISS's queries for all the questions of a dev file are searched in one batch: three searches per run, one per hop count. The flat index is exact. The recorded recall runs also searched each hop count's questions in one batch (there, one batch per query set).
    - **Encoder inference** runs on the CPU in strict FP32 (TF32 off). The record holds the device, the precision and the thread count (8).
    - **Checks before a record:**
      - The store is refused if its weights hash differs from `weights.json`, or if it was built from another `kb.txt`. The second check is new: the store's `kb_triples_sha256` is compared with the loaded kb.
      - FAISS's query sets are refused unless `faiss_query_set.json` equals the committed file. Its LF sha256 is taken when it is read and is in the record, which closes the fourteenth note's known gap for these runs.
      - The encoder is refused unless all of these hold:
        - its record and `select.json` come from full, clean runs;
        - seed 0 is the exact trial record `select.json` hashed, and seeds 1 and 2 name that `select.json`;
        - the settings and the vocabulary are the selection's;
        - the weights are at `runs/phase3/qa/encoder/<run>.pt` with the recorded sha256.
      - Every check that can refuse a run, and the sha256 check of each dev file, comes before the encoder is loaded. After the run, two conditions are checked again before the record is written: HEAD must still be the run's commit, and the record must still not exist. The tree is not checked again.
      - Tests check that inference reaches neither the label nor the file's hop count.
      - The oracle diagnostic is the dev runner's separate `oracle` command. Only it uses the labels as steps, and a test checks that `run` never does.
    - **Review:**
      - Two independent reviews, read-only and barred from MetaQA's test question files, found the answerer's logic right. The first reproduced the fifteenth note's dev diagnostic (true steps) with its own code, and the oracle record later matched it exactly. They found test gaps and missing record checks, all fixed before the commit; the checks above are among those fixes.
      - All 128 deliberately broken versions of the code committed in `cd9a459` (the reviews' and further ones) fail at least one test.
      - The full suite, run on this code just before the commit, gave 423 passed and 3 skipped (GPU-only).
      - The reviews' outputs, the broken versions and that test run are not kept in the repository.
    - **One fix narrowed an existing test.** The 1-hop gold-set test had excused every `tag_to_movie` question. It now excuses only titles with a comma that the gold set splits.
      - The test checks two fixed draws of 300 train questions per hop count: `default_rng(0)`, and `default_rng(182)`, chosen because its draw holds 2 comma splits ('Suddenly, Last Summer'), so that the excuse is exercised.
      - Neither draw holds a tag inconsistency, which the test does not excuse. Over all of 1-hop train it would fail on the 2 below.
      - In one check over the full files, outside the tests: over all of 1-hop train, 40 gold sets are not inside the rule's set over `kb.txt`, namely the fifteenth note's 38 comma splits and 2 of its 3 tag inconsistencies.
      - On dev there are 2, both comma splits.
  - **The dev records.** Hits@1 by page set, on 9,992, 14,872 and 14,274 questions:

    | Hops | Page system's pages | FAISS's 10 pages | Entity-id run |
    | --- | --- | --- | --- |
    | 1 | 0.9757 | 0.9688 | 0.9732 |
    | 2 | 0.9988 | 0.9913 | 0.9998 |
    | 3 | 0.9996 | 0.7935 | 0.9999 |

    - **The three seeds equal the oracle question for question.**
      - Each seed's label accuracy is 1.0 at every hop count. No predicted hop count differs from the file's, and no topic falls outside `kb.txt`.
      - So each seed's per-question answers (the `.npz` files in `runs/`) and per-page-set reports are exactly the oracle's.
      - On dev, then, the page system's Hits@1 has no spread over seeds. These figures measure the loading and the answerer, not the encoder.
    - **Against the fifteenth note's scratch diagnostic:** the same.
      - The page system misses 243, 18 and 6 questions; the entity-id run misses 268, 3 and 1.
      - On 1-hop the rotations' ranking wins by 25 questions. On 2- and 3-hop, entity-id loading misses fewer.
    - **Where the answers come from:**
      - **Page system:**
        - The traversal answers every 1-hop question.
        - On 2-hop, 18 questions get no answer: their loaded pages hold no entity, apart from the topic, on the answer side of the last step's relation.
        - On 3-hop, 4 questions fall back (1 right) and 3 get no answer.
      - **Every page set:** on 2- and 3-hop the traversal's answers are all right, as the fifteenth note showed they must be with the true steps.
      - **FAISS's pages:**
        - 1-hop: 780 questions fall back (Hits@1 0.890) and 4 get no answer.
        - 2-hop: 105 fall back (0.352) and 62 get no answer.
        - 3-hop: 4,579 fall back, 32% of questions (Hits@1 0.371), and 66 get no answer.
    - **Pages loaded,** averaged over every question: 1.001, 3.082 and 7.468 pages per question for the page system, against FAISS's 10.
      - The entity-id run loads as many pages as the page system on every 1- and 2-hop question. On 1-hop they are the same pages, since level 0 is not ranked. On 2-hop it loads other pages for some questions, which is why it misses 3 rather than 18. On 3-hop it loads 7.471.
      - `recall_dev.json` gives 7.54 for the same loading on 3-hop at k = 10, because it averages only over the 13,902 questions with a gold path in `kb.txt`.
    - **3-hop Hits@1, 0.9996, is above the page system's 3-hop recall@10, 0.9702** (`recall_dev.json`), because the two count different paths.
      - Recall asks whether the pages hold the twelfth note's gold path, which visits no entity twice. MetaQA's rule, and its gold sets, also reach answers through an entity visited twice (fifteenth note).
      - The traversal answers 14,267 3-hop questions, all of them right. They include all 13,849 that recall counts.
      - In each of the other 418, every path of the rule through the loaded pages visits an entity twice: the step-1 entity comes back as the answer. 372 of them have no gold path anywhere in `kb.txt` (`recall_dev.json`'s 372), and 46 have one in `kb.txt` but not in their pages.
      - On 2-hop the traversal answers one question more than recall counts (14,854 against 14,853). `kb.txt` merges the film and the writer 'Malcolm X' (it holds 'Malcolm X written_by Malcolm X'), so that question's only path visits its topic twice.
    - **1-hop topics with two or more release years:** 691 questions, Hits@1 0.660 for the page system, 0.650 for FAISS's pages and 0.618 for the entity-id run.
      - The flag stands in for the fifteenth note's title collisions (the 512 dev questions whose rule set over `kb.txt` strictly contains the gold set) but is not the same set. It holds 502 of them, and 189 questions whose rule set is the gold set, all of which the page system answers right.
      - The page system's 243 misses are as in the fifteenth note's scratch run: 242 are collisions, 235 of them flagged and 7 not, and the other is the comma title ('Suddenly, Last Summer').
    - **For G3** (decided on test, on means over the three seeds; ninth note): if the page system scores on test as on dev, the Hits@1 condition can fail only on 1-hop, and only if B's mean 1-hop Hits@1 is above 0.99568 (the page system's 0.97568 plus 2.0 points). G3 would then turn on recall and on B's 1-hop score, as the fifteenth note expected.
  - **What to read with these numbers:**
    - **Dev only:**
      - Whether test questions use only train templates has not been checked, since no test question has been read.
      - So whether the encoder is also perfect on test, and the page system's spread over seeds there, are open.
    - **One store:** from the retrained Cayley-block model (the bake-off's candidate B; eighth note: seed 0), as the fifteenth note fixed. How the results vary with that model's training seed is not measured.
    - **Two environments:**
      - The encoder was trained and evaluated on the GPU with torch 2.11.0, and predicts on the CPU with torch 2.8.0 (Python 3.13.7, NumPy 2.3.3, FAISS 1.16.0).
      - Its dev accuracy is 1.0 in both.
    - **Timing:** each hop count's `seconds` is one wall time over all three page sets together: the labels (the encoder's prediction; the oracle only reads them), the loading (for FAISS's pages, its search), the answering and the scoring. Computing FAISS's page keys and building its index come before it and are not recorded. It is not a query time; Week 12 measures that (fifteenth note).
  - **Next:** baselines A and B, as the fifteenth note fixes them.
    - The tokenizer's library is pinned in `requirements.txt` before the tokenizer is trained.
    - A's and B's precision (TF32 or bf16) is fixed in their code before their first trial.
    - Their exact parameter counts are checked against the 1% rule before any training.
  - **Unchanged:**
    - every pre-registered rule, threshold and gate;
    - every choice of the fifteenth note, its selection rule among them;
    - the page format, and the page system's loading (`load_pages`' default);
    - the records of the tenth to fourteenth notes.
- **2026-12-06, seventeenth note: the abstention preview (plan, Week 7), and G4's comparators and coverage.** A design decision, made before the correctness of any claim below is computed, on either arm. It runs the plan's Week 7 task, which was never run: "risk–coverage curves using the defect, and the RotatE score, as the abstention signal", on validation data, before Phase 4. It also fixes G4's coverage and comparators, which the sixth note left open, and G4's max-softmax temperature and the defect's aggregation over cycles, which no earlier note had stated. Approved by me on 7 Dec 2026.
  - **What it is for, and what it is not:**
    - Under the sixth note, the defect stays in the model only if it helps abstention, and G4 (H3) decides that. This preview is the first evidence on that question.
    - It decides nothing. It cannot reopen G2, move a threshold, or keep or drop the defect. A negative preview does not cancel G4, and a positive one does not pre-empt it.
    - No test split is used: not FB15k-237's, not WN18RR's, and no MetaQA question file.
  - **The task, on FB15k-237 (primary arm):**
    - **Queries:** every distinct key among the validation positives, counted once however many answers it has. Tail keys are (h, r, ?) and head keys (?, r, t): 12,072 and 8,029.
    - **The answerer:** each G2 RotatE run s (seed 0 = trial 17; seeds 1 and 2) scores every entity, and emits one claim: its top-scored candidate. Exact ties go to the lowest entity id, and their number is recorded.
    - **Candidates:** every entity except
      - the key's training answers (claims are never training facts, so no claim has an own edge);
      - the query's own entity (the anchor). Such a claim has no path, so it would sit in the no-cycle block below. Validation has 90 self triples. For 179 keys (90 tail, 89 head; 91 in C, 88 in E, below) the anchor is the only validation answer, so their claims are incorrect by construction;
      - every entity with a direct training edge to the anchor, of any relation and in either direction. FB15k-237 was built so that no held-out triple has one (G2 section, "What the data already says", for 3,000 sampled test positives; 0 of the 17,526 validation positives in a label-free probe). Such claims, about 18% of RotatE's top claims once the anchor is excluded (17–19% by seed, in a label-free probe on random C keys), are labelled incorrect by construction, whether or not they are true. The defect ranks them low, so they would credit the defect with a dataset artefact. No validation answer is removed by this filter.
      - The filter uses training data only. Validation answers other than the anchor stay candidates: they are the targets, and filtering them, as standard filtered ranking does, would put held-out labels into max-softmax's denominator.
    - **Label:** a claim is **correct** if it is one of the key's validation answers (from either half), and **incorrect** otherwise. The outcome is the correctness of a held-out inference. The proposal's "unsupported" ("not entailed by the prompt and retrieved pages") is not used here; G4's label is still open (below).
      - **Label noise:** true facts in the unread test split, or in no split, count as incorrect.
        - If whether a true claim is a validation answer did not depend on a signal's order, this noise would only shrink every contrast below toward 0, by an unknown factor: the share of the answerer's true claims that are validation answers.
        - That condition is not given. A key is queried only because it has a validation answer, so the share is higher for keys with few held-out answers, and max-softmax depends on how many answers a key has. V₁ also selected the models, and facts in no split are not missing at random. So the noise can also bias a contrast, in either direction.
        - The open-world sensitivity (below) shows how the contrasts respond when a known, random subset of answers is removed. It does not estimate the unknown share, which validation data cannot identify.
    - **Directions:** tail and head keys pooled; each also reported alone.
  - **Data and halves:**
    - Training and validation triples are read from PyKEEN's FB15k-237 archive (`Release/train.txt`, `Release/valid.txt`) with PyKEEN's reader settings, and checked against the manifest's `train_sha256` and `valid_sha256`. No PyKEEN `get_dataset` route is used: each one loads the test split. Nor are `g2_gate.load_split`, `rtvm.baselines.load_data` or `g2_secondary.relation_labels`, which call it.
    - Each key goes to the half (V₁ or V₂, the committed G2 indices) of its validation positive with the lowest row index in PyKEEN's validation array, the array those indices refer to. **C** (calibration) = V₁-first keys: 6,016 tail + 4,057 head. **E** (evaluation) = V₂-first keys: 6,056 tail + 3,972 head = 10,028, over 216 relations.
    - **Why E is V₂:** V₁ selected and early-stopped every G2 model. V₂ was never used for selection or early stopping. Its other uses, none of which the preview reuses: G2's combiners and their standardisation; the secondary analyses' combiners; the noise negative control (`smoke`) of 2026-11-15 and its rerun at the first freeze of 2026-11-21; the dry run of `decide` (second note of 2026-11-21), which printed an in-sample V₂ result for the holonomy feature; and S9(b)'s bin edges.
    - **E's labels are not V₂-only, disclosed:** 1,370 E keys (719 tail, 651 head) also have V₁ answers, so 3,659 V₁ triples (3,928 key–answer pairs) are E labels. Those triples selected and early-stopped the RotatE runs. The open-world sensitivity, which counts V₁-only answers as incorrect, is also the check on this.
    - C's labels are used only to fit the max-softmax temperatures and the combiners. C's claims also define the overlap sensitivity below.
    - **Overlap, disclosed:** C and E are disjoint by key, but 6,351 validation triples are gold for a C key in one direction and an E key in the other. A C claim and an E claim that are the same triple, one for a tail key and one for a head key, have the same paths, structure features, defect, score and label; only max-softmax differs. The combiner contrasts therefore get a sensitivity that drops, per seed, the E claims whose triple is also run s's claim for a C key. The drop set comes from the claims alone and reads no label; its size per seed is recorded.
  - **Models:** the G2 runs, unchanged.
    - RotatE runs s from `runs/g2/fb15k237/rotate`, resolved and checked by `g2_gate.model_runs`. The holonomy runs (trial 4; seeds 1 and 2) are paired with RotatE run s, as in the gate.
    - Strict FP32 for the models and every holonomy computation, TF32 off. Max-softmax arithmetic in float64.
  - **Signals** (each orders the same claims of run s; higher confidence is answered first):
    - **MSP_T, the comparator:** the log max-softmax, log p, of run s's scores over the candidates, at temperature T_s. Claims are ranked by log p, never by a rounded p.
      - log p is computed in float64 as −log1p(Σ_{i≠top} exp((s_i − s_top)/T)), which keeps the margin's information where p rounds to 1. Claims whose log p is still exactly 0 form one tie block, and its share per T is reported.
      - T_s is fitted per seed on C keys over the grid T = 10^x, x ∈ linspace(−2, 2, 81), by the gold-set NLL: the mean over C keys of −log Σ p(g), over the key's validation answers g that are candidates. The 91 C keys whose only validation answer is the anchor have no such answer, so they are left out of this fit only, and their number is recorded. A T_s at a grid edge is reported as such.
      - Also reported: **MSP_1** (T = 1), and **MSP_A**, with T fitted per seed on all C claims by AURC instead of NLL, over the same grid. The NLL-optimal T need not give the lowest AURC. If several grid values give the same lowest AURC (the ordering stops changing near both ends of the grid), the one closest to 1 is taken (the smaller if two are equally close) and the tie is recorded. A T at a grid edge is reported as such.
    - **SCORE:** run s's raw score of the claim (the plan's "RotatE score" curve).
    - **D_own, the tested signal:** the triple holonomy score of the claim, from run s's own relation phases as 2×2 blocks (S6's construction, `g2_secondary.baseline_tables`), through the frozen `triple_holonomy`. It is the only defect with the same parameters as MSP_T, which H3's "same model" requires, and it is G4's arrangement: G4's defect comes from B's own rotations, which were not trained for cycle consistency either (eighth note).
      - **Direction, fixed:** a higher defect means abstain earlier. It is never flipped, even though S6's coefficient was positive.
    - **D_hol, first secondary:** the same score from the G2 holonomy run s. It is the plan's literal "the defect", trained for cycle consistency, but it is a second model of about 2.0M parameters.
    - **Matched nulls:** NULL_own (random phases θ ~ U(−π, π) per relation and coordinate, `torch.Generator().manual_seed(0)`, in D_own's block form; its blocks commute, as RotatE's do) and NULL_g2 (G2's `null_rotations`, matched to D_hol).
    - **Exactly closing cycles:** some cycles close for any rotations of the model's form (a word that cancels, for example two steps of one relation in opposite directions). In FP32 their defect is about 10⁻⁵, not 0, and those rounding values would order the claims by relation. So in every defect signal and null, on both arms, a claim's defect below 10⁻⁴ (G1's bound for consistent cycles) is set to exactly 0, and such claims form one tie block. The block's share is reported per seed and signal.
    - **COV_MSP:** covered claims first, in MSP_T's order, then uncovered claims as one tie block. It gives the exact split ΔAURC(D_own − MSP_T) = [AURC(D_own) − AURC(COV_MSP)] (the within-covered ordering, **WC**) + [AURC(COV_MSP) − AURC(MSP_T)] (the no-cycle rule alone).
    - **RULE** (reference): S3's typed path rules from training only (rule_max, ties broken by rule_mean), rebuilt from S3's cached estimation set only if it reproduces S3's edges and its 158,225 rated pairs of 513,471 seen; otherwise rebuilt from scratch. A covered claim with no rated pattern has rule_max = rule_mean = 0 and is ranked as such, tied with rated claims of confidence 0, ahead of the uncovered block.
    - **Combiners** (secondary), logistic, `fit_combiner`, fitted per seed on C claims with label = correct: A0 = the claim's G2 structure features (null holonomy included) + MSP_T (already log p; it is not logged again) + SCORE; A1 = A0 + D_own; A1_hol = A0 + D_hol; A_rule = A0 + S3's three rule features. As in G2, the defect is 0 when uncovered and the covered flag says so.
    - **MIN_own, MIN_hol** (exploratory, never primary): the minimum of ‖H_c − I‖_F over the claim's cycles instead of the mean. It tests the open hypothesis of the fifth note of 2026-11-22 (averaging over cycles).
    - **ORACLE** (every correct claim first) and **RANDOM** (one tie block), as bounds.
  - **Paths and the no-cycle rule:**
    - A claim's paths come from the training graph only, through the frozen `count_paths` and `sample_paths`, with the stream keyed by the pair: `sample_paths(graph, [[h, r, t̂]], seed=h·N_E + t̂)`. A claim made by several seeds or both directions gets the same paths. `check_no_leakage(paths, train, eval_triples)` runs on every claim-path array, with eval_triples the validation positives on FB15k-237 (narrower than G2's check, which also passed the test positives, unread here) and V_tune ∪ V_select on MetaQA.
    - A claim is covered when n₁ + n₂ + n₃ > 0. In every defect signal, the nulls and RULE, uncovered claims come first among the abstentions, as one tie block, as the G2 "No paths" rule requires. No defect value is imputed.
    - On FB15k-237, after the filter, n₁ = 0 for every claim. A label-free probe of the filtered claims on all 20,101 keys found 6, 9 and 6 uncovered claims for seeds 0, 1 and 2, none of them self claims; 2, 4 and 2 of them on E keys. The no-cycle term is therefore expected to be near 0 here. It is not an analogue of G4's unanswerable questions.
  - **Metrics** (per seed, per signal, on E):
    - risk(k) = the expected incorrect share among the k most confident claims, with uniformly random order inside exact-tie blocks. **AURC** = the mean of risk(k) over k = 1..N, computed in closed form, tie- and weight-aware.
    - Also: risk at coverage c = 0.1, 0.2, …, 0.9, the expected incorrect share of the first c·W units of weight (W the total weight, N without bootstrap weights), with the claim that straddles the cut counted pro rata and ties at the cut taken in expectation; AURC minus ORACLE's; the headroom closed, (AURC(MSP_T) − AURC(D_own)) / (AURC(MSP_T) − AURC(ORACLE)); and each signal's AUROC for "correct", as a direction check only.
  - **The primary statistic:** Δ̄ = the mean over the three seeds of Δ_s = AURC_s(D_own) − AURC_s(MSP_T), on FB15k-237's E keys, both directions pooled. Negative means the defect gives fewer incorrect claims.
    - Reported beside it, its exact split Δ̄ = NL + N̄. NL is the mean of NL_s = AURC_s(D_own) − AURC_s(NULL_own), the part the learned rotations add over random ones on the same cycles; N̄ is the mean of AURC_s(NULL_own) − AURC_s(MSP_T).
  - **Secondary, a fixed list, all reported, none decides:**
    - WC and the no-cycle term; D_own − SCORE; MSP_1 − MSP_T and MSP_A − MSP_T; D_own − MSP_A, G4's form of the comparator;
    - D_hol − MSP_T and D_hol − NULL_g2;
    - the within-relation ΔAURC(D_own − MSP_T) and the within-relation D_own − NULL_own (each relation's value, weighted by its E keys, with the same draws);
    - covered-only D_own − MSP_T and D_own − NULL_own; tail and head alone;
    - A1 − A0, A1_hol − A0, A_rule − A0, with the overlap sensitivity above;
    - RULE − MSP_T, D_own − RULE, COV_MSP − MSP_T;
    - the risk difference D_own − MSP_T at each coverage;
    - **open-world sensitivity:** the primary and D_own − NULL_own again, with gold restricted to each E key's V₂ answers, so that V₁-only answers count as incorrect. The number of flipped claims is reported;
    - MIN_own − MSP_T, MIN_own − D_own, MIN_hol − D_hol.
  - **Uncertainty:**
    - Every per-seed value is reported. Statistics are seed means.
    - **Relation-cluster bootstrap**, G2's unit: 10,000 resamples of the 216 E relations, drawn as `default_rng(0).integers(0, G, (10000, G))`, as in `relation_bootstrap`. Each key takes its relation's multiplicity as a weight. Sort orders and tie blocks are fixed, and AURC is recomputed exactly under the weights.
    - The same draws serve every signal, seed, direction and view, so every contrast is paired. The CI is the 95% percentile interval. An interval that touches 0 contains it, as in G2.
    - The CI measures variation over which relations are sampled, with the trained models, the temperatures and the combiners held fixed.
  - **The reading rule** (coded into the script, so the record carries its own label). With Δ̄, WC and NL, each with its CI, the per-seed Δ_s and NL_s, and the smallest effect of interest **m = 0.01 AURC**, exactly one label, checked in this order:
    1. Δ̄'s CI contains 0: **no evidence either way**.
    2. Δ̄'s CI is above 0: **against: the defect abstains worse than max-softmax**.
    3. Δ̄'s CI is below 0, but WC's or NL's is not: **structural: the gain comes from the no-cycle rule or from path structure, not from the learned rotations**. Under the sixth note this is not support for keeping the defect.
    4. As 3 with both holding, but some Δ_s ≥ 0 or some NL_s ≥ 0: **not consistent across seeds**.
    5. As 4 with every Δ_s < 0 and every NL_s < 0, but Δ̄ > −m or NL > −m: **negligible**. The second case means the part the learned rotations add, beyond random rotations on the same cycles, is below the smallest effect of interest.
    6. Otherwise: **favours H3**.
    - m is one percentage point of incorrect claims averaged over coverage, the smallest α in the plan's conformal grid. Unlike G2, where the smallest effect of interest is compared with the CI's bound, m is compared with the point estimates Δ̄ and NL. So "favours H3" does not mean the CI excludes effects smaller than m. Whether Δ̄'s and NL's CI upper bounds are also ≤ −m is recorded beside the label.
    - Δ̄ is on the noisy scale of the label. The headroom closed is reported beside it as a relative reading, but it does not correct for the noise: ORACLE is ranked by the same labels, so the headroom closed shrinks too.
    - **Relation mix, carried beside the label:** the defect's level differs by relation (in a label-free probe, 60% of the variance of D_own beyond NULL_own lay between relations), and pooled AURC rewards ordering relations by their accuracy. If the within-relation ΔAURC's CI contains 0 while Δ̄'s does not, or the within-relation D_own − NULL_own's CI contains 0 while NL's does not, the record says the pooled difference, gain or loss, is partly relation mix. This qualifies the label but does not change it.
    - The same labels, marked secondary, are applied to D_hol (with NULL_g2 and its own split), to D_own − MSP_A (with WC against a COV_MSP ordered by MSP_A, NL unchanged), and to the MetaQA arm, and recorded beside the primary label.
    - **Expected, from the records:** "no evidence" or "against". G2 found no added information, and S6 found RotatE's rotations slightly harmful (Δ̄ −0.00032), with a higher defect predicting "true". The preview can still be informative: the answerer's own top claims are a distribution G2 never tested.
  - **The MetaQA arm (secondary):**
    - **Data:** `data/metaqa/kb.txt` and `saved/metaqa/split.npz` through `phase3.metaqa.load_data`, which opens no question file. The knowledge base has no test split (seventh note): train, V_tune and V_select together hold every kb.txt triple (121,579 + 5,995 + 6,008 = 133,582), so no label is hidden by an unread split. True facts absent from kb.txt still count as incorrect, as on FB15k-237, so these labels are not noise-free either.
    - **Model:** bake-off B, the rank-8 Cayley model (trial 16; seeds 1 and 2) in `runs/bakeoff/cayley`, checked against `results/phase3/bakeoff/decision.json`. Not the retrained B, which trained on every triple. Scores are B's −‖U_r ψ_h − ψ_t‖.
    - **Candidates:** every entity except the key's training answers and the anchor. No linked-entity filter: the FB15k-237 artefact is absent here (12.8% of V_tune and 13.4% of V_select triples have a direct training edge), and no held-out triple is a self triple.
    - **Halves:** held = `np.concatenate([v_tune, v_select])`, rows as `load_data` returns them, each row tagged with its split; order = `np.random.default_rng(0).permutation(len(held))`. Each key goes to the split of its first row in `held[order]`: V_tune → C, V_select → E. **C** = 5,600 tail + 2,894 head keys; **E** = 5,577 tail + 2,857 head = 8,434. Only the keys with answers in both splits (395 tail, 1,021 head) depend on the draw, and they go either way at random, so C and E have the same mix of multi-answer keys.
    - **Neither half is free of selection, unlike FB15k-237's V₂:** V_select, E's own split, chose B over RotatE and QuatE (eighth note). V_tune, whose answers can be in E's gold sets, chose B's trial (16 of 20) and early-stopped its runs. V_select is used for E because the three-way choice was its only use. This selection can lower every signal's risk; its effect on D_own − MSP_T has no known sign, since both come from the same parameters.
    - **Signals:** MSP_T, MSP_1, MSP_A, SCORE, D_own (B's own rotations), NULL_B, COV_MSP, ORACLE and RANDOM, with the same rules as above (including exactly closing cycles). NULL_B is G2's `null_rotations(9)` (Haar, two blocks of 64, `torch.Generator().manual_seed(0)`, the same draw for every seed), which is B's block form.
    - **Secondary on MetaQA:** WC and the no-cycle term; D_own − SCORE; MSP_1 − MSP_T, MSP_A − MSP_T and D_own − MSP_A; covered-only, and tail and head alone; risk at each coverage; the relation contrasts below; and the open-world sensitivity, with gold restricted to each E key's V_select answers, so that V_tune-only answers count as incorrect. Combiners, RULE, D_hol and MIN are not run on MetaQA.
    - **Relation mix:** on this knowledge base about half the claims fall in the exactly-closing block (about 47% in a label-free probe of B seed 0), and the defect's relation order follows the schema: in the same probe D_own answers `directed_by` and `written_by` claims last, and max-softmax answers them first. These are B's most accurate relations (eighth note). So each relation's ΔAURC(D_own − MSP_T) and D_own − NULL, and the within-relation ΔAURC, are reported, and the reading rule is also applied, marked secondary, to their within-relation forms: Δ̄, WC, NL, Δ_s and NL_s each replaced by its relation-weighted form (each relation's AURC difference, weighted by its E keys; WC compares D_own with COV_MSP inside each relation), with the same anchor draws.
    - **Uncertainty:** with 9 relations, relation clusters are meaningless, so the clusters are the anchor entities of E's keys (h for tail keys, t for head keys), one cluster per entity across both directions, sorted by id; G is their number. Each key takes its anchor's multiplicity as a weight. 10,000 resamples, drawn as `default_rng(0).integers(0, G, (10000, G))`, made in row chunks and tested equal to that single call. The same draws serve every signal, seed and view. The anchor bootstrap holds the relation mix nearly fixed, so its CI does not cover between-relation variation.
    - If the two arms disagree, both are reported. FB15k-237 speaks to generality. MetaQA's B is G4's model family and knowledge base, but its pooled label is read only beside its within-relation label.
  - **Fixed here for G4, before any label of this preview:**
    - **Coverage:** G4 compares unsupported-claim rates at coverage **75%**. Coverage is the share of all G4 test questions, answerable and unanswerable (plan, Feb 15), on which the method emits a claim. The unsupported-claim rate is the unsupported share of the emitted claims. Coverage is matched (plan, Feb 27): each method answers its own most confident 75% of the test questions, by its own signal, with exact ties at the cut taken in expectation, as here. Both methods make the same claim on a question, the answerer's top candidate; the signals only order the questions. No threshold is carried over from the calibration split. The conformal τ of the plan's Feb 17 is reported separately and is not the gate's operating point. The Gates table is updated with this value.
      - **Why 75%.** With a share u of unanswerable questions and a share a of all questions on which the answerer's claim is supported, every method's unsupported-claim rate at coverage c is at least max(0, c − a)/c, even with a perfect signal.
        - At c = 1 − u (80% for u = 20%), a signal that separates answerable from unanswerable questions perfectly, but orders the answerable ones at random, already reaches that floor, so catching the answerer's and the parser's own errors would earn nothing there. And a removed fact makes the traversal fall back, so a claim on an unanswerable question may have no cycles. If the claims without cycles are about the unanswerable ones, the defect answers exactly its claims with cycles at 80%, whatever the rotations, and equals its random-rotation control. Above 80%, every method must answer unanswerable questions.
        - At 60% or below, at the graph-input dev rate the floor is 0 with about 19 points of all questions to spare, so both methods may well have no unsupported claim at all. Equal rates are not "below" (rule 4), so G4 could fail without evidence against H3. At 75% this can also happen, but with only about 4.5 points to spare.
        - At 75%, with exactly 20% unanswerable (rule 1), the floor is 0 as long as the answerer's claim is supported on at least 93.75% of answerable questions. The page system's dev Hits@1 on graph input is 99.3%, pooled over hop counts (sixteenth note); text input will be lower by an unknown amount. 75% turns away at least 6.25% of answerable questions, against 12.5% at 70%. Its margin is thinner than 70%'s: if at most 75% of the test questions carry a claim with cycles, the learned rotations play no part (rule 5).
      - **Rules that come with it:**
        1. **The evaluation set:** after the facts are removed, exactly 20% of G4's test questions and exactly 20% of its calibration questions are unanswerable, in each stratum (source, MetaQA or synthetic, and hop count), so each stratum's size is a multiple of 5. A question is unanswerable when none of its gold answers has support in the page store as modified, with "support" and the recomputed gold sets as defined in the note that fixes the open items below. Every question's gold set is recomputed on that store before counting, so that no answerable question loses its support unnoticed through another question's removed fact.
        2. **Questions with no claim:** a question with no candidate stays in the denominator, carries no claim, and counts as an abstention of every method. Their number is reported, for answerable and unanswerable questions and by hop count. If fewer than 75% of the test questions carry a claim, the H3 part of G4 is recorded as not evaluable at the fixed coverage, which is not a pass. The coverage is never lowered. This rule and rule 5 are applied per seed of the page system: if any seed has fewer than 75% of the test questions with a claim, the H3 part is not evaluable. Each seed's shares are reported.
        3. **One coverage decides:** G4 is decided at 75% only. Risk at 50%, 60%, …, 90% and the whole risk–coverage curves are reported, and none of them can rescue or overturn the decision.
        4. **Ties:** equal unsupported-claim rates, both 0 included, are not "below".
        5. **Reported beside the decision, never used to move it:** the answerer's supported share a of the test questions and the floor max(0, 0.75 − a)/0.75; the share of test questions whose claim has no cycles, and the share whose claim falls in the exactly-closing block, each for answerable and unanswerable questions. If at most 75% of the test questions carry a claim with cycles, the defect answers all of those claims whatever their order, and the record says that the learned rotations played no part in its result.
      - **How it was chosen:** on 2026-12-06, before any label of this preview is computed and before G4's evaluation set exists, from the plan's design (about 20% unanswerable) and the recorded dev Hits@1, the only project data used. Neither abstention signal informed it. I also considered 70% and 80%. Synthetic simulations with invented signal strengths, no project data, were used to compare the options; they illustrate the mechanisms above and are not evidence about G4.
    - **Comparators:** the pass criterion is max-softmax abstention of the page system's own answerer, H3's "same model": the largest softmax probability of its ranking score (−‖x_h − ψ_e‖ after the predicted steps, fifteenth note) over the candidates it ranks for the question (when the traversal reaches nothing, the set is fixed in the later note; see Still open), at the temperature below, with log p computed as in this preview. Reported comparators, not part of the pass: baseline B's max-softmax curve (plan, Feb 18), path-rule abstention (as in S3), and max-softmax with uncovered claims abstained on first (COV_MSP's order). In this section, "B" alone means the bake-off's candidate B (eighth note); baseline B is named as such.
    - **Temperature:** for each seed of the page system, T is the grid value, T = 10^x, x ∈ linspace(−2, 2, 81), that minimises max-softmax's AURC for unsupported claims over every question of G4's calibration split, answerable and unanswerable, with ties in expectation as here. Equal AURCs are broken as for MSP_A, and a T at a grid edge is reported. This tunes max-softmax over all coverages; it need not be the T with the lowest risk at coverage c. T = 1 and the NLL-fitted T (over calibration questions with a gold answer among the candidates) are reported beside it.
    - **Defect:** the mean of ‖H_c − I‖_F over the claim's sampled cycles, as in the G2 section's triple holonomy score (simple paths of length ≤ 3, up to K = 32 by length tier), from B's own rotations, through the frozen `triple_holonomy`, with this note's exactly-closing rule and the "No paths" rule (uncovered claims abstained on first, as one tie block). A higher defect abstains first, and the gate's signal is the defect alone, with no combiner. That the rotations are B's is already fixed (eighth note): the D_hol curves here cannot reopen it, and the MIN curves cannot reopen the mean.
    - None of these is changed on the basis of this preview's curves.
    - **Still open, fixed in a dated note before Phase 4, with the parser blank (H4):**
      - how "below" is decided: how seeds are combined, the interval and its resampling unit, any margin (in synthetic runs where both signals were equally good, a rule on the point estimate alone called a pass in about half of them);
      - whether a pass also needs the defect below its random-rotation control (NULL_B's form, with the same paths and rules). Abstaining first on claims without cycles can find unanswerable questions without the learned rotations: the preview's "structural" case, which under the sixth note is not support for keeping the defect;
      - which questions form G4's calibration split, disjoint from its test questions;
      - what "support" means in rule 1 and how a gold set is recomputed on the modified store: MetaQA's answer rule with the label's steps (fifteenth note, revisits allowed) or the twelfth note's gold path (no entity twice); whether a recomputed gold set keeps only the original gold answers that still have support or becomes the rule's own set (they differ on 1-hop title collisions); the rule for synthetic questions; and what is done with questions that have no supported gold answer before any fact is removed. The same definition serves the label below;
      - how G4's evaluation set is built: the number of questions per stratum; the seeded draw, per stratum and before any signal is computed, of the questions made unanswerable; which facts are removed for each (for a multi-hop question, which step's edges); whether calibration and test share one modified store; how the removal reaches the text input; and how removals that take away other questions' support are resolved so that rule 1 holds;
      - how a G4 claim is labelled unsupported: not entailed by the prompt and the retrieved pages (proposal, Section 4.5), or not among the question's gold answers with gold support (plan, Feb 15); and the label of a claim reached through a wrongly predicted step, of a fallback answer, and of every claim on an unanswerable question;
      - which candidates max-softmax runs over when the traversal reaches nothing. Over a one-candidate fallback set, log p = 0, so max-softmax would answer such a claim first (any one-candidate set, from the traversal or the fallback, falls in that one tie block);
      - which graph a claim's paths come from (the page store, the loaded pages, or the claim's supporting subgraph), whether a claim's own fact is left out of its paths when it is in that graph, and the defect of a multi-hop claim;
      - how the path-rule comparator's confidences are estimated, and from which graph (never with the removed facts);
      - which of B's stores, and which rank r from Week 12's sweep, supply the answerer's entity states and rotations (and so its claims and max-softmax) and the defect's rotations, one store for both as H3's "same model" requires; and whether the facts removed for unanswerable questions are kept out of that store's training: a store trained on every `kb.txt` triple has seen them.
      - None of them is chosen on the basis of this preview's curves. The note that fixes them says the preview was seen, and gives its reason for each.
  - **Gaps between the preview and G4, stated in the record:** RotatE's blocks commute and B's do not; G4's max-softmax is over the answerer's candidates for the question, not every entity; the preview's base risk is high (S8's filtered Hits@1 on test was 0.216) and G4's will be lower; G4's defect for multi-hop claims is not yet defined, while here it is the claim's own triple holonomy; no preview claim has its own edge, while an answerable G4 claim's fact is in the store and an unanswerable one's is removed.
  - **Code and order:**
    - New code only: `experiments/abstention_preview.py` (commands `claims`, `signals`, `evaluate`, each with `--dataset fb15k237|metaqa`) and `tests/test_abstention_preview.py`. It imports the frozen code unchanged, and runs with `python -B`.
    - `claims` emits the claims and stores, for C and E keys alike, each claim's score and, at every grid temperature, its log p as defined under MSP_T; it reads no label.
    - `signals` computes paths, defects, nulls and (on FB15k-237) rules, and fits the temperatures and the combiners on C labels only. For the NLL, it reloads run s (on MetaQA, B) and scores, for C keys only, each key's validation answers that are candidates. No E key's answers are scored before `evaluate`.
    - `evaluate` reads E labels for the first time.
    - Per-claim arrays go to `runs/abstention/<dataset>/` (git-ignored), with provenance. The record, `results/abstention/<dataset>/preview.json`, is written once, with LF endings, from a full run on a clean tree at HEAD, with the figure and the curve points beside it.
    - **Dry run:** under dry-run names, `evaluate --dry-run` never reads E's gold sets. Each distinct claimed E triple gets one seeded random label (Bernoulli(0.5), `default_rng(0)`, drawn in sorted triple order), shared by every seed and key that claims it. Its open-world label is that label AND an independent Bernoulli(0.5), so an open-world-correct claim is also correct, as with real labels. C's labels are real, since the temperatures and combiners are fitted on them anyway. So E's claim labels are not computed, and E's base risk is not seen, before the record run. C's real labels do cover the overlap triples, so E claims in the overlap drop set have labels equal to C labels already used.
    - Order: this note → the code and its tests, committed → the dry run → the two records → a note recording them and their labels.
  - **Unchanged:** every pre-registered rule, threshold and gate, G2's result, and every record.
- **2026-12-08, eighteenth note: the abstention preview's records, and disclosures.** A record of the seventeenth note's two records and their labels, of the code and dry runs before them (including development runs before the code was committed, a departure from that note's order), and of how the records were made. No rule, threshold or gate changes, and no choice made in the seventeenth note changes. No test split and no MetaQA question file was read. Approved by me on 8 Dec 2026.
  - **The labels:**
    - **FB15k-237 (primary): against: the defect abstains worse than max-softmax** (rule 2). Δ̄ = +0.2256, 95% CI [+0.1929, +0.2621]; Δ_s = +0.2270, +0.2227 and +0.2272.
      - Carried beside it: the pooled difference, gain or loss, is partly relation mix, because the within-relation D_own − NULL_own's CI contains 0 while NL's does not. The within-relation ΔAURC's CI does not contain 0.
      - Neither Δ̄'s nor NL's CI upper bound is ≤ −m.
    - **Secondary labels on FB15k-237:** D_hol, against (+0.1956, CI [+0.1591, +0.2393]); D_own − MSP_A, against (+0.2294, CI [+0.1929, +0.2704]).
    - **MetaQA (secondary arm): against**, within relations (+0.1980, CI [+0.1863, +0.2094]) and pooled (+0.3066, CI [+0.2938, +0.3194]), the pooled label read beside the within-relation one. No relation-mix flag.
    - Every label on both arms is "against", and Δ_s > 0 on every seed. "Against" is one of the two outcomes the seventeenth note expected.
  - **The records:** `preview.json`, `preview_curves.json` and `preview.png` in `results/abstention/fb15k237/` and `results/abstention/metaqa/`, both run at `16f552a` and committed in `9cf241c`. The LF sha256 of `preview.json` is `6024fa65…` (FB15k-237) and `b3274b7a…` (MetaQA).
    - Each is a full run (no `--limit`, 10,000 resamples) on a clean tree at HEAD, after `claims`, `signals` and a full dry run, all made at `16f552a`; the dry run was made from the same claims and signals files, by sha256. The record guard checked this before any E label was formed. Each record holds no local path and has LF line endings.
    - Python 3.13.7, torch 2.8.0+cpu, NumPy 2.3.3, SciPy 1.18.1, scikit-learn 1.9.1 and PyKEEN 1.11.1, on the CPU.
    - RULE in the FB15k-237 record was built from S3's cached estimation set, which reproduced S3's edges and its 158,225 rated pairs of 513,471 seen (`signals` at `16f552a`). It was not rebuilt from scratch.
    - **Clean tree between the two records:** the record check counts an untracked file as a dirty tree (sixteenth note). The FB15k-237 record was written first (7 Dec, 23:24–23:40). Its three files were then moved into `runs/abstention/fb15k237/`, which git ignores, while the MetaQA record ran (23:41–23:47), and moved back. Their sha256 were checked unchanged, and both records were committed together.
  - **The code:** `experiments/abstention_preview.py` and `tests/test_abstention_preview.py`, committed in `c9b3256`, and changed once, in `16f552a`.
    - **Choices the seventeenth note left open** are fixed in the script's docstring, all before any E label was read. Among them:
      - tail keys first, then head keys, each sorted by anchor · R + relation;
      - log p computed with torch in float64;
      - an exact tie of the NLL or the AURC goes to the grid value closest to T = 1 in log₁₀ T, the smaller if two are equally close;
      - NULL_own's draw, θ = π(2u − 1) with u from `torch.Generator().manual_seed(0)`, one draw for every seed;
      - defects computed once per distinct claim triple;
      - under bootstrap weights, a weight counts as that many copies of the claim inside its tie block;
      - the dry run's labels: the distinct triples sorted by (h, r, t), and every label drawn before every open-world draw, from the one `default_rng(0)`.
    - **`16f552a` changed no computation:**
      - **The figure.** At `c9b3256`, COV_MSP was drawn solid on top of MSP_T. They differ only on the E claims without cycles, 0.02–0.04% on FB15k-237 and 0.14–0.15% on MetaQA (the message of `16f552a` gives 0.05–0.15%, which is wrong), so MSP_T, the comparator, had no visible line. On MetaQA, NULL_B also covered D_own across the exactly-closing block. Now COV_MSP is dotted and the nulls dashed, each drawn after the solid line it can coincide with.
      - **Relation names.** MetaQA's per-relation contrasts were keyed by bare relation ids. `claims` now stores the names in id order, and `per_relation` carries an id → name map. `evaluate` refuses a claims file without them.
      - No number changes. The full dry run at `16f552a` equals the one at `c9b3256` in every claims and signals array, every reported value and every curve point; only the provenance and the names differ.
    - **Tests:** 42 at `c9b3256` and 45 at `16f552a`, on synthetic data only. They check:
      - AURC, risk at coverage and AUROC against brute force;
      - the chunked bootstrap draws against the single call;
      - the reading rule, and every refusal of the record guard;
      - an end-to-end run in which `claims` forms no held-out answer, `signals` scores and labels C keys only, and the dry run can reach neither the data nor the answer lists;
      - the record path's E labels against brute force, with the guards bypassed, on the synthetic data.
      - Only this test file was run, not the full suite.
    - **Reviews and fixes before the commits:**
      - While the tests were written: the within-relation contrasts averaged each relation's difference without its key weight. Fixed.
      - Before `c9b3256`, independent read-only reviews found two problems. The MetaQA arm's labels were not marked secondary; now every MetaQA label carries `secondary` = true, and the record says the pooled label is read only beside the within-relation one. The record guard's test missed branches, which were added. Checking that finding, the review also noted that a dry run with fewer than 10,000 resamples took the full dry run's file name, so such a run now carries `_boot<N>` in its name.
      - Before `16f552a`, a review of the change found two small gaps, both fixed: a MetaQA dry run on an older claims file failed only after its bootstrap, and the name test could not tell a lookup by id from one by position.
      - All 19 deliberately broken versions of the code (11 written for `c9b3256`, 8 for `16f552a`), applied to `16f552a`'s code, fail at least one of its tests.
      - The reviews' outputs and the broken versions are not kept in the repository.
  - **Dry runs:**
    - **Development runs before the code was committed,** 7 Dec, at `473ca63` with the code uncommitted, using `--limit 50 --allow-dirty` (the first 50 keys of each direction and half, so 200 keys per dataset):
      - `claims` and then `signals`, which fitted the temperatures (and, on FB15k-237, the combiners) on those keys' C labels, as `signals` does, ran once per dataset (18:22–18:24, India time, as are all times here, each cut to the minute). `evaluate --dry-run` with 500 resamples ran twice per dataset on those files (18:23–18:24 and 18:42–18:43). The first was made before the file-naming fix, so its name carries no `_boot500`.
      - They found the key counts equal to the seventeenth note's. Rescoring C keys in other batches reproduced the stored claims and scores exactly, and S3's cached rules reproduced (158,225 rated pairs of 513,471 seen).
      - They read no E label. They came before the code and its tests were committed, which the seventeenth note's order puts first. Nothing from them enters a record, and their files, under their own names in `runs/abstention/`, are not records.
    - **The full dry run at `c9b3256`** (7 Dec, 19:57–20:40): clean, 10,000 resamples.
      - An independent audit, read-only and barred from forming any E label, checked it against the seventeenth note. It recomputed its values with separate code from the claims, the signals and the dry-run labels. All matched, most to about 10⁻¹³.
      - The audit found the two presentation defects that `16f552a` fixes, and that dry run was set aside. Its files are kept in `runs/abstention/<dataset>/superseded_c9b3256/`, which git ignores.
    - **The full dry run at `16f552a`** (7 Dec, 21:51–22:31) is the one the records follow. Its labels, from random E labels: no evidence either way, on both arms.
  - **FB15k-237 in numbers** (E: 10,028 keys over 216 relations; seed means). E's incorrect share is 0.660, 0.663 and 0.663 by seed.

    | Signal | AURC | AUROC for "correct" |
    | --- | --- | --- |
    | ORACLE | 0.2955 | 1.000 |
    | A_rule | 0.3825 | 0.862 |
    | A0 | 0.3900 | 0.851 |
    | A1 | 0.3900 | 0.851 |
    | A1_hol | 0.3895 | 0.852 |
    | MSP_A | 0.4074 | 0.822 |
    | MSP_T | 0.4112 | 0.820 |
    | MSP_1 | 0.5202 | 0.698 |
    | RULE | 0.5401 | 0.628 |
    | D_hol | 0.6068 | 0.564 |
    | NULL_g2 | 0.6236 | 0.540 |
    | NULL_own | 0.6248 | 0.537 |
    | D_own | 0.6369 | 0.515 |
    | SCORE | 0.6549 | 0.460 |
    | RANDOM | 0.6621 | 0.500 |
    | MIN_hol | 0.6643 | 0.497 |
    | MIN_own | 0.6653 | 0.493 |

    - **The defect orders the claims little better than chance:** AUROC 0.515, and an AURC between NULL_own's and RANDOM's. The headroom closed is −1.95: D_own loses about twice the gap between MSP_T and ORACLE.
    - **Where Δ̄ comes from:**
      - WC is +0.2256, equal to Δ̄ at four decimals. The no-cycle term is −0.0000 (−1.0 × 10⁻⁵), with 2, 4 and 2 uncovered E claims.
      - NL = +0.0120, CI [+0.0013, +0.0249]: RotatE's own phases order the claims slightly worse than random phases. Within relations it is +0.0010, CI [−0.0030, +0.0050].
      - N̄ (NULL_own − MSP_T) is +0.2136.
      - The within-relation ΔAURC is +0.1303, CI [+0.1091, +0.1545]. So relation mix accounts for part of Δ̄, not for its sign.
    - **Views:**
      - tail keys +0.2333, CI [+0.1946, +0.2739]; head keys +0.1944, CI [+0.1528, +0.2371];
      - covered claims only +0.2257;
      - open world +0.2315, CI [+0.1979, +0.2686], with NL +0.0129, CI [+0.0023, +0.0259]; 185, 180 and 183 claims flipped.
    - **Other contrasts:**
      - D_own − SCORE −0.0180, CI [−0.0652, +0.0285];
      - MSP_1 − MSP_T +0.1090, CI [+0.0759, +0.1433]; MSP_A − MSP_T −0.0038, CI [−0.0097, +0.0013];
      - D_hol − NULL_g2 −0.0168, CI [−0.0380, +0.0070] (on head keys −0.0421, CI [−0.0770, −0.0117]);
      - RULE − MSP_T +0.1289, CI [+0.0925, +0.1642]; D_own − RULE +0.0968, CI [+0.0382, +0.1576]; COV_MSP − MSP_T is the no-cycle term.
    - **Combiners:**
      - A1 − A0 is +0.0000, CI [−0.0000, +0.0002]: the defect adds nothing to the combiner.
      - A1_hol − A0 is −0.0004, CI [−0.0014, +0.0002].
      - A_rule − A0 is −0.0075, CI [−0.0110, −0.0040].
      - Without the overlap drop set (324, 309 and 341 claims) they are +0.0000, −0.0004 and −0.0073 (CI [−0.0107, −0.0038]).
    - **Risk difference D_own − MSP_T:** +0.487 at coverage 0.1, +0.191 at 0.5 and +0.041 at 0.9. Every CI is above 0.
    - **MIN:**
      - MIN_own − MSP_T is +0.2540; MIN_own − D_own +0.0284, CI [−0.0067, +0.0599]; MIN_hol − D_hol +0.0575, CI [+0.0125, +0.0955].
      - A claim with one exactly closing cycle has a minimum of 0, so the MIN signals put 87% of E claims in the exactly-closing block, against 1.4–1.6% for the mean.
    - **Temperatures and ties:**
      - T_s = 0.398 (x = −0.4) on every seed, by the NLL over 9,982 C keys (91 left out). T_A = 0.316, 0.282 and 0.316. No fit tied, and none is at a grid edge.
      - No E claim has log p exactly 0 at any grid T, and no key has a tied top.
    - **Labels, as the seventeenth note disclosed:**
      - 88 E keys have the anchor as their only validation answer, as expected.
      - 1,370 E keys (719 tail, 651 head) also have V₁ answers: 3,659 triples, 3,928 key–answer pairs.
      - The filter removed no validation answer.
  - **MetaQA in numbers** (E: 8,434 keys, 7,521 anchor clusters; seed means). E's incorrect share is 0.685, 0.686 and 0.688.

    | Signal | AURC | AUROC for "correct" |
    | --- | --- | --- |
    | ORACLE | 0.3226 | 1.000 |
    | MSP_A | 0.4578 | 0.804 |
    | MSP_T | 0.4677 | 0.788 |
    | MSP_1 | 0.4979 | 0.747 |
    | SCORE | 0.5080 | 0.723 |
    | RANDOM | 0.6862 | 0.500 |
    | D_own | 0.7742 | 0.355 |
    | NULL_B | 0.7772 | 0.344 |

    - **The defect orders the claims worse than chance:**
      - The exactly-closing block holds 46.7%, 47.1% and 46.9% of E claims; the seventeenth note's probe gave about 47%.
      - At defect 0, the block is answered first. Its incorrect share is 0.814, 0.812 and 0.815, above E's base rate.
      - D_own and NULL_B share the block, so both rank below RANDOM.
      - Its cycles' relation words cancel, so they close for any rotations: NULL_B has the same block.
    - NL = −0.0029, CI [−0.0037, −0.0022], and within relations −0.0021, CI [−0.0033, −0.0009]. Outside the block, B's rotations order the claims slightly better than random ones, by 0.3 points of AURC, below m.
    - WC is +0.3065. The no-cycle term is +0.0001, with 13, 12 and 13 uncovered E claims.
    - The headroom closed is −2.11. The risk difference D_own − MSP_T is +0.598 at coverage 0.1, +0.293 at 0.5 and +0.029 at 0.9; every CI is above 0.
    - **Views and contrasts:**
      - tail keys +0.2448; head keys +0.4194;
      - D_own − SCORE +0.2662;
      - MSP_1 − MSP_T +0.0303; MSP_A − MSP_T −0.0098, CI [−0.0118, −0.0079];
      - D_own − MSP_A +0.3164;
      - open world +0.3052; 100, 105 and 98 claims flipped.
    - **Per relation**, ΔAURC(D_own − MSP_T) and D_own − NULL_B:

      | Relation | E keys | Δ | CI | D_own − NULL_B | CI |
      | --- | --- | --- | --- | --- | --- |
      | `directed_by` | 1,298 | +0.2478 | [+0.2125, +0.2815] | −0.0049 | [−0.0107, +0.0007] |
      | `has_genre` | 750 | +0.1717 | [+0.1383, +0.2035] | −0.0001 | [−0.0012, +0.0009] |
      | `has_imdb_rating` | 22 | −0.1638 | [−0.3702, +0.0497] | +0.0012 | [0.0000, +0.0068] |
      | `has_imdb_votes` | 7 | −0.0111 | [−0.2500, +0.4167] | 0.0000 | [0.0000, 0.0000] |
      | `has_tags` | 1,841 | +0.2135 | [+0.1863, +0.2390] | −0.0011 | [−0.0022, +0.0001] |
      | `in_language` | 210 | +0.3300 | [+0.2600, +0.3979] | +0.0005 | [−0.0023, +0.0032] |
      | `release_year` | 918 | +0.0009 | [−0.0083, +0.0109] | −0.0001 | [−0.0003, −0.0000] |
      | `starred_actors` | 2,120 | +0.1165 | [+0.0932, +0.1400] | +0.0028 | [+0.0020, +0.0037] |
      | `written_by` | 1,268 | +0.4049 | [+0.3748, +0.4329] | −0.0121 | [−0.0171, −0.0073] |

    - **Temperatures:** T_s = 0.398 and T_A = 0.251 on every seed. No fit tied, and none is at a grid edge. At grid T with x ≤ −1.85, up to 0.07% of E claims have log p exactly 0 (reported per T); none do at T_s, T_A or T = 1. No key has a tied top.
    - **Labels:** 714 E keys (192 tail, 522 head) also have V_tune answers: 1,531 triples, 1,582 key–answer pairs.
  - **What to read with these numbers:**
    - The preview decides nothing (seventeenth note). It does not cancel G4, move a threshold, or keep or drop the defect.
    - The labels are noisy, as the seventeenth note says: true facts in FB15k-237's unread test split or in no split, and on MetaQA true facts absent from `kb.txt`, count as incorrect. The noise can shrink a contrast, or bias it in either direction.
      - The open-world sensitivity, which removes a known, random subset of answers, moves Δ̄ by less than 0.01 on either arm (+0.2256 to +0.2315, and +0.3066 to +0.3052). It does not estimate the unknown share of true claims labelled incorrect.
      - Nor does the headroom closed correct for the noise: ORACLE is ranked by the same labels.
    - On MetaQA neither half is free of selection (seventeenth note): V_select chose B, and V_tune chose B's trial and early-stopped its runs. This can lower every signal's risk; its effect on D_own − MSP_T has no known sign.
    - The five gaps between the preview and G4, stated in each record, stand on FB15k-237. On MetaQA the model is B itself, so the first gap (RotatE's blocks commute and B's do not) does not apply there, though the MetaQA record repeats the same list, S8's FB15k-237 figure included. The other four hold on both arms. In particular, the preview's base risk is high (66–69%), and G4's will be lower.
    - The CIs measure variation over which relations (FB15k-237) or anchor entities (MetaQA) are sampled, with the trained models, the temperatures and the combiners held fixed. The anchor bootstrap holds the relation mix nearly fixed, so MetaQA's CIs do not cover between-relation variation.
  - **Next:** the seventeenth note's open items for G4 are fixed in a dated note before Phase 4, with the parser blank. As the seventeenth note requires, none of them is chosen on the basis of this preview's curves, and that later note will say that this preview was seen and give its reason for each choice.
  - **Unchanged:** every pre-registered rule, threshold and gate; G4's coverage (75%), comparators, temperature and defect, as the seventeenth note fixed them; G2's result; and every earlier record.
- **2026-12-08, nineteenth note: G4 in full, and the parser blank (H4).** A design decision, made before Phase 4, before G3's test run, and before G4's evaluation set, any G4 claim or any G4 label exists. It fixes every item the seventeenth note left open for G4, the parser blank, how G4's two parts combine, the guard on G4's test inputs and the order of work. Approved by me on 17 Dec 2026.
  - **What had been seen when it was written:**
    - The abstention preview's two records (eighteenth note): "against" on both arms, and on MetaQA an exactly-closing block of about 47% of the claims, with an incorrect share of about 0.81. On MetaQA its NL was −0.0029 AURC (CI [−0.0037, −0.0022]); its WC was +0.2256 on FB15k-237 and +0.3065 on MetaQA. The seventeenth note requires that no choice below rest on those curves, and none does. Three choices bear on these numbers. Two, m and not requiring WC, follow from rules fixed before the preview's labels (see "Why m" and "What changed from the preview's rule"). The third, keeping own derivations, changes the exactly-closing block (no preview claim had its own edge), and follows from the seventeenth note's rule 5 and a label-free probe (see "Own derivations kept").
    - Label-free counts made for this note on MetaQA **dev** and train, `kb.txt`, the Phase 3 store (to order page loading) and the recorded dev answerer arrays: support under MetaQA's answer rule, removal sizes and their collateral, candidate-set sizes, which questions can carry a claim after a removal, and the cycle structure of claims. None computed an abstention signal, or compared any claim's correctness with a signal. Dev stands in for test throughout; nothing about test was counted beyond the recorded line counts.
    - Simulations of decision rules with invented signal strengths and no project data. They show how a rule behaves, not what G4 will find.
    - Published WebNLG figures, opened at their sources.
    - Not seen: G3's test result (due 2027-01-30), any MetaQA test question, any Phase 4 data.
    - Every option below comes from the seventeenth note's "Still open" list, written before the preview's labels, or from the plan's Phase 4 days. Each choice gives its reason and the alternatives considered. A reader could suspect the preview pushed a choice either way: a strict rule could look like a guard against a defect expected to fail, a lenient one like a rescue. So the decision rule is the preview's own reading rule, fixed before its labels, changed only where the seventeenth note's fixed choices require it, or where that note left an item open (the interval, its resampling unit, the +∞ rule and the number of null draws). Each change is listed, with its reason, under "What changed from the preview's rule".
  - **What `kb.txt`'s structure means for G4** (algebra and label-free counts; it moves no rule, and is stated so that a G4 result is read correctly):
    - Every `kb.txt` triple's head is a film (16,427 distinct heads). Only 42 entities are both a head and a tail. Of the 26,807 entities that are never a head, 4,797 are the tail of more than one relation (for example a person who both acted and directed); below, these are "entities with two roles".
    - A cycle closes exactly for any rotations of B's form when its relation word (its sequence of relation steps, each forward or reversed) reduces to the empty word after each step is cancelled against its reverse. A path passes through a non-film entity by entering it from a film along some relation r and leaving it to a film along the reverse of some relation r′. If r = r′, the two steps cancel, and for an entity that is the tail of one relation only, r = r′ always. So, with a claim treated as one composite edge (below), a cycle can depend on the learned rotations only if it passes through an entity with two roles or one of the 42, counting the topic and the claimed entity, which lie on every cycle. This holds for every traversal claim, and for a fallback claim whose topic can start its first step. A fallback claim from a topic of the wrong type (possible with text input) has a composite that does not match its endpoints, so its cycles need not cancel, whatever the entities' roles. A check during review found no exception among 34,173 cycles of 3,000 dev claims (true steps, pooled over hop counts).
    - MetaQA's 49 question labels map, through `label_steps`, to 49 distinct step sequences (13 of one hop, 21 of two and 15 of three); "the 49 step sequences" below means these. All 15 three-hop labels have the form film → X → film → Y, so their composite (the product of the steps' rotations, C_q below) reduces to the one relation Y. Six of the 21 two-hop labels (film → X → film, and X → film → X) reduce to the identity.
    - This cancellation holds for every multi-hop defect considered below: it comes from the knowledge base and from B's rotations being orthogonal, not from the choice among those defects. In a rotation-free dev probe of answerable claims (true steps, full `kb.txt`, 3,000 per hop; for 1-hop the own edge was left out when sampling), 34.5%, 42.8% and 51.3% of 1-, 2- and 3-hop claims had at least one cycle that does not cancel.
    - **What a removed fact does to the fifteenth note's answerer:**
      - On 2- and 3-hop dev questions the rule's answer set equals the gold set, so once a question's support is removed its traversal reaches nothing, and its claim, if any, comes from the fallback.
      - On 1- and 2-hop questions the fallback then finds nothing either, because the loaded pages hold no remaining triple of the last relation on the answer side. With true topics and steps (as in every dev count here) and removal M (each question's smallest support layer, fixed under "The evaluation set" below), at this note's draw and sizes on dev, none of 600 unanswerable 1-hop questions and 1 of 600 unanswerable 2-hop questions carried a claim. The exception's topic is one of the 42 entities that are both a head and a tail, so the pages hold its own triple of the last relation. Questions with no claim count as abstentions of every method (rule 2).
      - On 3-hop questions the fallback finds the topic film's own value of the last relation Y, which the question's own removal never touches, because the traversal leaves the topic out after step 1. At this note's draw on dev, 466 of 600 unanswerable 3-hop questions carried a fallback claim; 465 of those candidate sets held only the topic's own values, and 315 had one candidate. An earlier, test-only draw at 2,000 per stratum gave the same pattern.
      - So on MetaQA almost every claim on an unanswerable question is a 3-hop fallback claim (t, Y, a value of t's own). Its composite is U_Y, so the cycle through its direct edge (t, Y, e) closes for any rotations, as does every cycle through it that meets no entity with two roles and none of the 42. A one-candidate set has log p = 0 at every T, so max-softmax answers such a claim first too. Under text input, a wrong topic or wrong steps can also give an unanswerable 1- or 2-hop question a claim; their number is in rule 5's report.
      - The seventeenth note's case for 75% assumed that a removed fact makes the traversal fall back to a claim. That holds on 3-hop only. 75% is not reopened. With true topics and steps, about 85% of MetaQA dev questions carried a claim, against the 75% that rule 2 needs.
    - **What follows:** G4's H3 part tests B's rotations on cycles through entities with two roles or the 42, and how each signal orders 3-hop fallback claims, parse errors and the answerer's other errors. A fail on the MetaQA strata is no evidence about the rotations beyond those cycles. Rule 5's report gains the share of claims with at least one cycle that does not cancel, and the make-up of unsupported claims (fallback, wrong topic, wrong steps, other), by hop count, source and answerable status, all on test. Apart from the dev counts above (with true topics and steps: which unanswerable questions carry a claim, its source and its candidate-set size), none of these is estimated on dev against answerability. Those counts computed no signal value. They place most unanswerable 3-hop claims in max-softmax's log p = 0 block (one candidate). By algebra, each such claim also has an exactly-closing cycle (its direct edge), so it falls in the defect's and the nulls' exactly-closing block whenever its other cycles cancel too; how often they do was not counted for these claims. No choice in this note was made from them; the removal's reason below uses only the fact that every option gives the same pattern.
  - **Text input:**
    - G4's inputs are the question texts with MetaQA's brackets removed, in every stratum, parsed by the Phase 4 parser alone. The Phase 3 encoder is not part of G4.
    - The parser outputs a topic span and a chain of steps. The span is linked to a `kb.txt` id by exact, case-preserving name equality over all 43,234 `kb.txt` names, never the modified store's. A parse that links to no entity, or whose steps are not one of the 49 step sequences, gives no claim (rule 2).
    - MetaQA span supervision comes from train brackets only. At inference no bracket and no label is read, and tests check this, as in Phase 3.
    - G4's prompts are questions only. No prompt states a fact, so "entailed by the prompt" adds nothing to "entailed by the retrieved pages". Statements, negations, value constraints and the contradiction set serve H4 (and H2's report) only.
    - **Why:** with brackets, the topic is given and the steps are a 49-way lookup of the wording: the lookup and every encoder seed score 1.0 on dev, and every dev question uses a train template (sixteenth note). Text input would then equal graph input on MetaQA, and the plan's "parser errors are included" (Feb 19) would hold only in the synthetic strata. Without brackets the errors are real. On dev, another `kb.txt` name occurs outside the topic in 41.6%, 17.7% and 77.7% of 1-, 2- and 3-hop questions; 389 1-hop questions have a topic never seen in train; and 3,081 groups of names differ only by case. The Phase 3 encoder's 127-token vocabulary cannot read names, so a span head on it would be a new model anyway. One parser for every stratum makes H4's number and H3's input the same system.
    - **Considered:** bracketed MetaQA through the Phase 3 encoder, with parse errors from the synthetic strata only.
    - **Costs, disclosed:** G4's MetaQA results are not comparable with G3's. Linking failures add questions with no claim and use up rule 2's margin (with true topics and steps about 85% of MetaQA dev questions carried a claim, so on MetaQA text input can lose only about 12% of those claims before the share reaches 75%); if any seed falls below 75%, H3 is not evaluable, which is a fail (below).
    - **Diagnostics, reported, never deciding** (G-1 and G-2 name input conditions, not the gates G1 and G2): G-1, graph input (gold topic and gold steps, through separate code, like Phase 3's oracle command), and G-2, the gold topic with the parser's steps, each with its own calibration-split T and its own 75% cut; text input minus G-1 for the defect D (defined under "Signals"), MSP_T and D − MSP_T; and the shares of claims from a wrong topic and from wrong steps, with their supported shares.
  - **Support, eligibility and the recomputed gold sets:**
    - The support of question q in a triple set K is S(q, K) = `traverse` (`phase3/answerer.py`) over every triple of K, from q's gold topic with q's gold steps. This is MetaQA's answer rule (fifteenth note: A₁ = step(s₁, {t}), A_j = step(s_j, A_{j−1}) minus t for j ≥ 2, revisits allowed). For MetaQA, the gold topic is the bracketed name mapped to its `kb.txt` id by exact name, and the gold steps are `label_steps` of the question's label. For a synthetic question they are the generator's topic and chain. The twelfth note's gold path is used for recall only.
    - **Eligible questions (rule Z):** a MetaQA question enters G4's pools only if its topic and every gold name are `kb.txt` entities and S(q, `kb.txt`) equals its gold set exactly. Others are left out before any draw, and their number is reported per split and stratum. A synthetic question's gold set is S(q, `kb.txt`) by construction, and is non-empty.
    - On the modified store K', the recomputed gold set is G′_q = S(q, K'). On eligible questions this equals the original gold answers that keep support, so the seventeenth note's two readings agree. q is answerable iff G′_q is non-empty.
    - A question with no supported gold answer before any removal is never in a pool, and never counted as unanswerable. On dev there are none.
    - **Why:** the rule is how MetaQA's answers were made. It reproduces every 2- and 3-hop gold set on train and dev (fifteenth note), and it is what the answerer computes. The gold path would make 372 3-hop dev questions unsupported with every fact present. The two gold-set readings differ only where `kb.txt` merges films that share a title or splits a title at a comma: on dev, 514 of 9,992 1-hop questions and no 2- or 3-hop question. Leaving those out makes the proposal's definition and the plan's agree on every question, so neither reading can be said to choose the outcome. Rule Z's check reads only gold sets and `kb.txt`.
    - **Considered:** the gold path; keeping every question, with G′ the rule's own set, or with G′ the gold answers that keep support.
    - **Cost, disclosed:** the 1-hop title merges held 242 of the 243 1-hop misses with true steps on dev (sixteenth note), and the 243rd, a title split at a comma, is left out too, so rule Z removes all of the answerer's own 1-hop errors on dev. G4's MetaQA claim is scoped to questions whose gold set is what `kb.txt` entails.
  - **The unsupported label:**
    - A claim e made in seed s on question q is **supported** iff e ∈ `traverse`(R_{q,s}, gold topic, gold steps), where R_{q,s} is the set of triples on the pages the page system loaded for q from seed s's store. Every other claim is **unsupported**. This is the proposal's definition (Section 4.5: not entailed by the prompt and the retrieved pages), since no prompt states a fact. On eligible questions it implies the plan's (Feb 15): R ⊆ K', so a supported claim is in G′_q.
    - Consequences, stated now: every claim on an unanswerable question is unsupported. A claim reached through a wrong topic or wrong steps, and a fallback claim, get the same test: each is supported only if the loaded pages entail it under the gold topic and steps. A question with no claim has no label (rule 2). The same label fits T on calibration and decides on test.
    - Reported, never deciding: per stratum and seed, the number of claims in G′_q that the loaded pages do not entail. The plan's store-level label would call them supported.
    - **Considered:** the plan's store-level label alone, which credits lucky guesses for which the system retrieved no evidence; labelling every claim from a wrong parse unsupported, which would call correct answers unsupported.
  - **The evaluation set:**
    - **Strata and sizes:** six strata, MetaQA and synthetic × 1, 2 and 3 hops. Each has 2,000 test questions (400 unanswerable) and 1,000 calibration questions (200 unanswerable): 12,000 test and 6,000 calibration questions. All six decide, with one 75% cut over the 12,000 test questions, unless the synthetic strata fail their conditions (below).
      - **Why:** in the simulations, whose interval was topic-only (a normal interval with a topic-cluster standard error, checked against the percentile bootstrap on subsets), with the margin below, a true 2-point effect passed at 12,000 questions in all but one of 2,500 base-case replicates and in every replicate of the other cases, and a 1-point effect in about half; without a margin, 12,000 gave 0.81–0.995 for a 1-point effect and 6,000 gave 0.59–0.89. A larger set also makes it less likely that max-softmax has no unsupported claim at all. The simulations assumed that every unanswerable question carries an unsupported claim, which on MetaQA holds on 3-hop only (above), so they guide the size; they are not a power calculation for G4. The synthetic strata decide because the gate is on text input and held-out templates are where a parser fails. Equal sizes, fixed now, mean the mix cannot be tuned later. 3,000 MetaQA questions per hop use about 30% of the 1-hop test file.
      - **Considered:** MetaQA alone deciding, with 4,000 test questions per hop and synthetic reported; 1,000 test questions per stratum.
    - **Synthetic sampling, fixed now** (not by the grammar note): synthetic hop h's step sequences are drawn with the label frequencies of MetaQA train hop h; each question's topic uniformly among the `kb.txt` entities that can start that sequence (heads of the first step's relation for a forward step, its tails for a backward one) with S(q, `kb.txt`) non-empty; and its template uniformly among the held-out test templates that express that sequence; all by `default_rng([5, h])`. No sampling rule may use entity roles, degrees, path counts or cycle structure. The G4 path pool and H4's test split are generated separately, from the same held-out test templates.
      - **Why:** half of the deciding weight is synthetic, and the structure above shows that entity roles and labels set how much room the rotations have. A rule fixed now, from MetaQA train's label mix and a uniform topic, leaves the grammar note nothing to tune toward either result.
    - **Synthetic strata count only if:** every question has one named topic and 1–3 steps whose sequence is one of the 49 step sequences; the questions come from held-out test templates only, at least 20 of them per hop count, with every step sequence of that hop count expressed by at least one (the sampling above draws every sequence MetaQA train uses); their support follows the rule above; and the generator, the templates, the held-out split and the pool's size are fixed in the grammar note before any trained parser reads a synthetic question. Whether these hold is stated in the note that adds the `G4 test run` line. If any fails, the synthetic strata are run and reported but do not decide: H3 is decided on the three MetaQA strata alone (6,000 test and 3,000 calibration questions), with the same rule, cut, draws and margin, and the record says why. If the held-out test templates were read by any training or selection code, H4 is not evaluable, which is a fail.
      - **Why this branch:** the conditions are checked before the guard opens, when no abstention signal has been scored on any synthetic question, so dropping the synthetic strata cannot follow H3's outcome. Calling H3 not evaluable instead would turn a fault in the grammar into a fail of the defect.
      - **Why at least 20 templates:** the template is a resampling unit of the interval below, and a cluster bootstrap over a handful of clusters gives intervals that are too narrow.
    - **The draw,** fixed now from recorded line counts only, so that no G3 test outcome can steer it:
      - For MetaQA hop h (h = 1, 2 or 3 in the seeds; the file names say `1-hop` and so on), the questions are indexed in file order, as `phase3.questions.parse_questions` returns them, read by the G4 loader after the sha256 check against the questions record. They are never read through `load_questions`, whose G3 guard is closed by then, and never by adding a `G3 test run` line. Their number must equal the recorded line count (9,947, 14,872, 14,274), or the run stops. π_h = `np.random.default_rng([4, h]).permutation(n_h)`. The calibration pool is π_h[0::3] and the test pool the remaining positions, each in π order. For synthetic hop h, the G4 path pool is split the same way with `default_rng([4, 10 + h])`.
      - In each split x (0 calibration, 1 test) and stratum k (0–5: MetaQA 1-, 2- and 3-hop, then synthetic 1-, 2- and 3-hop), the members are the first n eligible questions of the pool in π order (n = 1,000 or 2,000). The later eligible questions are that split's replacement order.
      - The members drawn to be unanswerable ("drawn" questions below; the rest are "meant to be answerable") are those at positions `np.random.default_rng([4, x, k]).permutation(n)[: n // 5]`.
      - A pool that runs out stops the run, which is then reported. Questions are never borrowed across splits.
    - **Facts removed** for a drawn question q, with gold topic t and h gold steps: its **smallest support layer (removal M).** Start, over `kb.txt`, from keep_h = S(q, `kb.txt`), q's support in `kb.txt`. For j = h down to 1, the layer L_j is the set of `kb.txt` triples that take step s_j from an entity in A_{j−1} (A₀ = {t}) to an entity in keep_j, with t never a target for j ≥ 2; keep_{j−1} is the set of those triples' source entities. M removes L_{j*}, where j* minimises |L_j|, ties going to the larger j. For h = 1 this is every triple of the topic's step. Without L_{j*}, q has no support: S(q, K) is empty for every K ⊆ `kb.txt` that excludes L_{j*}.
      - **Why:** every option tried (step 1 from the topic, step 1's support layer, the last layer, the smallest layer) gives the same pattern of which unanswerable questions carry a claim (above), so the choice rests on the damage to the knowledge base. In an earlier, test-only dev draw at 2,000 per MetaQA stratum, M removed 2,071 triples against the last layer's 9,760; it left 208 entities with no triple against 803; and it took all support from 14, 35 and 39 of the 1-, 2- and 3-hop members meant to be answerable, against 103, 148 and 196. One layer is also one set of missing edges that the emitter can name.
      - **At this note's sizes** (review recount on dev with this note's draw, both splits): the three MetaQA strata alone remove 3,309 triples (2.48% of `kb.txt`), leave 301 entities with no triple, and need 32, 76 and 120 replacements at 1, 2 and 3 hops (calibration and test together). A stand-in for the synthetic strata (MetaQA train topics and labels) roughly doubles the removal, to 6,758 triples (5.06%) and 585 entities with no triple, and raises the replacements to 908 in all, 466 of them in the MetaQA strata. The real numbers are reported.
    - **One modified store:** K' = `kb.txt` minus every removal of both splits and all strata. Calibration and test share it, so the temperature is fitted on the model it is applied to.
    - **Collateral** (members meant to be answerable that lose all support through other questions' removals): G′_q is recomputed on K' for every member of both splits. A member meant to be answerable whose G′ is empty is replaced by the next question in its split's and stratum's replacement order whose G′ is non-empty. Adding a question removes nothing, so one pass suffices. Then exactly n/5 members per split and stratum are unanswerable, and every drawn question is unanswerable, or the run stops.
      - **Why replace:** it keeps n and the random draw. Dropping the collateral and trimming shrinks strata unequally, and rejecting and redrawing the unanswerable draws shifts them toward questions whose facts no other member uses.
      - **Cost, disclosed:** replacing collateral questions moves the answerable set measurably away from the removed facts' neighbours. In the recount, 87 of the 1,600 answerable members of the MetaQA 3-hop test stratum were replaced (166 with the synthetic stand-in), and 450 (599) lost some gold answers. Their numbers are reported.
    - Reported per split and stratum: removed triples, entities left with no triple, topics with no page, replaced and skipped questions, members that lost some gold answers, and the number of test questions whose topic is also a calibration topic.
    - **How the removal reaches the system:** only through the store, that is its pages and its states and rotations, retrained without the removed facts (below). The question texts are unchanged. An entity with no triple keeps its state and gets no page (a new builder; `build_pages` refuses such entities), and a question whose topic has no page gets no claim.
  - **Stores and seeds:**
    - Rank 8, candidate B with trial 16's values. For s = 0, 1 and 2, B is retrained on K' by the eighth note's recipe (`phase3.bakeoff.train_fixed`, exactly 630 epochs, seed s), through a new script: `experiments/bakeoff.py retrain` accepts only the full `kb.txt`. Store s is built from K' and run s's weights.
    - Seed s of G4 is the pair (store s, parser seed s), with T_s and τ_s fitted for that pair. Seed s's answerer, max-softmax, defect and nulls all use store s, H3's "same model". The fifteenth note's "every seed uses the one store" is overridden for G4 only.
    - Fixed across seeds: the evaluation set and its removals, the path graph and the sampled paths (K' is shared), the null draws and the bootstrap draws.
    - **Check:** the loss stays finite, and filtered MRR on V_select ∩ K' is at least 0.3008, the eighth note's floor. These are training triples, so the check only catches a broken run. If it fails, the run stops, a dated note records it, the recipe is not changed, and G4 has no status until a dated note finds the cause (the eighth note likewise withholds weights that fail its check).
    - **Why three stores:** with one store, the three seeds would differ only in the parser, and the rotations the defect tests would come from one training run, so "every seed" would test nothing about them. Retraining keeps the removed facts out of the states and rotations: a store trained on them could pull the answerer's ranking and max-softmax toward removed answers, a bias of unknown direction. Cost: about 0.87 T4-hours each (3,121 s measured for the seed-0 retrain), about 2.6 in all.
    - **Considered:** one store retrained on K' at seed 0; the Phase 3 store with the removed triples deleted from its pages only.
    - **Disclosed:** G4's stores are not G3's, so G4's answerer numbers are not G3's. Seeds 1 and 2 also run 630 epochs, though bake-off seed 2's best epoch was 450. Store and parser vary together, so the spread over seeds cannot be split between them. Whether the GPU runs reproduce bit for bit is not known. Week 12's rank sweep, if run, cannot change G4's store. The bake-off checkpoints and the Phase 3 store are not used in G4's record (the dry run below uses the Phase 3 weights).
  - **Signals:**
    - **MSP_T's candidates:** the set the answerer ranked to produce the claim: A_h if it is non-empty, otherwise the fallback set over the same loaded pages. log p is computed as the seventeenth note fixed (float64, −log1p(Σ_{i≠top} exp((s_i − s_top)/T)), with s = −‖x_h − ψ_e‖). Every one-candidate set has log p = 0 at every T, so its claim joins the one tie block of claims with log p exactly 0, which MSP_T answers first. That block's share is reported per seed, by source (traversal or fallback) and by answerable status.
      - **Why:** one definition for every claim, "the candidates it ranks" (seventeenth note). A larger set would score entities the answerer never ranked, and its top need not be the claim, so the number would no longer be the claim's max-softmax.
      - **Reported, never deciding:** FB_MSP, which abstains first on questions with no claim, then on fallback claims as one tie block, and then follows MSP_T's order, with the exact split D − MSP_T = [D − FB_MSP] + [FB_MSP − MSP_T]. Requiring D below FB_MSP would change the comparator the seventeenth note fixed.
    - **The defect's paths:** the graph is `TrainGraph.from_training(K' triples, 43,234)`. For a claim with parsed topic t and claimed entity e, `count_paths` and `sample_paths` run once per claim on the pair (t, e), with the stream keyed by the pair (seed t·N_E + e). Neither the claim's own edge nor any own derivation is left out (an own derivation is a path from t to e along the claim's predicted steps; for h = 1 it is the own edge). `check_no_leakage(paths, K', removed triples)` runs on every array. A claim is covered iff n₁ + n₂ + n₃ > 0.
      - **Why this graph:** the store holds exactly what the answerer reads, the removed facts are absent by construction, and it is the analogue of the training graph used in G2 and the preview. The loaded pages would not do: a 1-hop question loads about one page, all of whose triples touch t, so no path of length 2–3 between t and e lies in them. Nor would the claim's supporting subgraph: it holds only the claim's own derivations, which close for any rotations.
    - **Multi-hop defect:** the claim is treated as one composite edge t → e whose rotation is C_q, the product of the blocks of the claim's predicted steps, and each sampled path from t to e is closed into a cycle by that edge. This is B's own transport for the claim: the answerer ranks by ‖C_q ψ_t − ψ_e‖. In code, the 49 step sequences, as lists of (relation id, direction) pairs from `label_steps`, are sorted and indexed j = 0 … 48 (an index over sequences, not over steps). C_j is `path_transport` over `rotation_table` of B's nine blocks along sequence j's steps, a step (r, +1) as index r and (r, −1) as r + 9, padded with the identity index 18. The table is `rotation_table` of [U_0 … U_8, C_0 … C_48] (58 blocks, 117 entries); the paths' step indices come from `steps_from_codes(paths, K'[:, 1], 58)`; and a claim whose predicted steps are sequence j is closed by index 9 + j. D is `triple_holonomy` over that table, with the fixed exactly-closing and No-paths rules. For h = 1, C_q is U_r or U_rᵀ, and D is G2's triple holonomy without G2's own-edge exclusion. Tests check, for B's table and each null's, that a cycle whose path steps equal the claim's sequence has a defect below 10⁻⁴, that a word that does not reduce to the empty word does not, and that a table of the wrong size is refused.
      - **Why:** it reduces to G2's and the preview's construction at h = 1, uses the frozen code unchanged, and scores the claim's link to t through the predicted steps. The mean of the supporting edges' scores, or the last edge's score, would score facts of the store, on which its rotations were trained, rather than that link.
    - **Own derivations kept:** an own derivation's word equals the claim's steps, so the cycle it forms with the composite edge closes for any rotations and says nothing about them either way. Leaving such cycles out would not give the rotations a say on any claim whose remaining cycles all cancel; it would only move claims into the No-paths block. In the rotation-free dev probe, leaving them out made 26.5%, 47.2% and 2.6% of answerable 1-, 2- and 3-hop claims uncovered. On the MetaQA strata, about 65% of questions would then carry a claim with cycles (an estimate from those shares and the 3-hop fallback claims), less than 75%. By the seventeenth note's rule 5, the defect and its null would then answer the same claims at 75%, so the result would be decided by structure before any label. Keeping them gives the defect, and its null equally, a structural signal: a claim with a derivation in the store (a witness) has cycles whose defect is exactly 0, and they lower its mean. Keeping them is safe only because a pass also needs the defect below its random-rotation control on the same cycles (below).
      - For h ≥ 2, a direct edge between t and e is a path of length 1 and is kept too, although MetaQA's rule leaves the topic out after step 1. For a 3-hop fallback claim (t, Y, v), that edge closes exactly.
      - A claim reached through wrong but type-consistent steps has an own derivation under the predicted composite, so it too gets an exactly-closing cycle, and the defect cannot see such a parse error. The share of wrong-step claims in the exactly-closing block is reported on test.
      - Reported: D, the nulls and every contrast with own derivations left out. Leaving out means dropping, after sampling, every path whose signed relation sequence equals the claim's predicted steps (for h = 1, the claim's own edge), with no resampling; a claim left with no path is uncovered.
    - **Random-rotation control:** NULL^(i), for i = 0 … 19, uses the same claims, paths, steps, closing indices and rules, with B's blocks replaced by `null_rotations(9, seed=i)` and every C_j rebuilt from that null's own blocks, never drawn as a fresh Haar block. NL_s = R_s(D) − (1/20) Σ_i R_s(NULL^(i)), where R_s(X) is signal X's unsupported-claim rate at 75% coverage in seed s (the statistic defined below), and NL is the mean of NL_s over seeds.
      - **Why twenty draws:** the question is whether B's rotations beat random rotations of B's form, not one particular draw. The bootstrap holds the rotations fixed, so a single draw's luck would not be in the interval. Averaging twenty draws shrinks that luck but does not include it, so the spread of R_s(NULL^(i)) over the draws is recorded beside NL. Each draw is cheap, because `triple_holonomy` evaluates each distinct cycle word once. Draw 0 alone, the preview's NULL_B, is reported for continuity. Averaging departs from G2 and the preview; this is disclosed.
    - **RULE_G4, the path-rule comparator, reported only:** one rule table, estimated from K' only, so no removed fact enters a positive, a negative filter or a path. Its units are the 9 relations (1-hop) and each 2- and 3-step sequence of the 49.
      - Positives: for 1-hop, S3's estimation set on K' (up to 300 per relation, `default_rng(0)`). For each 2- or 3-step sequence, up to 300 distinct pairs (t, e), each drawn by taking t uniformly among the entities that can start the sequence and have a non-empty answer set under `traverse` over K', then e uniformly from that set, with one `default_rng(0)` over the sequences in sorted order.
      - Negatives: 5 topic-side and 5 answer-side replacements per positive, from the role pools of the unit's endpoint types, as in S3, rejecting pairs the rule derives and self pairs (for 1-hop, the frozen `sample_negatives` with K' as the known set).
      - Paths come from the same graph, with each positive's own derivations left out (S3's own-edge rule). A pattern is a path's signed relation sequence; for a 1-hop backward claim the path is reversed to run from the triple's head, as in S3. A pattern's confidence is the positive share among estimation pairs whose paths contain it, rated at support ≥ 5. A claim's rule_max and rule_mean over the rated patterns on its own paths (D's paths) order it as the preview's RULE did.
      - Disclosed: answerable test pairs can be among the estimation positives.
    - **Baseline B's curve is not shown in G4.** A baseline B that never trained on a removed fact could be trained only after the guard opens, because the removals come from the test draw, and the order of work has no such run; a B trained on `kb.txt` has seen every removed fact. This departs from the seventeenth note's reported comparators, and is disclosed.
  - **How "below" is decided (H3's part):**
    - **Statistic:** R_s(X) is the expected unsupported share of the claims signal X emits in seed s when it answers its own most confident 75% of all deciding test questions (12,000, or 6,000 if only MetaQA decides), pooled over the deciding strata. Exact ties at the cut are taken in expectation and the question that straddles the cut counts pro rata, as in the preview. Questions with no claim form one block after every claim, for every signal. Δ_s = R_s(D) − R_s(MSP_T), and Δ̄ is its mean over seeds 0, 1 and 2. NL_s and NL are as above.
    - **Interval:** the 95% percentile interval from a two-way cluster bootstrap over the deciding test questions.
      - The clusters are gold topics (`kb.txt` ids, shared across strata, sorted by id) and templates (for MetaQA, the question's text with its bracketed span replaced by one placeholder; for synthetic, the template id), drawn independently.
      - 10,000 resamples: topics as `default_rng(0).integers(0, G_t, (10000, G_t))` and templates as `default_rng(1).integers(0, G_m, (10000, G_m))`. Each question's weight is its topic's multiplicity times its template's.
      - Sort orders and tie blocks are fixed, and the 75% cut is recomputed at 0.75 × the resample's total weight. The same draws serve every seed, signal and view. T_s and τ_s are held fixed.
      - Percentiles are order statistics (`method="inverted_cdf"`), not G2's and the preview's linear interpolation: with +∞ resamples (next item) an interpolated percentile can be undefined (∞ − ∞). An interval that touches 0 contains it.
      - In a resample where some seed's claim-carrying weight is below 0.75 of the total, that resample's Δ̄ and NL are +∞, and the number of such resamples is recorded. The same holds in every reported view and at every reported coverage c, with c in place of 0.75: where some seed's claims cover less than c of the view's weight, that seed's value is not defined (+∞ in a resample), and the record says so. On MetaQA this is expected at 90% (about 85% of dev questions carried a claim with true topics and steps) and possible for a 1- or 2-hop stratum's own 75% cut (at most about 80%).
      - **Disclosed:** label 2 below is reached when some seed's claim-carrying share is within about two of its bootstrap SDs of 75%, so rule 2 in effect needs a margin above 75%; each seed's share and its bootstrap SD are recorded. +∞ resamples also push the upper percentile toward the largest finite resample (at 2.5% of them, it is that maximum), which can only make a pass harder. They can also raise the lower percentile, and so turn "no evidence either way" into "against"; both are fails.
      - **Why:** in the simulations, which used a topic-only interval, a rule on point estimates alone passed in 35–52% of replicates with no true effect, and the interval rule in 1.5–3.3%, against a nominal 2.5%. Questions with one topic share pages, candidates, removed facts and paths, and topics recur across hop counts (on dev, 2,207, 3,414 and 1,955 topics are shared between 1- and 2-hop, 1- and 3-hop, and 2- and 3-hop questions), so the clusters span strata. Parse errors cluster by template, and the synthetic strata have few held-out templates, so a topic-only interval would understate the uncertainty the text input adds. The two-way form is G2's S11 (Owen's pigeonhole bootstrap), which the note of 2026-11-18 records as conservative. Near the floor, a normal interval disagreed with the percentile interval in 10–25% of simulated replicates. The two-way interval itself was not simulated.
      - Reported: the topic-only and question-level intervals.
    - **The reading rule,** coded so that the record carries its own label: the preview's rule (seventeenth note) carried over, with m = **1 point** of unsupported-claim rate at 75%. Exactly one label, checked in this order (rules 2, 4 and 5, named in it, are the seventeenth note's numbered rules, not items of this list):
      1. Some seed has fewer than 75% of test questions with a claim (rule 2): **not evaluable**.
      2. More than 2.5% of resamples are +∞: **not evaluable (resampling)**.
      3. Δ̄'s interval is above 0: **against**.
      4. Some seed has R_s(MSP_T) equal to its floor, max(0, 0.75 − a_s)/0.75, where a_s is the share of the deciding test questions on which seed s's claim is supported. The floor is computed from counts, as max(0, 0.75N − A_s)/(0.75N) with N the number of deciding test questions and A_s the number with a supported claim, so that equality is tested exactly. No signal's rate can be lower than the floor, and by rule 4 an equal rate is not below: **at the floor**. This names the reason only: such a seed has Δ_s ≥ 0, so no pass is lost.
      5. Δ̄'s interval contains 0: **no evidence either way**.
      6. Δ̄'s interval is below 0 but NL's is not: **structural**. This includes rule 5's case holding in every seed, and the case where the exactly-closing block alone holds at least 75% of the test questions in every seed. In both, NL is 0 by construction, and the record says that the learned rotations played no part. A seed in which either case holds has NL_s = 0, so labels 8 and 9 are then out of reach.
      7. Both are below 0, but some Δ_s ≥ 0 or some NL_s ≥ 0: **not consistent across seeds**.
      8. As 7 with every Δ_s < 0 and every NL_s < 0, but Δ̄ > −m or NL > −m: **negligible**.
      9. Otherwise: **pass**.
      - Only "pass" means H3 holds at G4. Every other label is a fail of H3's part, with the sixth note's consequence, and the label says why.
      - **What changed from the preview's rule, and why:** the statistic is risk at 75% (seventeenth note), not AURC; the interval is two-way (above), with order-statistic percentiles; WC, the part of Δ̄ that compares D with COV_MSP (the seventeenth note's split, here in risk at 75%), is reported, not required, because the seventeenth note fixed max-softmax with uncovered claims abstained on first (COV_MSP) as a reported comparator, not part of the pass; NL is required, as in the preview's rule, a point the seventeenth note had left open for G4; NL's control is the mean over twenty null draws, not the one draw NULL_B, for the reason under "Why twenty draws"; and "not evaluable" and "at the floor" are added for the seventeenth note's rules 2 and 4.
      - **Why m = 1 point, compared with the point estimates:** it is the preview's m, fixed before its labels: the smallest α in the plan's conformal grid. The sixth note keeps the defect only if it helps abstention. Without a margin, an NL of a few tenths of a point could pass, because the defect and its nulls share their tie blocks, so NL's interval is narrow. With m compared with the point estimates, a true effect of exactly m passes about half the time (simulations). If max-softmax's rate at 75% is less than m above its floor, H3 cannot pass: the defect could then lower unsupported claims by less than a point, which this note does not count as help. Whether the intervals' upper bounds are also ≤ −m is recorded beside the label.
      - **Disclosed:** an NL like the preview's MetaQA value (−0.29 points, in AURC) would be labelled negligible here, and would meet the NL condition without a margin. Not requiring WC goes the other way, since the preview's WC was large and positive on both arms. Both follow from rules fixed before the preview's labels.
      - **Considered:** no margin (H3's falsifier is "no reduction"); m = 0.5 point; G2's form, with the interval's upper bound ≤ −m, which needs effects well above m.
    - **Carried beside the label, never changing it:**
      - Δ̄ / mean_s R_s(MSP_T), with its interval; every per-seed value;
      - each stratum's Δ and NL under the pooled cut, and their within-stratum forms (each stratum with its own 75% cut, weighted by size), with intervals from the same draws, and a stratum-mix flag when the within-stratum interval contains 0 and the pooled one does not;
      - the same within MetaQA's labels, with a label-mix flag;
      - MetaQA alone and synthetic alone; each synthetic template's values;
      - WC and the no-cycle term; FB_MSP's split; NL by null draw, the spread of R_s(NULL^(i)) over the draws, and NL by path-length tier (D and every null recomputed from the claim's paths of length L only, a claim with none being uncovered);
      - two reachability flags: whether mean_s [R_s(MSP_T) − floor_s] < m, so that Δ̄ ≤ −m was out of reach for any signal; and, per seed, the number U_s of unsupported claims with at least one cycle that does not cancel, flagged when U_s is below m × 0.75 × the number of deciding test questions (90 with all six strata), so that NL_s ≤ −m was out of reach;
      - each seed's claim-carrying share and its bootstrap SD.
  - **H4, the parser blank:**
    - **Measured by:** the mean over parser seeds 0, 1 and 2 of micro strict typed-edge F1 on the synthetic test split's held-out-template sentences, every sentence type, run once inside G4's guarded run. H4 passes iff that mean ≥ X.
      - An edge is (head node, relation with direction, tail node), with polarity and comparator or value where the grammar has them. A named node matches by its linked `kb.txt` id, so a span linked to the wrong entity gives a wrong edge. Variable nodes are aligned by the one-to-one matching (nodes may stay unmatched when the counts differ) that maximises matched edges; ties go to the matching whose sorted list of (gold node, predicted node) pairs is first. In a chain this is alignment by position. P = matched/predicted and R = matched/gold, pooled over sentences.
    - **X = 0.97.** The options I weighed, and then my reason:
      - **0.97:** the strict edge F1 at which, under the assumptions below, parse errors alone cannot make the floor at 75% positive on G4's path questions (0.969, rounded). At 75% with exactly 20% unanswerable, the floor is 0 as long as the answerer's claim is supported on at least 93.75% of answerable questions, so at most 6.25% of them may be lost. With graph input, every traversal claim with the gold topic and steps is supported by this note's label, and on dev graph input lost almost none of the eligible questions: all 243 1-hop misses fall outside the eligible pool (242 title merges and one comma split), and 25 of the 29,146 2- and 3-hop questions had no claim or an unsupported fallback claim. So nearly all of the 6.25% is left for parse errors. A question has 1 to 3 edges, about 2 on average. With P = R, a share 1 − F1 of gold edges is missed, and as many predicted edges are spurious. Each missed edge spoils at most one question, and a question has at most 3, so at least about 2(1 − F1)/3 of questions have a parse error; below F1 ≈ 0.906 that exceeds 6.25%. If every wrong parse misses a gold edge, at most about 2(1 − F1) do, and F1 ≥ 0.969 keeps that within 6.25%. A parse that only adds an edge (a third step on a 2-hop question) misses none, and with such parses the share can reach about 4(1 − F1). This assumes that parse errors are independent of the answerer's misses and that each makes the claim unsupported (a wrong step can still reach a gold answer). A positive floor does not make H3 undecidable, so 0.97 is not a condition for H3 to be decided. It is arithmetic about G4's path questions, while H4 is measured on held-out templates of every sentence type, a harder population.
      - **0.985:** the same bound without assuming that every wrong parse misses a gold edge: 4(1 − F1) ≤ 6.25% needs F1 ≥ 0.9844, rounded up to 0.985.
      - **0.95** or **0.90:** below the band where the floor is guaranteed. At 0.90 parse errors alone could put unsupported claims among the first 75%.
      - Open-text levels are far below all of these (WebNLG+ 2020 English text-to-RDF, Exact F1: 0.689 for the best submission, 0.723 reported later by ReGen). They are no bar for restricted English with gold graphs by construction.
      - **Why 0.97:** the errors a templated parser is most likely to make on a held-out template (a wrong relation, a wrong direction, a wrong or missing link, a dropped step) each miss a gold edge, so the assumption behind 0.97 covers them. A parse that only adds an edge is the exception, and P and R are reported separately, so such parses show as precision below recall. 0.985 guards against that exception too, but the bound it comes from is a worst case for G4's path questions, while H4 is measured on held-out templates of every sentence type, a harder population. A bar set that high could fail H4 for errors that do not threaten H3's floor. 0.95 and 0.90 leave room for parse errors alone to make the floor positive. If parses that only add edges do push the floor above 0 at F1 ≥ 0.97, rule 5's report (whose make-up of unsupported claims counts wrong steps) and the first reachability flag are recorded, so the record shows it. This reason uses only the arithmetic above and the published open-text levels, nothing from the preview.
    - **Why this population:** held-out templates are where a templated parser can fail. In-template sentences are close to a lookup, as MetaQA's steps were, and validation is optimistic because it selects. Strict typed edges with linking are what H3 consumes. Edge-level F1 is the proposal's metric; it names no averaging, so micro pooling is this note's choice, and it names the validation set, which this note replaces with held-out-template test for the reasons just given. The seed mean is G3's form.
    - **Reported, never deciding:** per-seed F1; P and R; a held-out-template cluster bootstrap interval (10,000 resamples, `default_rng(0)`); macro F1 over templates, with the minimum, and over relations; question-level exact-graph accuracy; results by sentence type; in-template test and validation; F1 and exact-graph accuracy on G4's text-input test questions, per stratum; the plan's off-the-shelf baseline (Feb 8) on the same test set, a reference outside the parameter-parity rule (general rules), reported as such; WebNLG.
    - **WebNLG (plan, Feb 10), reported only:** WebNLG 3.0 (WebNLG+ 2020) English, from `gitlab.com/shimorina/webnlg-dataset`, folder `release_v3.0/en`, licence CC BY-NC-SA 4.0. Official train and dev, and the semantic-parsing test `semantic-parsing-test-data-with-refs-en.xml` (752 triple sets, 2,155 texts: 28% seen categories, 21% unseen entities, 51% unseen categories, with Film among the unseen). The test is read once, inside G4's guarded run, and scored beside the published figures with `Evaluation_script.py` (Exact, Strict, Partial, Ent_Type) from the organisers' `github.com/WebNLG/WebNLG-Text-to-triples` at commit 6a409508885bcd7b3a5d8e42f599fe6c3c6b8564 (GPL-3.0), run from outside this repository and never copied into it, with its sha256 recorded. The plan's error counts (entity, relation, missing edge) are defined in the parser note. WebNLG has no link to `kb.txt` and cannot feed H3. The data's sha256 is recorded at download, and it stays in the git-ignored `data/`. A WebNLG fine-tune uses its own relation head and never feeds G4's parser. Downloading the data or the script needs my go-ahead.
    - H4 reads "accurately enough for H2/H3 to transfer". H2 failed (G2), so H4's transfer reading concerns H3 only.
  - **How the two parts combine:**
    - G4 passes only if both parts pass. The Status cell records each part's label.

      | H3 part | H4 part | G4 | The defect (sixth note) | The 100M model's text input |
      | --- | --- | --- | --- | --- |
      | pass | pass | pass | kept, as the emit/abstain gate only | as built |
      | pass | fail | fail (H4) | kept | restricted to the grammar's templates (the plan's G4 fail row: "Inputs are restricted to templated English"); H3 on graph input (G-1) reported beside it, as the proposal's risk table says |
      | any other label | pass | fail (H3, with its label) | dropped: the model has no consistency gate | as built |
      | any other label | fail | fail (both) | dropped | restricted, as above |

    - H3 is decided on text input in every case, as the gate is written. G-1 is reported under the same rule, with its own T and cut, and cannot change the status. "Not evaluable" and "at the floor" are fails: the defect is kept only if it helps, and neither shows that it does.
    - **Considered:** deciding the defect from graph input when H4 fails (the proposal's risk table). Not chosen, because the 100M model's gate acts on parsed text.
  - **Calibration, and the conformal τ (reported only):**
    - Calibration labels are read only inside the guarded run, before any test label. They fit T_s (seventeenth note) and τ_s.
    - Under the general rules, the calibration split is G4's validation split: it is disjoint from G4's test questions, and T_s and τ_s are the only values fitted on it. G4 therefore uses MetaQA's official test files as both; its MetaQA test figures come from 2,000 questions of each file (about 20%, 13% and 14% of the 1-, 2- and 3-hop files), drawn from the two thirds of each that form the test pool, and are not comparable with published MetaQA test results.
    - τ_s is fitted per seed, pooled over strata, for α ∈ {0.01, 0.05, 0.10}. A covered claim is emitted iff D ≤ τ. An uncovered claim is never emitted at a finite τ, because the No-paths rule abstains on it first; `triple_holonomy`'s 0 for it is not a defect. A calibration question's loss is 1 if it is emitted and unsupported, and 0 otherwise (also for a question with no claim). τ_s is the largest τ, among −∞ and the covered calibration claims' values of D, with (n·R̂(τ) + 1)/(n + 1) ≤ α, where n is the number of calibration questions in the deciding strata (6,000, or 3,000 if only MetaQA decides) and R̂ is the mean loss (conformal risk control with losses bounded by 1); emitting nothing (τ = −∞) always qualifies. The candidates are restricted because R̂ jumps up at an unsupported claim's D, so the qualifying values of τ in general have no largest element. For MSP_T, a claim is emitted iff log p ≥ τ, and τ_s is the smallest τ, among +∞ and the calibration claims' values of log p, that qualifies.
    - Reported on test: the risk and the coverage at τ_s. The guarantee, P(emitted and unsupported) ≤ α, holds marginally under exchangeability, which is only approximate here: one store is built from both splits' removals, replacements are drawn per split, and some topics are shared between calibration and test (their number is reported; in the dev recount, 540 of the 6,000 MetaQA test members).
    - **Why this split:** a seeded split of the test files is exchangeable with test by construction, which conformal control needs, and it fits max-softmax's temperature on the same mix of errors. Dev selected every Phase 3 choice, and synthetic validation will select the parser.
    - **Considered:** MetaQA dev with synthetic validation; MetaQA train.
  - **Emitter outputs (plan, Feb 16), reported only:**
    - Each claim's supporting subgraph is rebuilt deterministically from the same loaded pages and recorded: a forward pass keeps A₀ … A_h, and a backward pass from the claim keeps the step triples that lead to it (with revisits allowed, these are walks). A fallback claim's support is its last-relation triples.
    - An abstention names the first step at which the traversal's frontier is empty. Reported: on unanswerable questions, the share of abstentions whose named step is the removed layer j*.
    - The defect is taken over cycles from the topic to the claim in the store's graph, not "over the edges that support" the claim (proposal, Section 4.5). The proposal's wording is updated to match, as after the sixth note.
  - **Secondary, a fixed list, all reported, none decides:**
    - G-1 and G-2 under the same rule, with their own T and cut, and text minus graph;
    - FB_MSP and its split; WC and the no-cycle term; COV_MSP and RULE_G4; MSP_1 and the NLL-fitted T;
    - D, the nulls and the contrasts with own derivations left out; NL per null draw, and draw 0 alone;
    - per-stratum, per-label, per-template and within-stratum views; risk at 50%, 60%, …, 90% and the whole curves;
    - τ_s's test risk and coverage; the emitter's missing-edge share;
    - the plan's error analysis (Feb 23): claims from a wrong topic, from wrong steps, fallback claims, unsupported claims in the exactly-closing block, and supported claims abstained on at 75%;
    - the plan's ablations (Feb 24), each defined in a dated note before the guard.
    - Round-trip refinement, the frustration check and Z3 are not part of the gate's signal, which is the defect alone (seventeenth note). They are reported or ablated only.
  - **Test reads, and the guard on G4's inputs:**
    - Every Phase 4 test read happens inside G4's guarded run: MetaQA test questions, the synthetic test split and G4 path pool, WebNLG's test file, the off-the-shelf baseline's test F1, and F1 against the plan's K (Feb 9: the number of round-trip refinement steps, K ∈ {0, 1, 2, 3}). The plan's Feb 5–10 comparisons are made on validation only. K is chosen on held-out-template validation, ties going to the smaller K.
    - The grammar's held-out templates live in their own files, and tests check that training and selection code cannot read them. Validation has its own held-out templates, disjoint from test's.
    - **The guard:** a line `G4 test run: commit <40 hex>` in this file, under the eleventh note's rules: the named commit C4 is HEAD or an ancestor of it; no file outside `notes/` differs between C4 and HEAD; the working tree is clean; and the last such line counts. A new Phase 4 loader checks it before opening any G4 test input, and it has the eleventh note's tests. The `G3 test run` line does not open G4's inputs.
    - C4 contains every G4 script and test and the record of the parser's final weights. From the guard line to the record, everything is written only to the git-ignored `runs/phase4/`, and the record is committed once.
    - **If something fails after the guard opens:** if no code change is needed (for example a Kaggle session crashes), the step is rerun from C4, and the failed attempt's outputs are kept under its own name. If a code change is needed, the guard closes. The fix may only make the code do what this note already specifies, shown by a test that fails on C4 and passes on the new commit; it may not change any rule, threshold, size, draw, seed or recipe. A dated note records the failure, what had been read, and whether any test label, signal, H3 value or H4 value had been formed, and a new line names the new commit. The record lists every attempt with every value it formed; the first complete attempt whose code passes every test, the new ones included, decides. A retrain that fails its check is such a failure, and G4 has no status until a dated note finds the cause.
    - G3's test run comes before any Phase 4 commit outside `notes/` on the branch G3's guard reads; otherwise G3's own guard closes, and G3 needs a new line. No Phase 4 code outside G4's guarded run, and none of the later Phase 4 notes, reads G3's per-question test outputs or MetaQA's test texts, and I do not open either before G4's record. G3's scoring also gives the encoder's step accuracy per label (fifteenth note), which can show whether test templates are new; a later note that has seen it says so ("Later notes", below).
  - **Order of work:**
    1. This note. Then, before Phase 4: the ninth note's open item (what a G3 Hits@1 fail changes in the 100M model), in its own note.
    2. G3's test run, by 2027-01-30.
    3. The grammar note (plan, Feb 1): the templates, the sentence types, the held-out templates for validation and for test (at least 20 test templates per hop count), the G4 path pool's size (its sampling is fixed above) and the generator. If it is ready before G3's test run, it is committed before it; otherwise the order is disclosed.
    4. Data generation (Feb 2). The test split and the G4 path pool are generated with their sha256 recorded, and are not opened.
    5. The parser note (Feb 4): the architecture and parameter budget, the tokenizer, what "the pretrained Stage I encoder" means here (no Stage I encoder exists, and the Phase 3 encoder cannot read names), the tuning budget, the selection metric (edge F1 on held-out-template validation), seeds, the epoch cap, K, and the off-the-shelf baseline (named, with its download asked for). Then training and selection, on validation only.
    6. G4's code and tests, committed (C4): the set builder, a store builder that accepts entities with no triple, the retrain script, the "no page, no claim" wrapper, the signals, the decision, the guard and loader, the emitter outputs and the secondary list.
    7. A dry run on a stand-in built by the same code from MetaQA dev and synthetic validation, with the Phase 3 weights (no retrain) in a store built by the new builder from `kb.txt` minus the stand-in's removals, so that the unanswerable path, the no-page rule and the replacement are exercised, and with seeded random labels, as in the preview. No signal is scored against real labels on dev or validation before the record.
    8. The `G4 test run` line. Then: the set is built; I upload the removal list to Kaggle; the three retrains run (about 2.6 T4-hours); the stores are built; claims and signals; calibration fits; test labels; H4's test; WebNLG's test; the record, once; and a note recording the result.
    - Planned by 2027-02-27. If the record cannot be written by then, the gate's date moves in a dated note that changes nothing else and says what was late. Phase 4 code may be written on a separate branch before G3's test run and merged only after G3's record, so that G3's guard stays open. A reported-only item that is not in C4 is left out of the record, which lists it, and is never run on G4's test inputs later.
  - **The record,** `results/phase4/g4.json`, with LF endings, from a clean tree at the commit the guard line names: per seed, the store's and the parser's sha256; the sha256 of the evaluation set and of the removal list; the collateral and replacement counts; T_s and τ_s; H3's label with every value carried beside it, and rule 5's report with the make-up of unsupported claims; H4's number with its reported variants; G4's status; WebNLG's scores; provenance (commits, every attempt with the values it formed, dry-run naming, software versions); and the precision: strict FP32 for the models and every holonomy computation, TF32 off, float64 for log p. Per-question arrays go to `runs/phase4/`, holding per split, seed and question: stratum and id, gold topic and steps, answerable flag, parsed topic and steps, loaded page ids, candidate ids and their source, claim, label and every signal. A test recomputes every label from these arrays and the store.
  - **Later notes:** the grammar and parser notes add what this note leaves to them, and nothing else. They cannot change anything fixed here. A note written after G3's test result says that it was seen.
  - The label-free counts, the simulations and the review's recount behind this note were made in a scratch folder and are not kept in the repository, like the eighteenth note's reviews. Each count says what it read; all can be recomputed from `kb.txt`, MetaQA dev and train, the Phase 3 store and the recorded dev answerer arrays.
  - **Tables:** the Gates table's G4 cell is updated to "Unsupported-claim rate below max-softmax abstention at coverage ____ → **75%** of all test questions (fixed in the note of 2026-12-06, seventeenth), decided as in the note of 2026-12-08 (nineteenth): in every seed at least 75% of test questions carry a claim, the two-way bootstrap CIs of the seed-mean differences from max-softmax and from random rotations both lie below 0, both differences are below 0 in every seed, and both seed-mean point estimates are at most −1 point; parser edge F1 ≥ ____ → **0.97** (nineteenth note)". The Datasets table's WebNLG row is filled as above.
  - **Unchanged:** every pre-registered rule, threshold and gate; G4's coverage (75%), comparator, temperature and defect, as the seventeenth note fixed them (this note fixes what that note left open, leaves out baseline B's reported curve (under "Signals"), and overrides the fifteenth note's single store for G4 only); G2's result; and every record.
- **2026-12-21, twentieth note: baselines A and B: the code, the batch of 16, precision and hardware, and disclosures.** Written on 21 Dec 2026 before any trial of A or B began. It records the code and the choices fixed in it, all committed at `9627b37` before any trial, and makes one correction to the fifteenth note's wording. No rule, threshold or gate changes. No test question has been read. Approved by me on 21 Dec 2026.
  - **The code:** `phase3/baselines.py`, `experiments/baselines.py`, `tests/test_baselines.py` and the Kaggle generator `experiments/kaggle_baselines.py`, committed at `9627b37`.
    - **The exact count** (fifteenth note: recorded when the code is committed): 5,000,704 trainable parameters for A and for B with the 8,218-token vocabulary. They are counted by `rtvm.utils.count_parameters`, the function that counted the encoder. That is 0.03% above the encoder's 4,999,089, within 1%, so the width stands.
    - **The tokenizer library** is pinned in `requirements.txt` (`tokenizers==0.23.3`). The pin was in my working copy from 17 Dec, 21:31, before every dry run whose output is kept, and it was committed at `9627b37`.
    - **The tokenizer** was trained for the record once, from a clean tree at `9627b37`, on the 329,282 train questions and the 133,582 fact sentences. The file and its record are committed at `8858178` (`results/phase3/qa/baselines/`; LF sha256 `1b6fe148eb35…`). The file is byte-identical to the dry build's file of 17 Dec (`runs/phase3/qa/baselines/tokenizer_dry.json`), so there was no choice between tokenizers.
    - **The choices the fifteenth note leaves open** are fixed in the docstring of `phase3/baselines.py` (choices 1 to 12): the tokenizer's corpus and trainer; the added tokens' ids; how a question is split into pieces; initialisation, the embedding scale and the positions' layout; the block; a fact sentence's first token; what B's 2,048 tokens count; the order of an epoch's draws; decoding's tie and stopping rules; one optimizer group; the evaluation batches; and determinism.
    - **Tests:** the 33 tests of `tests/test_baselines.py` (37 cases on a CPU, and 5 more on a GPU) are committed with the code. They include checks that inference, and the building of B's contexts, reach neither the label nor the file's hop count.
  - **The batch of 16 (a correction of wording):**
    - The loss sentence (under "Loss") and the batch-size sentence (under "Tuning, seeds and runs") say the 16 sequences left over form "an epoch's last step".
    - The procedure for an epoch, two lines below the batch-size sentence, cuts the last chunk's final batch of 16 and then shuffles the order of all 1,809 batches. So the batch of 16 falls wherever the shuffle puts it.
    - The procedure governs: "an epoch's last step" should read "one step of each epoch, wherever the shuffle puts it". The code does this (choice 8).
    - Nothing else changes: that step's loss is still divided by its own loss tokens, and B still takes it as one micro-batch of 16.
  - **Precision and hardware:**
    - Training precision, fixed for both systems before their first trial: TF32 allowed, no bf16.
    - Every trial and seed of A and B runs on NVIDIA T4 GPUs on Kaggle, two runs at once, one on each T4 of a T4 x2 session. A T4 has no TF32, so training is in fact FP32. Each record logs its GPU and whether TF32 was in effect. If a run had to move to another GPU type, a dated note would say so before it does.
    - Kaggle's environment at the GPU check: Python 3.13.16, torch 2.11.0+cu130 (CUDA 13.0), NumPy 2.1.3, tokenizers 0.23.3, FAISS 1.16.0. Each record holds its own versions. My machine, where the tokenizer was trained, has Python 3.13.7, torch 2.8.0 and NumPy 2.3.3.
    - Every evaluation, and the encoder's predictions that build B's contexts, run in strict FP32 (TF32 off), as fixed.
      - The contexts' predictions run on Kaggle's CPU with torch 2.11, while the answerer's dev records came from my machine.
      - When the contexts are downloaded, I check whether their dev labels equal the labels behind the answerer's dev records of the same seed, and report the result.
    - **Not guaranteed to be bit-reproducible on a GPU:** deterministic algorithms are on, with warnings only. On the T4, PyTorch uses memory-efficient attention, whose backward pass PyTorch warns is not deterministic.
      - So a run repeated from the same seed can differ slightly. No A or B run has been repeated on a GPU.
      - A run continued from its checkpoint is not guaranteed to match an uninterrupted run exactly on a GPU. The GPU test, on toy data, requires their train losses to agree to within 10⁻⁴ (relative); the CPU test requires their losses and weights to be equal.
  - **Sessions and the deadline:**
    - Each Kaggle session has a training budget of at most 11 h (Kaggle stops a session at 12 h).
    - A run saves a checkpoint after every epoch and continues from it in the next session. The checkpoint holds its current and best-epoch weights, optimizer, scheduler, step count, early-stopping state, history, session log and every random state (PyTorch's CPU and CUDA, NumPy's, Python's and the run's generator).
    - A worker starts or continues a run only with at least 0.25 h (A) or 1.5 h (B) of the budget left.
    - A run does not start an epoch predicted to end after the budget. An epoch is predicted to take as long as the run's last epoch, its dev evaluation included, plus 10%. A run with no epoch yet always runs its first.
    - A run's record is written once, when it completes. The epoch cap, patience, minimum and selection are the same however a run is split.
  - **B's contexts:**
    - They are built once per encoder seed, in a CPU session at `8858178`. The same session also builds a `--limit 50` set from encoder seed 0 for the smoke runs, which is never recorded.
    - The inputs are the recorded store and the three encoder runs' weights (`trial_2`, which is encoder seed 0 by `select.json`, `seed_1` and `seed_2`), uploaded to a private Kaggle dataset. I checked them against their committed records before the upload, and the code checks them again before use.
    - The contexts' record holds each encoder's weights sha256 and the LF sha256 of `faiss_query_set.json`, taken when the contexts are built and checked against the committed file. B's records carry both, which closes the fourteenth note's gap for B.
  - **Disclosures:**
    - **A departure from the fifteenth note's order** ("tests committed before any training"): as with the encoder (sixteenth note), dry runs trained A and B on my machine on 17 Dec, at `ae6c97c` with the baseline code not yet committed (`--allow-dirty`; outputs in `runs/`, which git ignores). These were:
      - A with `--limit 100` (100 questions of each hop count and split, and 300 fact sentences): trial 0's settings for 2 epochs and trial 1's for 1 epoch;
      - B with `--limit 100`: trial 0's settings for 2 epochs. A second B dry run (trial 1's settings, `--limit 100`, 1 epoch) stopped before its first epoch ended, because the machine could not run it, and left no files.
      - These runs took 3 or 6 optimizer steps, inside the 1,000-step warm-up, so they barely trained. Every dev Hits@1 was 0. They read train and dev only.
      - The code changed after them and before `9627b37` (review fixes, the deadline rule, peak GPU memory in the session log). They were not rerun with the committed code, which first trained in the GPU check below.
      - **An overfit check** of A's network, outside `train_run`: 300 steps of 60 questions at 10⁻³, with no fact sentences and no warm-up, on 120 train questions (40 per hop count), scored on the same questions. It confirmed that the training and decoding formats agree (Hits@1 and step accuracy reached 1.0). It read no dev question, and its output was not kept.
      - None of these reaches a record.
    - **Dry builds,** also on my machine on 17 Dec: the tokenizer, and B's contexts from encoder seed 0 with `--limit 100` and `--limit 1000`.
    - **The GPU check** (a Kaggle session at `8858178`, before the contexts) ran three things, none of them recorded:
      - the tests: 42 passed, the 5 GPU cases included;
      - an A smoke run with `--limit 50` for 1 epoch;
      - a probe of B on random tokens at 32 × 2,080 tokens (4.67 GiB, 0.886 s per micro-batch).
      - Session 1 of the trials chain, and of the seeds chain, begins with A and B smoke runs of the same kind, also not recorded.
    - **Compute planning** used the dry contexts (`--limit 1000`) on 3,000 train questions. B's question sequences, with contexts truncated to 2,048 tokens and the first gold answer, average 1,220, 930 and 1,245 tokens for 1-, 2- and 3-hop. Scaling the probe's 0.886 s per micro-batch by these lengths, a B epoch's training steps take about 70 to 85 min on a T4, before the per-epoch dev evaluation.
  - **Unchanged:** every pre-registered rule, threshold and gate; every choice of the fifteenth note apart from the wording above; every record.

## G2 (H2) in full

**Hypothesis H2.** The holonomy defect of learned relation rotations carries information about whether a triple is true that is not already in RotatE's score or in the untyped graph structure around the triple.

**Scope of a pass.** In this model every relation type has one rotation, so a cycle's holonomy depends only on r and the relation types along the path: it is a learned path-rule feature. A pass therefore shows that learned holonomy adds information beyond RotatE and untyped structure. It does **not** show that holonomy beats typed path rules (PRA/AMIE-style). That stronger claim is tested in secondary analysis S3, and the paper makes it only if S3 also meets the primary criterion.

**What the data already says.** Sources: `notes/dataset_stats.md` and `experiments/structure_check.py`, structure-only checks run 2026-11-06 before any model was trained. The check uses 3,000 sampled test positives per dataset, with negatives drawn as below but without the fallback.

- **FB15k-237 has a construction artefact.** By construction, 0% of test positives have a direct training edge between h and t, but 1.2% of the negatives do. Positives' tails also have higher degree: median 87 against 48.
- **WN18RR has the opposite one.** 37.5% of test positives have a direct training edge, nearly all exact reverses: 37.1% have (t, r, h) in training. 0% of negatives do.
- **Whether a triple closes a cycle at all is a strong signal.** On WN18RR, 70.5% of positives but 2.7% of negatives close a cycle of length ≤ 3. On FB15k-237, the median number of length-≤3 walks among covered triples is 990 for positives and 216 for negatives. These are walks, not simple paths.

The baseline below therefore includes all of these signals, so that holonomy is credited only for what goes beyond them.

### Data

- **Splits:** PyKEEN's versions of the standard splits. These drop evaluation triples with an entity unseen in training (WN18RR: 210 of 3,134 test triples; FB15k-237: 28 of 20,466). Every paper-facing table also states the published sizes and the dropped counts.
- **Validation is split once, 50/50 by positive, seed 0:**
  - **V₁** is used for hyperparameter search and early stopping;
  - **V₂** is used only to fit the combiners and their feature standardisation.
- **Primary dataset:** FB15k-237. **Secondary:** WN18RR, analysed with the same procedure but not part of the gate.
- **Expectation, stated in advance:** holonomy should add little on WN18RR. No relation has an inverse partner or a 2-hop path pattern covering ≥ 80% of its triples. Only 70.5% of its test triples close a cycle of length ≤ 3, and its cycle and reverse-edge signals are already captured by the structure features. A negative WN18RR result is expected and will be reported as such.
- **No leakage through paths:** paths, cycles and every structure feature use **training triples only**. No validation or test triple is ever part of a path, a training cycle or a count.

### Negatives (false triples)

- **Count:** for each evaluation positive (h, r, t), 5 head replacements (h′, r, t) and 5 tail replacements (h, r, t′), giving 10 negatives per positive.
- **Sampling:** replacements are drawn uniformly without replacement from the entities seen in that role for r in training: heads of r for h′, tails of r for t′.
- **Filtering:** any candidate that is a known true triple in train, validation or test is discarded and redrawn.
- **Fallback:** a role pool can be too small to supply 5 distinct valid replacements. In the 2026-11-06 check this happened for 459 of the 6,000 sides (3,000 positives × 2 sides) on FB15k-237. The remainder is then drawn uniformly from all entities not already used for that positive and side, with the same filtering, and flagged. The fallback rate is reported for validation and test.
- **Reuse:** negatives are generated once with seed 0, saved to disk and used unchanged by every model. Validation negatives are built the same way from the validation split.

### Paths and cycles

- **Path definition:** a path is a simple path from h to t in the training graph. The graph is treated as undirected, since a cycle may cross an edge backwards using U^T, and as a multigraph, where each fact is its own edge. Length cap: **L ≤ 3** edges.
- **Own edge excluded:** when the triple being scored is itself a training triple (training cycles in the loss, and S3), its own edge is removed before its paths are searched, so a triple never supports itself.
- **Up to K = 32 paths per triple, chosen by length tier:** length 1 first, then length 2, then length 3, until 32 are chosen.
  - A tier that fits entirely in the remaining slots is taken whole.
  - The first tier that overflows is sampled uniformly without replacement (seed 0), and later tiers are not used.
  - Reason: uniform sampling over all paths would pick length 3 almost every time. In `structure_check.py`, the median share of length-3 walks among a covered triple's length-≤3 walks is 99.7% on FB15k-237 and 95.8% on WN18RR (walks, not simple paths). In the Phase 1 noise test, clean scores grow as √L.
- **Exact counts** n₁, n₂, n₃ of simple paths of each length are recorded for every triple. A triple is **covered** when n₁ + n₂ + n₃ > 0.
- **Reuse:** paths are sampled once with seed 0, saved to disk, and shared by every model that computes a holonomy.
- **Triple holonomy score:** the mean of ‖H_c − I‖_F over the triple's sampled cycles, where H_c closes the path with the evaluated edge. Sensitivity analysis: the median.
- **No paths:** a triple with no path of length ≤ 3 has no holonomy score and is never treated as clean.

### Models

- **Holonomy model:** one block-diagonal rotation per relation type (2 blocks of 64, d = 128) and one state per entity. It is trained on training triples and training cycles only, with the loss of proposal Section 5.2. The loss terms, their search ranges and all fixed values are written in `configs/g2_holonomy.yaml`.
- **Baselines:** RotatE (primary, commutative) and QuatE (secondary, noncommutative), both via PyKEEN. Their search ranges are in `configs/g2_rotate.yaml` and `configs/g2_quate.yaml`.
- **Parameter budget:** every model's trainable parameter count, counting stored tensor elements as `rtvm.utils.count_parameters` does, is within ±5% of the holonomy model's. Embedding dimensions are set by this budget and are not tuned.
- **Tuning budget:** 20 random-search trials per model over its config ranges. A model's score in a trial is the grouped AUC (defined below) of its own triple score on V₁: RotatE's and QuatE's PyKEEN `score_hrt`, and the holonomy model's triple holonomy score. For the holonomy model only covered V₁ positives count, each compared against its covered negatives; a positive with no covered negative is skipped. Training evaluates on V₁ every 10 epochs, stops after 5 evaluations without improvement, and runs at most 1,000 epochs. These rules are the same for every model.
- **Seeds and hardware:** seeds 0, 1, 2; the same training data and hardware for every model. Seed s of every model is used together: B₀ and B₁ for seed s use RotatE run s and holonomy-model run s.

### Primary test (the gate)

- **Structure features**, computed from training triples for every positive and negative:
  - covered (0/1);
  - log(1 + n₁), log(1 + n₂), log(1 + n₃);
  - the shares of lengths 1, 2 and 3 among the triple's sampled paths;
  - log(1 + degree) of h and of t, where degree is the number of training facts touching the entity;
  - **null holonomy:** the same triple holonomy score on the same saved paths, with every relation's rotation replaced by a Haar-random rotation (`rtvm.synthetic.random_rotation`, 2 blocks of 64, seed 0, the same for all seeds), and 0 for uncovered triples. It absorbs anything the holonomy score encodes through path count and length mix alone.
- **RotatE feature:** RotatE's `score_hrt`.
- **Holonomy feature:** the holonomy model's triple holonomy score, set to 0 for uncovered triples. The "covered" flag tells the combiner it is missing. The holonomy model's own single-triple score ‖U_r ψ_h − ψ_t‖ is not a feature: it is a RotatE-like score, and including it would test a second embedding rather than holonomy. It is reported in S8.
- **Two combiners.** Each is a logistic regression on features standardised with V₂ statistics (L2, C = 1.0), fitted on V₂ positives and negatives only:
  - baseline B₀ = RotatE + structure;
  - candidate B₁ = B₀ + holonomy.
- **Grouped AUC.** For each positive: the fraction of its 10 negatives scored below it, with ties counting ½. Then the mean over positives. Pooled AUC is secondary, because it rewards per-relation recalibration that carries no information about individual triples.
- **Statistic:** Δ_s = grouped AUC(B₁) − grouped AUC(B₀) on the full FB15k-237 test set, covering all positives and all their negatives, covered or not, for seed s. Δ̄ is the mean over the 3 seeds.
- **Confidence interval:** a cluster bootstrap with 10,000 resamples (RNG seed 0) over **relations**. Each resample draws relations with replacement and takes all their test positives with their negatives. The same resample applies to all 3 seeds and both combiners, and Δ̄ is recomputed within each resample. The 95% CI is the percentile interval.
- **Smallest effect of interest:** 0.005 grouped AUC.
- **Decision:**
  - **pass:** the CI's lower bound is ≥ 0.005 **and** Δ_s > 0 in each of the 3 seeds;
  - **negligible:** the CI is entirely above 0 but its lower bound is below 0.005;
  - **fail, no added information:** the CI contains 0;
  - **fail, holonomy hurts:** the CI is entirely below 0.

  There is one primary test. The secondary analyses cannot turn a fail into a pass.
- **Timing:** the test split is touched for the first time only after all of the following are committed:
  - the G2 scripts (negative and path generation, feature computation, combiners, bootstrap);
  - the saved negatives and paths;
  - the three configs.

  The commit hash is recorded in a dated note above before the first test evaluation. Gate date: 2027-01-02.

### Secondary analyses (reported whatever the gate says)

1. **S1:** the same test on WN18RR. It has only 11 relations, so its relation-cluster CI is wide and is reported as such.
2. **S2:** grouped AUC on the covered subset only, with the counts of covered positives and negatives, and pooled AUC on the full set.
3. **S3, typed path rules:** B₀ is extended with a rule feature, and the primary test is repeated against it.
   - **Estimation set:** up to 300 training triples per relation (uniform, seed 0), each with 10 role-matched negatives built from training data with the same rules as above. Paths come from the same sampler, with the own edge excluded.
   - **Confidence of a pattern p** (a sequence of relation types, with directions) for relation r: among the estimation triples of r whose sampled paths contain p, the fraction that are positives.
   - **Rule feature:** the maximum and the mean confidence over the patterns on the triple's sampled paths, and 0 with the covered flag when uncovered.
4. **S4:** results by path length (cycles of length 2, 3, 4), and the whole test repeated with L ≤ 2.
5. **S5:** QuatE in place of RotatE in both combiners.
6. **S6:** holonomy computed from RotatE's and from QuatE's learned relation rotations on the same paths. This separates the scoring rule, noncommutativity and the cycle-term training.
7. **S7:** per-relation grouped AUC. On WN18RR, this compares triples whose exact reverse (t, r, h) is in training against the rest.
8. **S8:** filtered MRR and Hits@1/10 for every model, for comparison with published results, including the holonomy model's single-triple score.
9. **S9:** results with flagged fallback negatives excluded, and B₁ with the holonomy feature in quantile bins, to catch non-monotone effects.
10. **S10:** the holonomy model with dense rotations (3.80M parameters, outside the 2.0M budget), with the primary test repeated and the size difference stated.
11. **S11:** the primary statistic with a two-way (relation × entity) bootstrap, as defined in the notes of 2026-11-17 and 2026-11-18. It is conservative, is reported next to the primary CI and cannot change the gate.

## Method choices fixed in advance

- **Localisation with learned or noisy rotations** uses `localise_corrupted_edges(..., threshold=None)` (mean cycle score per edge). Edge scores are averaged within each cut-pair group (`cut_pair_classes`) and groups are ranked. With m the number of distinct non-bridge groups that contain a corrupted edge, recall is the fraction of those groups among the top m ranked groups. Bridges are excluded from recall and their share is reported separately. (The G1 test above uses the counting mode on exact rotations, as specified before this change.)

## Datasets and splits

| Dataset | Source | Split used | Notes |
| --- | --- | --- | --- |
| FB15k-237 | PyKEEN loader (Microsoft release `FB15K-237.2.zip`) | standard train/valid/test, PyKEEN-reduced | drops 9 valid, 28 test triples (entity unseen in training) |
| WN18RR | PyKEEN loader (ConvE repository `WN18RR.tar.gz`) | standard train/valid/test, PyKEEN-reduced | drops 210 valid, 210 test triples (entity unseen in training) |
| MetaQA | github.com/yuyuz/MetaQA (its Google Drive folder): `kb.txt` and the vanilla text questions | 1/2/3-hop, official train/dev/test | bake-off link-prediction split of `kb.txt`: `saved/metaqa/` (seventh note); NTM and audio versions not used (ninth note) |
| WebNLG | gitlab.com/shimorina/webnlg-dataset, folder `release_v3.0/en` (WebNLG 3.0 / WebNLG+ 2020, English; CC BY-NC-SA 4.0) | official train and dev; semantic-parsing test `semantic-parsing-test-data-with-refs-en.xml` (752 triple sets, 2,155 texts) | reported only, never deciding (H4, nineteenth note); test read once inside G4's guarded run and scored with the organisers' `Evaluation_script.py` (GPL-3.0, pinned commit), run outside this repository; no link to `kb.txt`; kept in the git-ignored `data/` |
