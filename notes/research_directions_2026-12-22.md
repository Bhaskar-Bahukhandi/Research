# RTVM-100M: why the findings came out this way, and how to improve them

Research report, 2026-12-22. Written by Claude, an AI assistant, from a multi-agent research workflow: 2 diagnosis agents, 10 literature agents, 5 idea generators, a curator, 5 reviewers, and a drafting, critique and revision step.

This is **not a protocol note**. It changes no rule, threshold or gate, and none of its directions was adopted.

**Status.** The project was stopped on 2026-12-22, after this report, and the report was committed as the last record. At that point baselines A and B had finished trials session 1; its run records are in that Kaggle session's output, not in this repository. Trials session 2 was still running on Kaggle, and its output was not collected.

The exploratory numbers in it were computed by the agents on validation data (G2's V1/V2 halves) and on training data only. They are not records. Before any of them is reported, it must be recomputed by committed code, under a dated note.

Spot-checks made after the workflow (2026-12-22):
- **Data access.** An audit of the agents' scripts found reads of training triples (hash-checked against the manifest), the V1/V2 validation files, saved G2 weights, MetaQA `kb.txt` and the train question files. It found no access to any test split, to `runs/abstention`, or to the forbidden loaders.
- **Recent preprints.** Four abstract pages were opened and confirmed to exist with the claimed content: arXiv 2612.07574, 2610.37656, 2601.18987 and 2610.35523.
- **Quota.** One correction was applied to the quota arithmetic (section 3(g) and the budget check).

**How to read the sources.** Every number below comes from one of three places:
- the project's own records, as digested;
- earlier research passes that opened and checked a source;
- small synthetic checks run by those passes.

Labels used in the text:
- *(judgment)* or *(speculative)*: an opinion, not a measurement.
- *(unreviewed)*: a 2026 preprint read at abstract or HTML level only.
- *(unverified)*: found by search only; the source was not opened.

No new test-split data was read for this report.

**Terms used throughout.**
- *Relation-tied*: one rotation `U_r` per relation type, shared by every edge with that label.
- *Cycle word*: the signed sequence of relation labels met going round a cycle.
- *Free reduction*: deleting adjacent pairs `r r⁻¹`.
- *Holonomy* `H`: the product of rotations around a cycle. The *defect* is `||H − I||_F`.
- *B0*: the G2 combiner with RotatE plus structure features.
- *Rules*: typed path-pattern confidences, in the style of PRA and AMIE.
- *V1/V2*: the two validation halves used in G2.

---

## 1. Executive summary

**Does anything here go beyond what published systems or frontier labs can already do? No.**
- *MetaQA (Hits@1, 1/2/3-hop).* Small specialised systems are already at the ceiling: TransferNet scores 97.5/100/100 and NSM 97.1/99.9/98.9. LLM-based systems come close: KB-BINDER-R (Codex, 5-shot) scores 92.9/99.9/99.5 and StructGPT (ChatGPT) 97.1/97.3/87.0. The page system reaches the same ceiling, but only with a hand-coded answer rule.
- *Termination (H5).* GPT-5 and Claude Sonnet 4.5 are reported to score comparably to the top verification tools on SV-COMP termination (arXiv 2601.18987; abstract only). RAINFALL reports 333 of 358 with an LLM (unreviewed).
- *Abstention (H3).* AbstentionBench reports that abstention is unsolved even for frontier models. The question is open, but the defect has not been shown to help.

The core idea was to use a relation-tied holonomy defect as a truth or abstention signal. It failed for reasons that can now be derived, not just observed:
- the defect is a constrained version of a path-rule table;
- many cycles cancel for any choice of rotations: about 40% of FB15k-237 validation cycles (30% of train cycles; 48% on WN18RR train);
- invertible maps collapse toward the identity on symmetric and transitive relations. This explains WN18RR, but only a small part of the FB15k-237 null.

One point is central to reading any G4 result. G4 scores rotations from the bake-off link predictor, which was never trained for cycle consistency. The proposal's trained holonomy model is not part of G4 (section 2.5).

**The most promising directions:**
1. **Turn the G2 null into an equivalence result, backed by an exact but elementary nesting proposition** (S04, S03). This is mostly CPU work, run on Kaggle rather than the local PC. S04's end-to-end ρ needs 1–2 T4-hours. TMLR accepts papers without requiring novelty.
2. **Make G3 and G4 interpretable before their test runs** (S02, S01). Run baseline B on the page system's own pages, and add source-flag comparators to G4.
3. **Build a positive-control "phase diagram"** (S09) showing where holonomy can beat rules. Start with a 1–3-day count of how many real claims have any informative cycle.
4. **Move consistency checking to settings where it is well posed:** entity-specific round-trip checks (S11) and noisy stores (S06, S07).
5. **Use FP16 mixed precision for every new run** (S05). The T4 has no BF16 or TF32.

**Honest odds** *(judgment)*:
- A breakthrough by May 2027 is unlikely.
- A G4 pass is very unlikely; an earlier pass put the chance well under 10%.
- A sound, publishable paper is realistic if effort shifts now.

**Single next step:** file S02's pre-declared readings in a dated note. Then, before the G3 test run, run S02's dev diagnostics on the current best B checkpoint (3–8 T4-hours). This GPU time competes with B's registered runs (see the budget check in section 5).

---

## 2. Why things failed

### 2.1 The defect only sees relation labels

For a triple `(h, r, t)` closed by a path with word `w = s_1…s_L`:

`H = U_rᵀ U_w,   U_w = U_{s_L}···U_{s_1},   g(w,r) = ||H − I||_F = ||U_w − U_r||_F`

No entity state appears in this formula. Changing every entity's frame (`U → g_t U g_hᵀ`) only conjugates `H`, so the defect is gauge-invariant and cannot see entities. A synthetic check gave 4.260569 both before and after the change. G2's triple feature is therefore

`D(h,r,t) = Σ_w π_w(h,t) · g(w,r)`,

a fixed weighting of the triple's path-pattern shares `π_w`.

Rules use the same shares but give each pattern its own free weight `c(r,w)`. `D` is therefore a rule table whose weights are forced to be distances between products of 237 generators. It can add anything over rules only if that constraint itself carries information. Mathematically, `D` is PTransE's path-relation energy (2015) with rotation composition in place of addition, and without PTransE's path-reliability and `Pr(r|p)` factors.

Evidence on FB15k-237 V2. These come from one trial and seed (trial 4, seed 0) on validation; they are exploratory and decide nothing.
- Spearman correlation between the defect and rule confidence: −0.32. The sign is the expected one: higher defect goes with lower confidence. Within relations the mean is −0.22, negative in 81% of 170 relations. The alignment is weak, not reversed.
- Univariate grouped AUC: 0.583 for the defect, 0.811 for rule confidences averaged the same way.
- Gain beyond B0: +0.0000 for the defect, +0.0085 for rules. The registered S3 analysis on test gave +0.0107 for rules.

### 2.2 Many cycles close for every possible rotation

`H = I` for every choice of rotations exactly when the word `r⁻¹w` freely reduces to nothing, for example when a path backtracks through a hub (`r r⁻¹ s s⁻¹`). On V2 this holds for 43.1% of positive and 40.4% of negative cycles. On train it holds for about 30% of cycles, and for 48% on WN18RR train.

On every other word, Haar-random rotations give a defect of about 16 (√(2d) at d = 128). B0's "null holonomy" feature is therefore approximately `16(1 − π)`, where `π` is the cancelling share. The noise is about 0.09/√K over K sampled cycles, and the largest absolute difference from the value computed by word reduction was 0.015. The learned defect is exactly `(1 − π)·ḡ`, where `ḡ` is the mean defect over the non-cancelling cycles. Three consequences follow.

- **Dilution and mis-ranking.** Cancelling patterns have mean rule confidence 0.143, against 0.095 for the rest, yet the defect scores them as perfectly consistent. Rules computed on cancelling cycles alone add +0.0021 beyond B0. No holonomy can give these cycles their own per-pattern weights, although their share still enters a mean-aggregated defect as dilution.
- **Blind tuning.**
  - On the V1 selection metric, the rotation-free cancellation indicator alone scores 0.535. The learned rotations' recorded score is 0.5676; a recomputation gives 0.5713, and the gap is float32 trace rounding.
  - The metric's structural range is also narrow. Under the stratified cycle AUC, perfect geometry could reach only about 0.751, and uninformative geometry already scores about 0.534 (both approximate).
  - The observed ~0.567 is therefore only about 15% of the achievable range. Hyperparameter search saw little of what the rotations learned.
- **MetaQA.** Every head is a film, so the schema is a star (a tree), and almost every cycle word reduces to nothing. Non-trivial words arise only through 4,797 tails that appear under more than one relation and 42 entities that are both heads and tails.
  - Only 34.5%, 42.8% and 51.3% of 1-, 2- and 3-hop claims have any non-cancelling cycle.
  - About 47% of claims sit in blocks that close exactly, and about 81% of those claims are wrong. "Defect = 0" therefore marks the least trustworthy claims, which is why AUROC is 0.355, worse than chance.
  - Three-hop composites cancel as well: `U_Y U_Xᵀ U_X = U_Y`.

### 2.3 Anchoring on entity states only copies the model's own score

With edge residuals `ε_i` along the path,

`| ||U_r ψ_h − ψ_t|| − ||(U_r − U_w) ψ_h|| |  ≤  Σ_i ||ε_i||`.

An entity-anchored defect therefore tracks the model's own triple score, up to path-fit noise. A signal that only says "r equals the composition of w" is already held by any embedding that fits its path edges.

Two caveats:
- The bound is loose on FB15k-237, where residuals are large (RotatE MRR is 0.31). The redundancy is shown empirically, not proven (confidence: medium).
- The abstention preview on FB15k-237 is consistent with this, as a hypothesis: D_own reached AUROC 0.515, against 0.820 for max-softmax. Some records describe the preview's D_own as the ψ-free word defect. If so, this bound does not apply to it, and section 2.2 explains the result better.

### 2.4 Invertible rotations collapse toward the identity

The Cayley map `U = (I − A)(I + A)⁻¹` can never produce eigenvalue −1. Two consequences follow.
- Exact closure of a symmetric relation can then be reached with finite parameters only by `U_r = I`.
- Transitivity (`U² = U`) forces `U = I` for any invertible map.

Exact closure on all facts would also force "co-role" siblings to share one state. On FB15k-237 that would merge 14,505 entities into 143 classes, the largest holding 97.7% of them. On WN18RR it would merge 40,559 entities into 3,643 classes.

What was observed:
- 27 of 32 symmetric or transitive FB15k-237 relations collapsed (median `||U − I||` of 0.026, against 1.41 for the others).
- On WN18RR the defect is below 0.05 on 99% of rows, and its AUC equals the Haar null's (0.838 vs 0.839). In effect it is a coverage indicator.
- Tuning chose small α2 values (0.147 and 0.028), which made the identity solution cheap.

Limits of this explanation:
- **Collapse explains WN18RR, but only a minor part of the FB15k-237 G2 null.** Collapsed relations cover 4.7% of V2 positives, and the defect does better on them (0.672 vs 0.579).
- **The holonomy model was also a poor link predictor.**
  - On FB15k-237 its single-triple MRR was 0.096, against 0.311 for budget-matched RotatE (published: 0.338).
  - On WN18RR its MRR was 0.0002, and true-fact distances (median 6.90) were no smaller than those of random tails (6.73).
  - The WN18RR S1 null therefore tested a collapsed model, not holonomy.

### 2.5 G1 tested a different noise model, and G4 tests something narrower than the proposal

- **G1's setting.** G1 gave each edge its own rotation and corrupted the group element on a correct edge. That is the synchronisation setting, where cycle methods have proofs. CEMP, for example, recovers exactly when fewer than 1/4 or 1/5 of each edge's 3-cycles are corrupted.
- **Benchmark noise is mostly different.** Most benchmark noise protocols (CKRL, KGTtm, CAGED, PaTyBRED) corrupt an endpoint under a shared, correct label. There are exceptions: CCA's random noise also replaces relations (verified), and TripleNet reportedly does too (unverified). Real stores also contain vertex-level conflations, such as the 744 films in kb.txt with more than one year (S14).
- **A general limit, by reasoning not yet checked against run records.** A claim edge that lies on no cycle (a bridge) has no holonomy for any choice of maps. Holonomy can flag *contradicted* claims, but not *unsupported* ones.
- **G4's actual mechanism is different.** Its unsupported claims are mostly 3-hop fallback claims and type-consistent parse errors. Their direct edge or their own derivation closes exactly, so they sit in the zero-defect block (protocol.md:1540–1543, 1609). This is why "defect = 0" marks the least trustworthy MetaQA claims (section 2.2).
- **G4 does not test the trained holonomy model.** G4 uses the bake-off model's rotations, which were never trained for cycle consistency. The trained holonomy model (D_hol) is not in G4 (protocol.md:1276–1278, 1348). A G4 result is therefore about the cycles of a link predictor, not about the proposal's trained holonomy.
- **Abstention preview (validation only; it decides nothing).**
  - The defect's AURC was worse than max-softmax's by +0.2256 on FB15k-237 and +0.3066 on MetaQA, with every CI above 0.
  - Its differences from the random-rotation null were +0.0120 and −0.0029. G4 requires ≤ −1 point.

### 2.6 Not the causes: word order and aggregation

`||H − I||_F² = 2d − 2 tr H` depends only on the conjugacy class of `H`. Near the identity, `H ≈ exp(Σ±X_s − X_r + ½·commutators)`, so to first order the defect ignores word order. Three observations show that this is not the problem:
- On trained FB15k-237 rotations, commutators make up 41% of `||U_a U_b − I||`, yet the defect is within 5.8% (length 2) and 3.8% (length 3) of its commutative approximation.
- Holonomy built from QuatE's non-commuting rotations fails too.
- With rule confidences as the per-pattern values, mean aggregation reaches 0.8105, against 0.7770 for rule_max. The bottleneck is the values, not the averaging.

### 2.7 The QA side was largely decided by design

- **G3.**
  - The question encoder behaves like a 49-way template lookup: every dev template also occurs in train.
  - The answerer hard-codes MetaQA's answer rule. With a correct parse, Hits@1 equals 1 minus the KB artefacts; 242 of the 243 1-hop dev misses are title collisions.
  - The Hits condition can fail only if B beats the page system by more than 2 points.
    - On 1-hop dev figures, B's Hits@1 would have to exceed about 0.9957. On test, the threshold is the page system's test Hits@1 + 0.02.
    - On 2- and 3-hop, B would need more than 1.0.
    - B's partial trials are at 0.365–0.508 on dev after 5–7 epochs, and trial 1 was still rising.
  - The recall comparison pits a relation-filtered walk against unfiltered nearest neighbours over averaged keys (3-hop recall@10: 0.9702 vs 0.6255).
  - Ranking by entity id does as well as the learned rotations on 2- and 3-hop questions.
  - **Parameter parity is nominal.** The page store holds about 5.5M trained parameters that are not counted, plus a hand-coded rule. B has about 10.0M including its retrieval encoder. A has 5.0M, about 42% of them in embeddings.
- **Baseline A is limited by exposures, not capacity.**
  - kb.txt holds about 1.8 Mbit, against A's 5.0M parameters.
  - Published capacity laws need about 100–1,000 exposures per fact. A gets at most 20, all as forward-only sentences.
  - Every 2- and 3-hop question needs at least one backward lookup, which forward-only training does not teach (the "reversal curse").
  - A's 0.146 plateau sits near a label-prior floor (mean 0.152). An earlier pass computed this floor, and it should be rechecked.
  - Early stopping with patience 3 on Hits@1 likely halted some trials inside that plateau. A's runs are still partial.
- **Baseline B is slow because it runs in FP32 on CUDA cores.**
  - Turing has no TF32 or BF16, and FP32 attention on the T4 (sm75) gets no tensor cores, so an epoch takes 81–89 minutes.
  - The split of that time is an estimate. A 20-step torch.profiler trace on Kaggle would confirm whether the leftover ~0.6 s per micro-batch is FP32 attention plus throttling.

---

## 3. Improvements by area

### (a) The consistency signal (H2)

1. **Bookkeeping that should become standard (free).**
   - Free-reduce every cycle word.
   - Report the cancelling share separately. Up to noise, it *is* the null feature.
   - Treat words that reduce to a single letter as length-1 patterns.
   - Use only irreducible cycles in selection metrics.
   - Always print the Haar or untrained value next to the learned one.
   - Add a **per-relation conjugation null** alongside the pre-registered random-rotation null; never replace it. The null maps `U_r → Q_r U_r Q_rᵀ`, with `Q_r` a block-diagonal Haar rotation. It keeps each relation's rotation angles, its rank and every cancellation, and destroys only the alignment between relations. A reviewer checked this numerically. The twenty Haar draws stay G4's deciding control; the conjugation null (NL_conj) is reported only.
   - `saved/g2/*/valid_negatives.npy` is int32. Cast it to int64 before key arithmetic such as `r*(2R+1)^3`, which otherwise overflows.

   Bookkeeping alone will not rescue the defect:
   - De-diluting it raises the univariate AUC only from 0.581 to 0.604.
   - A defect built from irreducible cycles only, with per-relation recalibration, reaches 0.684 univariate but still adds about 0 beyond B0.
   - Any future claim must therefore be measured against the S3 rule bar, not against B0.
2. **State the limit once, exactly (S04): a nesting proposition, exact and elementary.**
   - *Setting.* Relation-tied maps, any class function `χ` with `χ(g⁻¹) = χ(g)`, and mean aggregation.
   - *Statement.* `S = Σ_k π_k χ(ρ(k))` is linear in the cycle-class shares `π_k`, including the cancelling class. So `B1 = B0 + βS` is a constrained member of `CSM = B0 + Σ_k w_k π_k`, and CSM's unpenalised training log-likelihood is at least B1's for every `ρ` and `χ`.
   - *Prior work.* The invariant-theory part is known (Levy 2003; Le Bruyn–Procesi; Aslaksen–Tan–Zhu). Cite it rather than prove it.
   - *What to report.* Report a **capture ratio**, ΔAUC(B1)/ΔAUC(CSM), with a bootstrap or Fieller CI. Its denominator is only about +0.0065 to +0.0085, so pre-declare an "inconclusive" outcome.
   - *Wording.* Do not call the CSM gain a "ceiling". A cross-fitted CSM gives a lower bound on the best achievable gain, not an upper one.
3. **Fix the algebra, if any holonomy work continues.**
   - Allow eigenvalue −1: `U = D·cayley(A)` with a fixed sign diagonal `D`, the exponential map, or Householder products.
   - Use projections for transitive relations (Rot-Pro).
   - Or use non-invertible restriction maps (Knowledge Sheaves), so that `r r†` means "shares an r-value" rather than "identity".

   Two constraints, both checked by a reviewer:
   - A generic L-hop composite of rank-k maps has codimension `max(0, d − L(d − k))`. With `k = d/2`, every generic 2-hop composite is vacuous, and 3-edge paths need `k > 2d/3`.
   - At `d = 128`, entity states alone use 1.86M of the 2.0M parameter budget. The maps must therefore be structured, for example `F_r = diag(m_r) Q` with one shared `Q`.

   Kernel lemma: the pattern `r′ r′† r ⇒ r` holds exactly when `ker F^h_{r′} ⊆ ker F^h_r`, which is a functional dependency. Group models give such patterns defect 0.
4. **Train on the gate's own comparison.**
   - Contrast words at a fixed `r`, using role-matched entities and their own paths, or fit `P(r|w)` with cross-entropy.
   - Add PTransE-style path-reliability (PCRA) weights.
   - Bound α2/α1, and add an anti-collapse floor for non-symmetric relations.
   - Log the share of relations with `||U_r − I|| < 0.1` at every evaluation.
5. **Model the right quantity when fitting rules with geometry (S10).**
   - *Which confidence.* *Walk-level* rule confidence counts closed walks with multiplicity, as in the S10 Poisson model. It equals `C(cycle class) / P(body walks)`. This identity does not hold for AMIE/PCA standard confidence, which counts distinct (x, y) pairs.
   - *Why it matters.* `C` is unchanged when the cycle is rotated; `P(body)` is not. In a toy KB, `nationality ⇐ born_in.city_in` and its rotated twin share `C = 1,829` but have walk-level confidences 0.914 and 0.091. A class function should therefore model the class-level lift, with `log P(w)` as a fixed offset.
   - *Free step (0), which is also a stop rule.* If fewer than about 20% of rated pairs share a cycle class, class tying is nearly vacuous; stop.
   - *Capacity sweep.* Keep the sweep at about 8 or more pairs per parameter: O(4), or O(8) with q = 1.
6. **Reweight cycles only where cycles are dense.**
   - Averaging defects over cycles is exactly CEMP's starting estimate. CEMP then reweights each cycle by `exp(−β·Σ corruption of its other edges)`.
   - In a 40-node synthetic SO(3) check at 50% corruption, this raised corrupted-edge AUC from 0.907 to 0.970 at about 9.3 triangles per edge, but only from 0.599 to 0.602 at about 1.3.
   - KGs are probably the sparse case. That is an inference an earlier literature pass judged plausible; it has not been measured on project data.
7. **Further mathematical options (unranked, untested here).**
   - *Log-determinant of the connection Laplacian.*
     - By Forman's and Kenyon's results, the determinant expands over cycle-rooted spanning forests, with each cycle weighted by a function of its holonomy.
     - `log det` is a gauge-invariant, differentiable aggregate over all cycles at once, instead of a sampled mean.
     - The expansion is proven for line bundles and SL(2). No such expansion is proven for SO(d) with d > 2.
   - *HodgeRank-style filling.* Treat cycles closed by trusted rules as 2-cells. The harmonic residual then means "inconsistency not explained by rules", which targets the beyond-rules bar directly.
   - *Curvature controls.* Ollivier or Forman curvature is a cheap control for local density. It checks that a cycle feature is not just a proxy for how many short cycles a triple has.

### (b) Tasks where consistency can matter

- **Error detection in a noisy store, mapped by noise type (S07, reduced).** Corrupt 5% of FB15k-237 train, one noise type at a time:
  - type-matched tail (N2, a sanity check);
  - relation swap within a type signature (N5);
  - direction flip on non-symmetric relations (N6);
  - entity conflation (N7).

  Prediction: the relation-tied defect matches the Haar null on N2 and does better only on N5 and N6. Rules match or beat it everywhere.

  Drop three noise types, each for its own reason:
  - Random noise (N1) is solved by type and relation-profile features, so it says nothing about cycles.
  - "Similar" noise (N3) needs a text encoder.
  - Adversarial noise (N4) contaminates the labels: adversarial tails include true unseen facts that cannot be filtered out without a test split. CCA already covers it.

  N5 may not be new either: CCA's random noise includes relation replacement (verified), and TripleNet reportedly injects relation errors (unverified).
- **Selective QA over supported-but-false claims (S06).** The one job that support-checking cannot do is reject a claim that a *wrong store* entails.
  - *Computing reliability.* Claim reliability is `Rel(c) = P(some derivation path is entirely clean)`. It can be computed exactly only if edge clean-probabilities are independent: by noisy-OR at 2 hops, and at 3 hops by conditioning on the edge states of the smaller first or last layer. Above about 16 first-layer edges, use Monte Carlo instead. General s–t reliability is #P-hard.
  - *Why recalibration is needed.* Detector errors are correlated through shared embeddings, so independence fails. Report Rel as a bound on P(true) only after claim-level recalibration.
  - *Main caveat.* Support count and s_sup have AUROC near 0.5 by construction, so beating them is close to guaranteed. The scientific test is Rel against min-hop learned edge trust, measured by AUGRC and ECE. The topic also overlaps heavily with KG error detection (CKRL, KGTtm, CAGED).
- **Entity-specific transports: round-trip verification (S11).** See section 4.8.
- **Natural vertex conflations (S14).**
  - In kb.txt, 744 of the 15,868 films with a year have more than one.
  - 78.7% of multi-year films with directors have several directors, against 4.0% of single-year films.
  - Test whether each film's neighbour-implied states form one cluster or two. Calibrate the test by resampling centred residuals within degree strata; the raw-shuffle null was badly miscalibrated.
  - The test must beat a count baseline that already reaches AUROC 0.872.
  - Retrain the store without release_year first, so the hidden years do not leak in.
- **Typed max-flow certificates (S12).**
  - *Score.* `S(t) = Σ_b w_b·flow_b(h → t)` over rule bodies `b`.
  - *Per-edit bound.* One edge edit changes `flow_b` by at most `m_b(ρ)`. This bound is tight and was checked exhaustively on small graphs. Let `c(ρ) = Σ_b |w_b|·m_b(ρ)`, and let `c_max` be its maximum.
  - *Conditions.* The certificate needs `w_b ≥ 0` (or `c` defined with `|w_b|`, as above) and frozen rule bodies and weights.
  - *Certificate.* Under those conditions, t* survives any k edge edits when `LB_k(S(t*)) > max_{t′} UB_k(S(t′))`. With the per-edit bound, this holds whenever the plain score margin exceeds `2·c_max·k`. The condition is tight for k = 1; for k > 1 it is sufficient but not tight.
  - *Threat model.* Rules are frozen and edits are made at query time. This must be stated.
  - *Compute.* No GPU is needed; the CPU work runs on Kaggle.
  - *A claim to avoid.* It is wrong to say that knowledge in weights "cannot" have such guarantees: Deep Partition Aggregation certifies retrained ensembles.

### (c) Abstention (H3/G4)

The nineteenth note already contains the strongest fix, FB_MSP: abstain first on questions with no claim, then on fallback claims. It also already contains:
- tie-aware risk at the cut, in expectation;
- reachability flags;
- 20 null draws;
- per-seed operating-characteristic simulations.

The additions below have been corrected by review. They are reported only, and must be filed before the G4 guard (S01).

**Context that limits any G4 reading:**
- **Which rotations.** G4 scores the bake-off model's rotations, not the trained holonomy model (section 2.5).
- **Entity linking.**
  - On text input, about 12% of claims can be lost. Even with true topics and steps, only about 85% of questions carry a claim.
  - H3 can therefore come out "not evaluable", which counts as a fail for reasons unrelated to holonomy (protocol.md:1544, 1551–1553).
  - 389 1-hop dev topics are unseen in train, and there are 3,081 name groups that differ only in case.
- **Fallback design flaw.**
  - The 3-hop fallback emits the topic's own Y-values. 466 of 600 unanswerable 3-hop dev questions carry a fallback claim, 315 of them with a single candidate.
  - A symbolic abstention rule, "abstain when traversal reaches nothing", would remove these self-made unsupported claims.
  - It cannot change the registered G4, but it should shape the 100M model's emission policy.
- **Test-split hygiene.** G4's calibration and test questions both come from MetaQA's official test files, which G3's test run also reads (protocol.md:1680, 1704). This is disclosed, but it breaks the spirit of "test splits are used once". Anything "fit on the calibration split" below is fitted on test-derived data that shares topics with G4's test questions.

**Additions:**
- **Restate the structural fact.** By the label definition, `P(U=1 | F=T, x) ≤ P(parse wrong | F=T, x)`, where F=T means the claim came from traversal.
  - On graph input, any ordering that answers traversal claims first reaches risk 0 at 75% coverage, provided `P(F=T) ≥ 0.75`.
  - Corrected floors: fallback claims make up about 5.19% of questions, and about 3.50% have a single candidate. If MSP's block of log p = 0 claims fits inside the cut, its risk at 75% coverage is therefore at least about 4.7 points.
  - Drop the "Bayes-optimal" wording; as stated, it is false.
- **Add FB_c.** Order traversal claims by isotonic-calibrated parser confidence `c`, then the fallback claims. `c` can only be defined in the parser note (Feb 4).
- **Add H3-inc**, an incremental test.
  - Baseline model F0 (logistic): source flag, `c`, log MSP, candidate-set size, an "uncovered" flag and hop count.
  - Extended model F1 = F0 + [D, v], where `v = 1` if some cycle's word is non-trivial. For Cayley blocks, non-trivial means non-trivial in the free group. For RotatE it must mean non-trivial in the commutative sense, because commutators also cancel there.
  - Fit both models on the calibration split (test-derived; see above). Never cross-fit on test.
  - Prediction: |gain| < 0.3 points.
- **Better null and reporting.**
  - Report the conjugation null with 199 draws, next to the 20 registered Haar draws, with `p = (1 + #{null ≤ observed})/200`.
  - Stratify by `v` and by source.
  - Add E-AURC and AUGRC, because AURC over-weights confident failures.
- **Restate the operating characteristic of the deciding rule**, already simulated in the nineteenth note. P(pass) is 0.000–0.046 with no effect, 0.15–0.43 with a true 1-point effect, and 0.65–0.997 with 2 points. The rule reliably detects 2-point effects, not 1-point ones.
- **Certified coverage by Learn-then-Test.**
  - Use fixed-sequence testing over a coverage grid, with α ∈ {0.02, 0.05} and δ = 0.1.
  - Binomial p-values on claims are invalid when claims within a question are dependent, as they are whenever answers are set-valued. Use per-question losses, such as the false-discovery proportion, with Hoeffding–Bentkus or Waudby-Smith–Ramdas p-values.
  - Conformal risk control bounds P(answer AND wrong), not the error rate among answered questions.
- **No futility rule.** It conflicts with the nineteenth note's order of work and would save only about 2.6 T4-hours of retrains.

### (d) Retrieval and QA (H1/G3, baselines A and B)

- **Decompose B (S02).** Write `H = cov·a_in + (1 − cov)·a_out`, with B's weights fixed, under four contexts: FAISS pages, the page system's pages, gold pages and an empty context.
  - `cov` is the share of questions whose context contains a gold answer.
  - `a_in` is reading accuracy, and `a_out` is accuracy from the weights alone.
  - Comparing H(B, page-system pages) with H(A) is the cleanest learned-reader test of H1 the project can run.
- **State plainly what the Hits condition can do.** It cannot fail on 2- and 3-hop, where B would need more than 1.0, and it is very unlikely to fail on 1-hop.
  - FAISS 1-hop dev recall@10, with oracle steps, is about 0.9213. On dev figures, B therefore exceeds 0.9957 only if its accuracy from weights on uncovered questions is at least (0.9957 − 0.9213)/(1 − 0.9213) ≈ 0.945.
  - On test, the threshold is the page system's test Hits@1 + 0.02, not 0.9957.
  - The earlier bound, which set that accuracy to 1, was vacuous.
- **Make the seed comparison like for like.**
  - Report the store's uncounted ~5.5M parameters and its hand-coded rule next to A's 5.0M and B's ~10.0M.
  - On dev, the page system's seed spread is zero, because its encoder is perfect and only encoder seeds vary. A's and B's seeds vary the learned knowledge itself.
  - Vary the store's training seed too, so that "mean over 3 seeds" compares like with like. This needs a dated note.
- **Fix A's training format before claiming anything about "knowledge in weights".**
  - Add reversed fact sentences ("tail inverse-relation head") and paraphrased formats. Physics of LMs 3.1 saw QA extraction rise from 9.7% to 96.6% with five paraphrases plus sentence permutation. That result used 124M–682M models and 540–1,350 exposures per person on synthetic biographies, not 5M models with 20 exposures, so it shows the direction of the effect, not its likely size.
  - Allow written-out intermediate entities.
  - Use a decaying learning rate.
  - Stop on dev loss, or with a longer minimum number of epochs.
  - Check whether A's 1-hop accuracy on backward labels sits at the label prior, which is about 0.
  - These changes apply only to new, separately pre-registered runs.
- **Make the store's geometry matter (S13), framed as an incomplete-store link-prediction study.** The reviewer rated S13's coset-composition maths *flawed*: coset composition cannot express "a different film", and the k = d/2 arm is vacuous.
  - On a seeded 50% drop of kb.txt (dev only), compare exact traversal with CQD-style beam search (CQD unverified). Candidate answerers:
    - the store's Cayley rotations;
    - RotatE;
    - ComplEx-N3;
    - an SE-style compressive model with k = 3d/4;
    - AnyBURL-style rules;
    - an ensemble that uses traversal if it returns anything, else CQD.
  - Do not expect composed-map answerers to help on 3-hop. By a reviewer's own count on dev 3-hop questions, 77.4% have a topic film with its own Y-value, and in 37.1% some own value is gold. Any continuous composite ranks the own value at or near the top.
  - The EmbedKGQA KG-50 figures conflict. Two earlier passes read Hits@1 of 83.9/91.8/70.3 in the EmbedKGQA PDF. KGT5's Table 5 lists EmbedKGQA at 70.6/54.3/53.5, possibly a reproduction, and notes that the original splits were never released. The conflict is unresolved, so cite neither figure as a target.
- **Add an edit test.** Change about 1% of facts and measure accuracy on the affected questions without retraining. This is the property external memory should actually deliver, and it is cheap for the page store.

### (e) Parser and program synthesis (H4/H5)

- **H4 (S15).** A deterministic grammar parser scores 1.0 on in-grammar input only because it is given the grammar. Held-out templates are not a lookup for a learned parser. The real gap is that H4 says nothing about out-of-grammar input, such as NTM or LLM paraphrases. A lexical/structural split is still a useful breakdown:
  - Draw held-out templates by a seeded random draw.
  - Tag each template mechanically as lexical (its derivation shape occurs in train) or structural (a new shape).
  - Fix a structural share before generating data, for example at least 1/3 per hop count.
  - Report the CFQ divergences `D_A = 1 − C_{0.5}` and `D_C = 1 − C_{0.1}`, where `C_α = Σ p^α q^{1−α}`. Seq2seq parsers score 0–12% on COGS structural types, against 91–97% on lexical ones.
  - The nineteenth note fixes H4's measure, so these are added breakdowns only.
- **G5.**
  - **Fix the decision rule.** The proposed rule, "the CI lower bound must exceed m", passes with probability about 0.021 when the true gain equals m. Use G4's form instead: the CI excludes 0 **and** the point estimate is at least m.
  - **Size the test set for the corrected rule.** The table below gives the n needed to detect Δ against 0 (paired McNemar, α = 0.05, 80% power):

    | gain Δ (points) | discordance ψ | n to detect Δ vs 0 |
    |---|---|---|
    | 10 | 0.20 | 155 |
    | 6 | 0.14 | 303 |
    | 5 | 0.12 | 375 |
    | 3.5 | 0.10 | 639 |

    Under the corrected rule, these n give P(pass) of only about 0.50 when the true gain equals m (rechecked at m=5, ψ=0.12, n=375; m=10, ψ=0.20, n=155; m=3.5, ψ=0.10, n=639). Size the gate by P(LB > 0 and Δ̂ ≥ m) at an expected effect above m. For example, ψ = 0.12, m = 5 and a true gain of 8 points give P(pass) ≈ 0.83 at n = 150.
  - **Expect a small effect.**
    - The closest published analogue, RAINFALL (unreviewed), gained about +3.5 points from refinement over reject-only, and +9.4 over a single query.
    - Other analogues are less encouraging. In ITP 2026 (LLM+ACL2s), the no-feedback configuration ranked in the top four and full history hurt. Olausson et al. found self-repair gains modest once cost is counted.
    - A 5-point margin therefore has low power.
  - **Choose a language where termination can differ.** It must allow while loops or general recursion with declared measures. In a total language both arms terminate 100% of the time.
  - **Use a strong baseline.** The generate-then-verify arm must include LP ranking-function synthesis, so that it is not a straw man.

### (f) Statistics and methodology

- **G2 as a formal equivalence result (S03, post hoc).**
  - Per-seed gains are −1.96e-5, −7.83e-5 and +9.8e-6. The item SE is 4.40e-5, and the seed-aware 90% half-width is 1.05e-4.
  - The smallest effect ruled out is about 1.3e-4 AUC (about 2.0e-4 with the two-way interval), 25–37 times below the 0.005 bar.
  - The 0.005 bar was a pre-registered superiority bar, not an equivalence margin. A TOST at ±0.005 is post hoc and must be labelled as such.
  - Across all variants, the envelope is about [−0.0021, +0.0002]. Three variants are reliably *negative*: holonomy built from RotatE's rotations, holonomy built from QuatE's, and the binned features.
  - S03 re-analyses the stored G2 gate outputs and reloads no test triples (see note 8 in section 5).
  - Suggested wording: "equivalent to zero, and slightly harmful in some variants".
- **Why there are so many trial and seed runs, and what they buy.**
  - Three seeds support "every seed" robustness rules. They cannot estimate seed variance: with n = 3, the 95% interval for the true SD runs from 0.52 to 6.28 times the sample SD.
  - G2's paired contrast had a seed SD of 4.5e-5, against 0.0017 for B0 alone. That was only because B1 nests B0, and it does not carry over to the G3 or G4 contrasts.
  - B's registered work is 4 trials plus 2 seeds, each up to 20 epochs at about 85 minutes, or up to about 170 T4-hours. Two-thirds of that (~113 h) goes to tuning trials and one-third (~57 h) to seeds 1–2. The cost driver is the 85-minute FP32 epoch.
  - Keep the registered three seeds. Any cut needs a dated deviation note.
- **Rules that require every condition to pass lose power.** Six conditions, each with power 0.9, all pass together 53% of the time if independent, and 68% of the time at correlation 0.5.
- **Other cheap hygiene.**
  - Compute Monte Carlo p-values as (b+1)/(m+1).
  - Where there are only about 20 clusters, add a wild-cluster or t(G−1) check. With 5–30 clusters, cluster-robust tests reject about 10% of the time at a nominal 5%.
  - Report gate quantities on seeds 1–2 alone. This exposes the winner's-curse bias from using the best tuning trial as seed 0.
  - Select models on continuous metrics such as dev NLL, not on Hits@1 during plateaus.
  - Use the label-prior floor as the zero point for A.
- **Where to publish.**
  - TMLR states that novelty is not required and judges the evidence.
  - The Insights from Negative Results in NLP workshop held its seventh edition in 2026; no 2027 call was found.
  - ICBINB's latest edition was at ICLR 2026; no 2027 event is listed as of 2026-12-22.

### (g) Compute and engineering on the T4

- **Run everything on Kaggle, including CPU work.** The owner's PC crashes under heavy load. Every "CPU" item in this report must therefore run in Kaggle CPU sessions, not locally:
  - S04's CSM over about 143k pattern pairs;
  - S09's grid;
  - S12's 10–20 CPU-hours;
  - S03's 199-draw refits.
- **Use FP16 autocast with GradScaler for all new runs** (the 100M model and the add-on studies), pre-registered before their first run. Nothing already registered changes, so no equivalence test is needed.
  - Measured T4 matrix-multiply rates are 41.6 TFLOPS in FP16, against 7.17 in FP32.
  - PyTorch's memory-efficient attention uses tensor cores on sm75 only in 16-bit.
  - The end-to-end gain is unmeasured. One pass's Amdahl model gives 2.1–3.4×, another pass 3–5×. Measure it in 10-minute windows with clock speeds logged, because T4s throttle within seconds.
- **Avoid BF16.** `torch.cuda.is_bf16_supported()` returns True on a T4 through emulation. Memory-efficient attention rejects BF16 below sm80, which pushes attention onto the slow math path.
- **Skip four changes:**
  - *Truncating the last block.* It would save about 22% of B's FLOPs, but it helps only B-like runs, which registration freezes in FP32. It gives nothing for LM pretraining, where every position carries a loss.
  - *Gradient checkpointing.* It is slower.
  - *Sequence packing.* Length sorting already leaves about 0.13% padding (in a simulation with assumed lengths).
  - *DDP for sweeps.* Two independent runs per T4×2 session already scale perfectly.
- **The quota counts session time once on T4×2 (checked).** Trials session 1 ran 10.91 h with both GPUs busy for most of it (about 20 T4-hours of work). It used about 10.9 h of quota: 39,410 s in total, including a 0.03 h GPU check. One quota hour therefore buys up to two T4-hours when both GPUs are kept busy.
- **Successive halving:** put the first rung at 40% or more of the budget. Short evaluation horizons bias tuning, and A has a long plateau.
- **100M budget.** `C ≈ 6ND(1 + n_layer·n_ctx·d/N) ≈ 7.13e17 FLOPs` for N = 1e8 parameters, D = 1e9 tokens, 12 layers, d = 768 and context 2,048.
  - At an assumed FP32 rate of 2.3–4.5 TFLOP/s, that is about 44–86 T4-hours, against about 13–25 with AMP.
  - B's measured FP32 rate is about 2.0 TFLOP/s, below that range. At 2.0 TFLOP/s the run takes about 99 T4-hours.
  - A pipeline-diagnosis pass estimated 2.2–2.4 TFLOP/s assuming 2,048-token sequences. The two estimates differ mainly in assumed sequence length.
  - Checkpoint at least hourly.

---

## 4. Ranked portfolio of reviewed ideas

How to read the table:
- These ideas were reviewed, not verified.
- *Score* is the reviewer's 1–10 rating after checking prior work and the maths.
- *Novelty* is one of: already done, partly done, or unclear. "Unclear" usually means the search budget ran out.
- *Maths* is the reviewer's soundness rating. "Fixable" means errors were found and are corrected in this report.
- *Compute* is in T4 GPU-hours unless marked CPU. All CPU work runs on Kaggle.

| Rank | Idea | Novelty | Maths | Feasibility | Compute | Effort | Score |
|---|---|---|---|---|---|---|---|
| 1 | S02 Make G3 interpretable: decompose B, counterfactual contexts, held-out templates | partly done | fixable | stretch (timing) | 3–8 | 1.5–2 wk | 7 |
| 2 | S04 Nesting proposition plus capture ratio for relation-tied cycle scores | partly done | fixable | feasible | 1–2 + CPU | ~2 wk | 7 |
| 3 | S09 Positive-control phase diagram plus real-KG coordinates | unclear | fixable | feasible | mostly CPU | 2–3 wk | 7 |
| 4 | S15 H4 structural splits; G5 decision rule and power | already done (methods) | fixable | feasible | 3–9 | ~1.5 wk | 7 |
| 5 | S01 G4 mechanism note (FB_c, H3-inc, conjugation null, LTT) | partly done | fixable | feasible | CPU | 1–1.5 wk | 6 |
| 6 | S05 Compute plan (AMP, quota check, 100M budget) | already done | fixable | feasible | 1–2 | ~1 wk | 6 |
| 7 | S08 Knowledge Sheaves comparison (Tier 1, official code) | partly done | fixable | stretch (Tier 1 only at d ≈ 48 or with structured maps) | 6–10 | ~1 wk | 6 |
| 8 | S11 Round-trip (forward/backward) verification with bidirectional training | partly done | fixable | stretch | 12–24 | 3–4 wk | 6 |
| 9 | S03 G2 equivalence statement plus variance note | already done | fixable | feasible | 0 GPU | ~1 wk | 5 |
| 10 | S06 Supported-but-false selective KGQA with reliability | partly done | fixable | stretch | 10–15 (reduced) | 4–5 wk | 5 |
| 11 | S07 Noise-type map for consistency detectors | partly done | fixable | stretch | ≤12 + CPU | ~2.5 wk | 5 |
| 12 | S12 Typed max-flow edit certificates | unclear | fixable | feasible | 0 GPU, 10–20 CPU-h | ~3 wk | 5 |
| 13 | S10 Representation ladder for rule confidence | partly done | fixable | feasible | CPU | 2 wk (time-boxed) | 4 |
| 14 | S13 Incomplete store (KG-50), as a link-prediction study | partly done | flawed | stretch | 8–15 | 3–4 wk | 4 |
| 15 | S14 Conflated-entity detection in kb.txt | unclear | fixable | feasible | ~1 + CPU | ~2 wk | 4 |

Not ranked (weaker or too costly):
- cycle-consistent alignment across three or more KGs;
- date-offset harmonic extension on CoDEx;
- a multi-hop "missing-mass" hallucination law;
- internal holonomy of a small transformer;
- a capacity-law forecast for A and B;
- the mathematical options in section 3(a), item 7.

### 4.1 S02: make G3 interpretable (rank 1)

**Formulation.** For each hop count, `H(ψ, ρ) = cov(ρ)·a_in + (1 − cov(ρ))·a_out`, where `ψ` is the reader and `ρ` the context. Define `cov` two ways: a gold path is present, or the gold answer string is present. Contexts:
- ρ_F: FAISS pages, as B was trained;
- ρ_P: the page system's pages under predicted steps;
- ρ_G: pages under gold steps;
- ρ_0: an empty context;
- ρ_CF: ρ_G with every mention of the gold answer replaced by another tail of the same relation that the decoder can emit.

Derived quantities:
- the retrieval effect, `R_B = H(B,ρ_P) − H(B,ρ_F)`;
- the reader gap, `H(rule,ρ_P) − H(B,ρ_P)`;
- the memorisation ratio, `MR = p_o/(p_o + p_s)`, on 1-hop questions B originally answered correctly, where `p_o` and `p_s` are the shares still giving the original and the substituted answer;
- the attribution gate, `g = 1[B's answer is in traverse(B's context, topic, B's steps)]`.

**First experiment.** File the pre-declared readings below in a dated note before looking at any diagnostic. Then:
- Use 3,000 stratified dev questions per hop and the current best B checkpoint.
- As a distribution-shift check, fine-tune B for one epoch on ρ_P contexts (about 1.5 T4-hours).
- Retrain the encoder with 20% of templates per label held out.

Pre-declared readings (reported, not gated):
- B is reader-limited on a hop if `H(B,ρ_G) < H(rule,ρ_G) − 2 points`.
- There is a "retrieval effect" if `R_B ≥ 10 points` at 3 hops.
- B relies on its weights over its context if `MR ≥ 0.5`.
- Page-system claims are limited to seen templates if held-out-template step accuracy is below 0.95.

**Closest prior work.**
- Longpre et al. 2021: counterfactual answer substitution and MR.
- RoG: constrained BFS. WebQSP F1 drops from 70.81 to 49.69 without planning.
- STaG-QA: MetaQA tests no unseen relation paths.

**Risks.**
- B was trained only on FAISS contexts, so the other contexts shift its input distribution.
- Using NTM dev questions needs a dated note that lifts the ninth note's exclusion, and the owner's approval to download.
- The STaG unseen-path split is uninformative here: the closed 49-label encoder and B's prefix tree both score 0 on unseen paths by construction.
- This work competes for GPU time with B's registered runs.
- The label-prior floors (0.059/0.098/0.300) must be recomputed.

### 4.2 S04: nesting proposition and capture ratio (rank 2)

**Formulation.** The proposition is in section 3(a), item 2; it is exact and elementary. Two corollaries were checked numerically:
- Cyclic rotations of one word tie rules with different conclusions: `a·b ⇒ r`, its rotation and `r·b⁻¹ ⇒ a` all gave 0.40003.
- Along fitted edges, `|x_uᵀ T_π x_v − ||x_u||²| ≤ ||x_u||·Σ||ε_e||` holds exactly (worst ratio 0.976 over 2,000 draws).

Cite the invariant theory rather than re-proving it. Levy 2003 covers Wilson loops for the O, U and Sp groups; Le Bruyn–Procesi and Aslaksen–Tan–Zhu cover invariants under simultaneous conjugation. The model's SO(64)×SO(64) blocks add per-block traces and Pfaffians, but these are still functions of the words, so the data-processing argument stands.

**Scope.** Use FB15k-237 and WN18RR, where the paths already exist. Add CoDEx-M and GraIL counts only if time allows, and skip NELL-995.

**First experiment.** Every setting must be fixed in a dated note first. Then, on V2 validation, with a 2-fold relation-cluster cross-fit repeated 5 times, measure:
- the capture ratio, with a bootstrap or Fieller CI and an "inconclusive" outcome, for the trained holonomy and for rotations taken from RotatE and from QuatE;
- the tying cost, ΔAUC(rules) − ΔAUC(CSM);
- the commutative cost;
- the gain from transported inner products (feature block 6);
- the best achievable relation-tied ρ, trained end-to-end through the logistic combiner on V1 (1–2 T4-hours).

Run the CSM, over about 143k pattern pairs, on Kaggle CPU. Cast the int32 negatives file to int64 first (section 3(a), item 1).

**Falsification.**
- If B1's in-sample log-likelihood exceeds that of the unpenalised CSM, there is a bug.
- If block 6 adds at least +0.003 with CI > 0, that refutes the practical claim of Corollary 2. The prediction is at most +0.001.
- An end-to-end ρ whose capture-ratio CI sits near 0 would close only part of the question. It rules out relation-tied holonomy with mean aggregation, under this cycle sampler (paths of at most 3 edges, at most 32 per triple), on FB15k-237. Entity-conditioned transports (S08, S11) lie outside the proposition.

**Closest prior work.**
- PTransE.
- EmbedRule, RLvLR and IterE, which score rules by composing relation matrices.
- ExpressivE: functional maps capture only compositional definitions.
- arXiv 2610.37656 (unreviewed).
- HSR (unreviewed). An earlier pass read zero-shot cycle verification of AUROC 0.57–0.58 on FB15k-237 v1–v4. The abstract gives "up to 0.6321" across the 12 GraIL inductive benchmarks, and 0.9826 contradiction AUROC on synthetic complexes.

**Risks.**
- The point that G2's bar was nearly unpassable must be labelled post hoc. Rules on irreducible cycles add about +0.0065, and the trained holonomy captured about 0% of that.
- Every result is relative to the cycle sampler.

### 4.3 S09: positive-control phase diagram (rank 3)

**Formulation.**
- A finite group G (A5, or S5 × Z8 with 960 entities) acts on itself. Each relation is one group element `g_r`, and clean triples are `(x, r, g_r x)`, so every cycle closes in a faithful representation.
- Experimental knobs:
  - coarseness μ: relations are defined only up to a normal subgroup, which makes them many-to-many;
  - completeness κ;
  - noise type: endpoint swaps vs label swaps;
  - the number of relations, R.
- Verifier: a three-state verifier (unchecked / consistent / contradicted) on the bijective core, meaning relations whose functionality and inverse functionality are at most 1.5.
- Proposition: a wrong tail `t′` gives holonomy `h t′⁻¹ g_r ≠ e`.

**First experiment.** File Step 0's stop rule and the grid in a dated note first.
- *Step 0 (Kaggle CPU, 1–2 days).*
  - On FB15k-237, WN18RR and MetaQA (train and validation), count three things: the core share, each relation's symmetry rate, and the share of claims with an informative core cycle of length at most 4.
  - **If that share is below 5% everywhere, stop real-data holonomy work.**
- *Step 1 is largely done already.* The diagnosis checked collapse of symmetric relations on existing checkpoints: 27 of 32 symmetric or transitive relations collapsed (Spearman −0.49). It does not need to be scheduled again.
- *Step 2 (Kaggle CPU).* Run a grid:
  - κ ∈ {0.3, 0.5, 0.7} × μ ∈ {0, 0.3} × R ∈ {4, 16};
  - parametrisation ∈ {G2's low-rank Cayley, full Cayley, sign-flip Cayley or the exponential map};
  - involutive generators absent or present;
  - 3 seeds.

  Arms: learned, oracle, free rules, rules shrunk toward holonomy, RotatE and the Haar null.

  Predictions:
  - plain Cayley loses at least 0.05 AUC when involutions are present;
  - learned holonomy beats rules by at least 0.05 only at κ ≥ 0.5 and μ = 0;
  - at μ = 0.3, |gain| < 0.01.

  If learned holonomy fails even at κ = 0.7, μ = 0 with the exponential map, H2 is closed in general.

**Why it matters.**
- Plain Cayley cannot produce eigenvalue −1. In the 7-dimensional faithful representation of S5 × Z8, 645 of its 960 elements have that eigenvalue.
- In a reviewer's toy (single seed, speculative), learned closed-word AUROC was 1.000 at κ = 0.7 but only 0.534–0.629 at κ = 0.3. Sparse data may leave the representation unidentified.

**Closest prior work.**
- CEMP, MPLS, HodgeRank, DihEdral and CLUTRR.
- The synthetic S4 results of arXiv 2610.37656 (unreviewed): corrupted-triangle AUC of 0.99, against a 0.76 cap for commuting scores.

**Risks.**
- The real core is probably tiny.
- Oracle results overstate what learned rotations achieve.
- The CoDEx kinship arm (P40, P26, P3373) should run only if at least 2,000 edges lie on short cycles.

### 4.4 S15: H4 and H5 that measure generalisation (rank 4)

**Formulation.** The H4 and G5 designs are in section 3(e). Additions:
- Report a deterministic Earley or CKY parser as the in-grammar reference, on validation and on G4's text input.
- Report the neural parser against the grammar parser on NTM dev paraphrases, under a dated note. This is the out-of-grammar test that H4 itself lacks.
- For G5:
  - Use Z3 to check that each declared measure is bounded below and strictly decreases.
  - Define equal compute as pass@T at T ∈ {1k, 4k, 16k} sampled tokens, with 4k primary, plus the same verifier wall-clock cap per task.
  - Use a seeded task generator with a difficulty axis: single linear measure, sum, lexicographic, nonlinear.

**Falsification.**
- Structural F1 below 0.97 while lexical F1 is at least 0.97: report "lexical recombination only". H4's label is unchanged.
- The neural parser never beats the grammar parser on any input: H4 is uninformative about learned parsing.
- G5 passes only if the paired McNemar 95% CI excludes 0 and the point estimate is at least m. Suggested m: 3 points.
- Choose n so that P(LB > 0 and Δ̂ ≥ m) is at least 0.8 at the pilot's expected effect, with ψ at the pilot's 80% upper bound. For example, with ψ = 0.12, m = 5 and a true gain of 8 points, n ≈ 150 gives about 0.83.

**Closest prior work.**
- Parsing: CFQ, Yao & Koller, CSL, Attempto, and Shin et al. (paraphrase into a controlled sublanguage).
- Termination: LOOPY (of 281 programs: GPT-4 alone 17%, with a checker 64%, Ultimate 84%, union 91%), RAINFALL, Synquid, VerMCTS (pass@T) and LP ranking functions (Bagnara et al.).
- Feedback loops: ITP 2026 (LLM+ACL2s) and Olausson et al. on self-repair.

**Risks.**
- Building a Z3 checker is a tight fit for the schedule.
- H5's claim can only be "small-scale co-synthesis at matched compute"; the coupling idea itself is published.

### 4.5 S01: G4 mechanism note (rank 5)

**Formulation.** As in section 3(c): FB_c, H3-inc, the conjugation null, stratification by `v` and by source, E-AURC/AUGRC and Learn-then-Test certified coverage. The primary G4 rule and the twenty Haar draws are unchanged.

**First experiment.**
- Post hoc and labelled exploratory: split the preview's MetaQA arm by free-group `v`, and its FB15k-237 arm by commutative `v`.
- Label-free: on the dev stand-in, count the share of fallback claims with `v = 1`. This bounds how much room D has on the decisive 3-hop block.

**Falsification.**
- If H3-inc passes in every seed with CI > 0, that is exploratory evidence that D carries information beyond the source flag and parser confidence. The registered H3 verdict comes only from G4's primary rule.
- If FB_MSP is not at risk 0 at 75% coverage on graph input, the structural premise is wrong. In that case, report the measured rate at which fallback claims are unsupported.

**Closest prior work.**
- The nineteenth note's own FB_MSP.
- Learn-then-Test, E-AURC, AUGRC and Phipson–Smyth Monte Carlo p-values.
- Kamath et al. 2020: a learned calibrator answers 56% of questions at 80% accuracy, against 48% using softmax.
- GrailQAbility and RetinaQA.

**Risks.**
- `c` exists only from the parser note (Feb 4).
- Reviewers may see the new comparators as moving goalposts. Keep them strictly reported-only.
- The calibration split is test-derived and shares topics with G4's test questions.

### 4.6 S05: compute plan (rank 6)

**Formulation.** As in section 3(g).

**First experiment.**
- Free checks first:
  - the quota question is already answered (section 3(g)): a T4×2 session costs its wall time once;
  - re-rank the logged A and B trials by dev NLL at epoch 5 or 8, and see whether that picks the same trial as the registered rule;
  - take a 20-step torch.profiler trace of B on Kaggle.
- Then run 10-minute windows on a 100M-shaped and a B-shaped model over {FP32, AMP} × {deterministic algorithms on, off} × {torch.compile off, on}. Log tokens/s, clocks and power.

**Falsification.** Adopt a setting only if its measured speedup is at least 1.3×. If AMP falls below that, plan the 100M model in FP32 with fewer tokens.

**Closest prior work.**
- Micikevicius et al. (mixed precision).
- Jia et al. (T4 microbenchmarks).
- PyTorch source: the flash-attention backend needs sm80, and FP32 memory-efficient attention on sm75 uses no tensor cores.
- Kaplan et al. (FLOP formula).

**Risks.**
- FP16 overflow in attention logits.
- flash-attention-turing has no dropout, and FlashAttention 1.x carries build risk.
- Triton officially supports compute capability 8.0 and above, so torch.compile on a T4 is a grey zone.

### 4.7 S08: the overdue Knowledge Sheaves comparison, Tier 1 (rank 7)

**Formulation.**
- Score: `f = −||F^r_h x_h − F^r_t x_t||²`.
- Code: the official PyKEEN-compatible code (github.com/tgebhart/sheaf_kg).
- Budget: each variant gets at most 2.0M parameters on FB15k-237 train, is selected on V1 MRR, and runs with 3 seeds.
  - Square maps at d = 128 would need 2×128²×237 ≈ 7.77M parameters, on top of 1.86M for entity states.
  - At d = 64 the total is still about 2.87M. Only about d ≤ 48 fits (≈ 1.79M).
  - Tier 1 therefore runs at d ≈ 48, or with structured or diagonal maps.
- Variants:
  - square maps;
  - compressive maps with k = 3d/4 (k = d/2 is vacuous for composites);
  - the translational sheaf;
  - an identity-sheaf null;
  - a frozen-Haar null.
- On V2, report the gain of the averaged sheaf defect and of the harmonic-extension residual, each beyond B0 and beyond B0 + rules.

**Falsification.**
- The bar is G2's lower bound of 0.005, applied beyond B0 + rules.
- If square maps are at least as good as compressive ones on both MRR and gain, non-invertibility does not help.
- If the identity sheaf is within ±0.002 of the learned sheaves, the learned maps add nothing.

Tier 2, only if time allows: structured masks plus a kernel-lemma test, where a Spearman correlation below 0.10 rejects the hypothesis.

**Closest prior work.**
- Knowledge Sheaves: square maps were generally better on NELL-995, in untuned single runs.
- Rot-Pro, ExpressivE and MQuinE.
- HousE: FB15k-237 MRR of 0.348 with rotations only, against 0.361 with projections added.

**Risks.**
- The prior evidence points toward a null.
- This work cannot revise G2's verdict, which is frozen at tag prereg-g2.

### 4.8 S11: round-trip verification (rank 8)

**Formulation.**
- Kernels: `K_r(t|h)` (forward) and `K_r̄(h|t)` (backward, with an inverse-relation token).
- Backward evidence: `B_deg = log K_r̄(h|t̂) + log in_r(t̂)`, normalised by entity in-degree from the training facts.
- Also report a symmetric score and `RT = min(F, B)`.
- The forward score F is essentially a recalibrated MSP. The headline is therefore B's *increment* over MSP inside a cross-fitted logistic model.
- Entropy normalisation is banned: it rewards ignorance, and it inverted the toy result (AUROC 0.07–0.11).

**First experiment.** File a dated note first.
- Data: synthetic KBs with mixed 1-1, N-1, 1-N and N-N relations, plus MetaQA kb.txt, with 15% of (h, r) pairs withheld from training.
- Training: forward-only vs bidirectional, compared at matched steps and at matched fact tokens, with 3 seeds.
- Load sweep: train on 10%, 30% and 100% of entities.
- An earlier load analysis misread a Bloom-filter formula: the two checks share m bits, with a crossover at x ≈ 0.481. Keep only the qualitative prediction that the gain shrinks as load grows.

**Falsification.**
- B's increment must reach at least 0.05 AUROC and at least 2 points of selective risk at 75% coverage, with CI excluding 0, in all 3 seeds of the bidirectional model.
- A forward-only result near chance would only replicate the reversal curse.

In the toy (1 seed, 400 entities, fully memorised), bidirectional RT reached AUROC 0.935–0.998, against 0.45–0.68 for MSP and 0.45–0.55 for forward-only RT. Baseline A's dev accuracy (0.146–0.300) suggests a high memory load on MetaQA, so expect a smaller effect there.

**Closest prior work.**
- LEDOM: reverse-LM reranking.
- Reverse Validation; FOBAR; InterrogateLLM (ACL 2024; found by search only).
- Physics of LMs 3.2: inverse search is close to 0%.
- The reversal curse.

**Risks.**
- Tails with very large fan-in (years, genres). Restrict scoring to moderate fan-in.
- The capacity cost of bidirectional training.
- GPU collision with B.
- It must finish by mid-February to influence the 100M model's training format.

---

## 5. Suggested plans

### (i) Minimal: write up and stop (about 4–6 weeks)

1. Finish G3 as registered.
2. Run S03 and S04 on Kaggle CPU. S04's end-to-end ρ needs 1–2 T4-hours.
3. File a closing dated note that declares G4, G5 and the 100M model not run. This is a disclosed deviation.
   - Section 2 gives structural reasons only against H2 and H3, that is, against the holonomy defect.
   - Dropping H4 (decided inside G4), H5/G5 and the 100M model, which the post-G2 decision keeps, is a scope choice, not a finding.
4. Write a TMLR-style paper, "A pre-registered test of holonomy consistency as a truth signal in knowledge graphs: a precise null and its mechanisms". Contents:
   - G1's synthetic success;
   - G2 as an equivalence result;
   - free-group cancellation, the nesting proposition and Cayley collapse;
   - MetaQA's star-schema cancellation;
   - the abstention preview, labelled as validation;
   - G3, framed honestly.

   Cite and compare against HSR, arXiv 2610.37656, PTransE, Knowledge Sheaves and CEMP.

Odds of a solid submission: good *(judgment)*.

### (ii) Recommended pivot (8 weeks, then the plan's dates)

The paper's story becomes "When can cycle consistency help a knowledge store? A pre-registered null, a nesting proposition, and a map." The registered gates still run, cheaply. Each add-on study's dated note is filed before that study runs.

| Week | Dates | Work | GPU (T4-h) |
|---|---|---|---|
| 1 | Dec 22–28 | **First, file dated notes:** S02's pre-declared readings; S04's settings and scope; S09's Step 0 stop rule and grid; S03's post hoc label. **Then:** S05 free checks; S09 Step 0 counts and S04 CSM/capture ratio on V2 (both on Kaggle CPU); draft S03 | ~0 (Kaggle CPU) |
| 2 | Dec 29–Jan 4 | S02 dev diagnostics on the best B checkpoint; start the S09 grid on Kaggle CPU | 3–8 |
| 3 | Jan 5–11 | S04 end-to-end ρ; S05 throughput windows; S11 synthetic arm (note filed first) | 2–4 |
| 4 | Jan 12–18 | Buffer for B's registered runs; final G3 reading-aids note; S08 Tier 1 (d ≈ 48) only if GPU is idle | 0–10 |
| 5 | Jan 19–30 | G3 test run as registered, with S02's reading aids; S09 results; **decision D1** | B |
| 6 | Jan 31–Feb 6 | Grammar note (Feb 1) with S15's H4 rules; parser note (Feb 4) defining c and FB_c; S01 note before the G4 guard; start the S11 MetaQA arm as soon as G3 is done | 6–12 |
| 7–8 | Feb 7–21 | Build and run G4: three page-store retrains (≈ 2.6 T4-h) plus parser training, the registered rule, and S01's reported analyses. Finish the S11 MetaQA arm; **decision D2** by about Feb 14 | ≈ 9–15 + parser training |
| after | Feb 27 onward | G4 record; G5 note (S15 rule) before any task exists; G5 on Mar 20; 100M model with AMP, frozen Apr 10; reduced S06/S07 only if quota remains; write-up by May 1 | see budget check |

Decision points:
- **D1.** If S09's core coverage is below 5% *and* S04's capture-ratio CI sits near 0 (not "inconclusive"), drop all further holonomy work. The defect then remains only in G4's registered test.
- **D2.** If S11's backward increment passes, pre-register the 100M model with bidirectional fact training, and with round-trip as a reported gate. If S11 fails and G4 also fails, the 100M model has no consistency gate, per the post-G2 decision. If S11 slips past mid-February, move D2 to about Feb 21, and record that this misses the S11 verdict's mid-February target.

**Budget check.** About 470 GPU-hours of quota remain before 2027-04-10, at about 30 hours per week.

| Item | T4-hours |
|---|---|
| B's registered runs | up to ~170 |
| G4: page-store retrains | ≈ 2.6 |
| G4: parser training | not estimated |
| Add-ons in this plan: S02, S04, S05, S08, S11, S15 | ≈ 20–55 |
| 100M model with AMP | ≈ 13–25 |
| 100M model in FP32 (instead) | up to ≈ 99 |

- With AMP for the 100M model, the total is about 205–255 T4-hours, plus parser training and G5. With FP32 it is up to about 330.
- **Corrected after the workflow.** A T4×2 session costs its wall time once (section 3(g)), so one quota hour buys up to two T4-hours when both GPUs are busy.
  - After trials session 1, B needs at most about 150 more T4-hours in the worst case, with every run going to 20 epochs. That is about 76–90 quota-hours with both GPUs kept busy, or roughly 3 weeks at 30 h/week.
  - On that worst case, B finishes in mid-January, about 1–2 weeks before G3 on Jan 30. Early stopping would make it sooner.
- The weekly cap still binds. Add-on GPU work in weeks 2–4 uses the slack B needs: run add-ons in the second GPU slot of B's own sessions, when a B run finishes early, rather than in separate sessions.
- **Risk.** Kaggle downtime or a failed session could push B past 2027-01-30. Keep the add-on GPU work in weeks 2–4 to the minimum that S02 needs.

### (iii) Continue as planned, with the improvements that still apply

- G3 with S02's reading aids.
- G4 with S01's corrected additions, and no futility rule.
- H4 with S15's breakdowns; G5 with the corrected decision rule and power.
- AMP for the 100M model.
- G2 restated as an equivalence result.
- Keep three seeds; leave A and B unchanged.

Expected outcomes *(judgment)*:
- G3 very likely passes, because its design largely decides the result through the recall condition. A pass is not evidence for H1.
- G4 most likely ends as "no evidence either way", "against" or "not evaluable".

### Dated protocol notes required

1. **Before running any S02 diagnostic:** its pre-declared readings. **Before the G3 test run:** S02's reading aids. Oracle contexts are dev-only and reported, not gated.
2. **Before any S04 or S09 run:** settings, scope, stop rules and grid.
3. **Before any NTM dev use:** lift the ninth note's exclusion, for dev only. Never open the NTM test split.
4. **Grammar note (Feb 1):** H4 template draw, lexical/structural tags, structural share and CFQ divergences.
5. **Parser note (Feb 4):** the definitions of c and FB_c.
6. **Before the G4 guard:** S01's analyses, amending the nineteenth note's fixed list of secondary analyses. Disclose that the calibration split is test-derived.
7. **Before any G5 task exists:** margin, language, verifier, budget and decision rule.
8. **Before the first run of any add-on study or the 100M model:** AMP settings and each study's design.
9. **S03 and S04 analyses of G2:** labelled post hoc. S03 uses only the stored gate outputs. The FB15k-237 test split is spent and must not be reopened, so new H2 work uses V1 and V2 only. MetaQA test files stay reserved for G3 and G4, so S11, S13 and S14 use dev data only.
10. **Any change to B's schedule, or to store seeds:** a dated, disclosed deviation.

---

## 6. Traps: things that look new but are not, and claims to avoid

**Looks new, but is published:**
- **Localising corrupted edges from cycle inconsistency (G1).** Zach et al. 2010; CEMP (also DESC and MPLS). The cut-pair and sparse-graph limits are known identifiability results: unique decoding of t errors needs edge connectivity of at least 2t+1, and computing the frustration index is NP-hard.
- **Averaging defects over cycles** is CEMP's initial estimate.
- **Scoring rules by composing relation matrices** is EmbedRule, RLvLR and IterE.
- **G2's objective** is essentially PTransE. CKRL's adaptive path confidence `||r − p||` is the translational version of the defect.
- **The defect formula.** `||H − I||_F² = 2(d − tr H)` is the Wilson plaquette action.
- **Other forms of the same idea:**
  - The magnetic Laplacian (MagNet) is the U(1) case.
  - The Forman/Kenyon log-det over cycle-rooted spanning forests is already known.
  - Robinson's consistency radius covers non-invertible maps.
  - Magnot's holonomy contextuality index.
- **"Holonomy = I if and only if transport is path-independent."** Neural Sheaf Diffusion (Lemma 6) and the 2026 Bochner–Weitzenböck paper.
- **Rotation sheaves with an H¹/holonomy obstruction plus an abstain gate.** **HSR (arXiv 2612.07574, unreviewed)** is the closest prior work. It must be cited and compared.
- **Gauge-invariant Wilson-loop scores, and the cap on commuting scores.** arXiv 2610.37656 (unreviewed).
- **Sheaf or cone checks of model claims.** Huntsman et al. on sheaf checks of LLM claims; Yokoyama's model-vs-grounding cone diagnostics.
- **Cycle-based KG models and names already in use.**
  - CycleNet.
  - MQuinE's Z-paradox.
  - "Cycle-consistent KGE" is already used as a name (Cyclic_CKGE).
  - Cayley SO(n) parametrisation already appears in Bayesian Sheaf Neural Networks.
- **Rank-deficient restriction maps and harmonic-extension queries.** Knowledge Sheaves, where compressive maps were already tested and did worse. An identity sheaf matching learned sheaves: arXiv 2603.05395. Always report identity and random-map nulls.
- **Relation-filtered traversal as retrieval.** RoG's constrained BFS and KoPL's Relate operator (KQA Pro). An encoder score of 1.0 on MetaQA reflects template overlap, not generalisation.
- **Baseline A's failures** would likely replicate the reversal curse, the two-hop curse (Balesni et al.) and the grokked-transformer results (Wang et al.). A's runs are still partial, and the backward-label check has not been done.
- **Making questions unanswerable by deleting support.** GrailQAbility, and GoG's incomplete-KG settings.
- **Conformal abstention and factuality.** Mohri & Hashimoto; Abbasi Yadkori et al., whose method bounds P(answer AND wrong).
- **Backward verification.** Reverse Validation, LEDOM, FOBAR and InterrogateLLM.
- **LLM plus verifier for ranking functions.** LOOPY and RAINFALL. Termination checking inside synthesis: Synquid.
- **Tools, not contributions.** Engineering (AMP, packing, FlashAttention) and statistics (pigeonhole bootstrap, Multi-Bootstrap, TOST).

**Claims to avoid:**
- "Holonomy detects hallucinations or unsupported claims." G4's unsupported claims sit in the zero-defect block, and bridges have no holonomy.
- "Cancelling cycles are invisible to every holonomy." Their share still enters a mean-aggregated defect, as dilution.
- "G2's bar was impossible." That is post hoc, and it rests on an assumed CI half-width.
- "A G3 pass supports H1" and "pages beating FAISS shows that external memory works."
- "H¹ detects all contradictions." Cohomological obstructions are sufficient, not necessary.
- "Cayley rotations" or "non-abelian relations" as contributions. NagE gains only about +0.002 MRR over RotatE.
- "BF16" or "TF32" as optimisations on a T4.
- Any claim of beating frontier or published systems. See section 1: on MetaQA, ChatGPT without a KG scores 61.9/31.0/43.2, while TransferNet, NSM, KB-BINDER-R and StructGPT are at or near the ceiling. AbstentionBench reports abstention as unsolved for frontier LLMs. That is why the question is worth asking, but the defect is not the tool for it.

---

## 7. References

These sources were checked by earlier passes. [abstract] marks entries checked only at abstract or metadata level.

**Sheaves, gauge and holonomy**
- Gebhart, Hansen, Schrater. Knowledge Sheaves. AISTATS 2023. https://arxiv.org/abs/2110.03789 ; code: https://github.com/tgebhart/sheaf_kg
- Bodnar et al. Neural Sheaf Diffusion. NeurIPS 2022. https://arxiv.org/abs/2202.04579
- Armstrong. Contradictions Live in Cohomology (HSR). 2026, unreviewed. https://arxiv.org/abs/2612.07574
- Sarkar, Mukherjee, Sato. Attention as Lattice Gauge Theory. 2026, unreviewed. https://arxiv.org/abs/2610.37656
- Hernandez Caralt et al. On the Necessity of Learnable Sheaf Laplacians. 2026. https://arxiv.org/abs/2603.05395
- Guadagnuolo et al. A Bochner–Weitzenböck Decomposition for Cellular Sheaf Laplacians. 2026. https://arxiv.org/html/2610.28455
- Bosca, Ghrist. Selective Adaptation of Beliefs and Communication on Cellular Sheaves. 2026. https://arxiv.org/abs/2601.22431
- Grover, Bourgerie. Do Sheaf Neural Networks Use Holonomy? 2026. https://arxiv.org/abs/2607.19514
- Levy. Wilson loops in the light of spin networks. 2003. [abstract] https://arxiv.org/abs/math-ph/0306059

**Synchronisation and cycle consistency**
- Lerman, Shi. Cycle-Edge Message Passing (CEMP). FoCM 2022. https://arxiv.org/abs/1912.11347
- Shi, Lerman. MPLS. ICML 2020. https://arxiv.org/abs/2007.13638
- Shi, Wyeth, Lerman. DESC. ICML 2022. https://arxiv.org/abs/2206.08994
- Zach, Klopschitz, Pollefeys. Loop constraints. CVPR 2010. https://mlanthology.org/cvpr/2010/zach2010cvpr-disambiguating
- Bandeira, Singer, Spielman. Cheeger inequality for the connection Laplacian. https://arxiv.org/abs/1204.3873
- Huang, Guibas. Consistent Shape Maps via SDP. SGP 2013. https://www.cs.utexas.edu/~huangqx/hg-csmsdp-13.pdf
- Jiang, Lim, Yao, Ye. HodgeRank. https://arxiv.org/abs/0811.1067

**KG embedding, rules and reasoning**
- Lin et al. PTransE. 2015. https://ar5iv.labs.arxiv.org/html/1506.00379
- Yang et al. Embedding Entities and Relations (EmbedRule). https://arxiv.org/abs/1412.6575
- Omran, Wang, Wang. RLvLR. IJCAI 2018. https://www.ijcai.org/proceedings/2018/297
- Zhang et al. IterE. WWW 2019. https://ar5iv.labs.arxiv.org/html/1903.08948
- Meilicke et al. Reinforced AnyBURL. https://ar5iv.labs.arxiv.org/html/2004.04412
- Ott, Meilicke, Samwald. SAFRAN. AKBC 2021. https://ar5iv.labs.arxiv.org/html/2109.08002
- Zhu et al. NBFNet. NeurIPS 2021. https://arxiv.org/abs/2106.06935
- Pavlovic, Sallinger. ExpressivE. https://arxiv.org/abs/2206.04192
- Liu et al. MQuinE. EMNLP 2024. https://aclanthology.org/2024.emnlp-main.549.pdf
- Li et al. HousE. ICML 2022. https://ar5iv.labs.arxiv.org/html/2202.07919
- Song, Luo, Huang. Rot-Pro. NeurIPS 2021. https://arxiv.org/abs/2110.14450
- Yang, Sha, Hong. NagE. CIKM 2020. https://arxiv.org/abs/2005.10956
- Xu, Li. DihEdral. ACL 2019. https://arxiv.org/abs/1906.00687
- Tang et al. RulE. https://arxiv.org/abs/2210.14905
- Cheng et al. RLogic. KDD 2022. [metadata via OpenAlex] https://api.openalex.org/works/doi:10.1145/3534678.3539421
- Cheng, Ahmed, Sun. NCRL. ICLR 2023. https://arxiv.org/abs/2303.03581
- Sinha et al. CLUTRR. EMNLP 2019. https://arxiv.org/abs/1908.06177

**KG error detection and fact checking**
- Xie et al. CKRL. AAAI 2018. https://arxiv.org/abs/1705.03202
- Jia, Xiang, Chen. KGTtm. WWW 2019. https://arxiv.org/abs/1809.09414
- Zhang et al. CAGED. CIKM 2022. https://arxiv.org/abs/2211.10030
- Liu, Liu, Hu. CCA. AAAI 2024. https://arxiv.org/abs/2312.12108
- Melo, Paulheim. PaTyBRED. Semantic Web Journal. https://semantic-web-journal.net/system/files/swj2245.pdf
- Pezeshkpour, Tian, Singh. CRIAGE. NAACL 2019. https://arxiv.org/abs/1905.00563
- Ciampaglia et al. Computational fact checking from knowledge networks. https://arxiv.org/abs/1501.03471
- Safavi, Koutra. CoDEx. EMNLP 2020. https://arxiv.org/abs/2009.07810

**Abstention, conformal methods and selective prediction**
- Angelopoulos et al. Learn then Test. https://arxiv.org/abs/2110.01052
- Angelopoulos et al. Conformal Risk Control. https://arxiv.org/abs/2208.02814
- Abbasi Yadkori et al. Conformal Abstention. https://arxiv.org/abs/2405.01563
- Mohri, Hashimoto. Conformal Factuality. ICML 2024. https://arxiv.org/abs/2402.10978
- Traub et al. AUGRC. NeurIPS 2024. https://arxiv.org/abs/2407.01032
- Geifman, Uziel, El-Yaniv. E-AURC. ICLR 2019. https://arxiv.org/abs/1805.08206
- Kamath, Jia, Liang. Selective QA under Domain Shift. ACL 2020. https://arxiv.org/abs/2006.09462
- Patidar et al. GrailQAbility. ACL 2023. https://arxiv.org/abs/2212.10189
- Faldu et al. RetinaQA. ACL 2024. https://arxiv.org/abs/2403.10849
- Kirichenko et al. AbstentionBench. https://arxiv.org/abs/2506.09038
- Phipson, Smyth. Permutation p-values should never be zero. https://arxiv.org/abs/1603.05766

**KGQA and knowledge in weights**
- Jiang et al. UniKGQA (MetaQA table including TransferNet and NSM). https://ar5iv.labs.arxiv.org/html/2212.00959
- Saxena et al. EmbedKGQA. ACL 2020. https://aclanthology.org/2020.acl-main.412.pdf
- Saxena et al. KGT5. ACL 2022. https://arxiv.org/abs/2203.10321
- Ravishankar et al. STaG-QA. https://arxiv.org/abs/2111.05825
- Luo et al. Reasoning on Graphs (RoG). ICLR 2024. https://arxiv.org/abs/2310.01061
- Xu et al. Generate-on-Graph (GoG). https://arxiv.org/abs/2404.14741
- Cao et al. KQA Pro (KoPL). https://arxiv.org/abs/2007.03875
- Longpre et al. Entity-Based Knowledge Conflicts in QA. EMNLP 2021. https://arxiv.org/abs/2109.05052
- Allen-Zhu, Li. Physics of LMs 3.1: https://arxiv.org/abs/2309.14316 ; 3.2: https://arxiv.org/abs/2309.14402 ; 3.3: https://arxiv.org/abs/2404.05405
- Berglund et al. The Reversal Curse. https://arxiv.org/abs/2309.12288
- Balesni et al. The Two-Hop Curse. https://arxiv.org/abs/2411.16353
- Wang et al. Grokked Transformers are Implicit Reasoners. https://arxiv.org/abs/2405.15071
- Zucchet et al. How do language models learn facts? https://arxiv.org/abs/2503.21676
- MetaQA repository. https://github.com/yuyuz/MetaQA

**Backward verification and certificates**
- Yang, Sun, Wan. Reverse Validation. Findings of EMNLP 2023. https://arxiv.org/abs/2310.06498
- Yin et al. LEDOM. https://arxiv.org/abs/2507.01335
- Jiang et al. FOBAR. https://arxiv.org/abs/2308.07758
- Xiang et al. RobustRAG. https://arxiv.org/abs/2405.15556
- Levine, Feizi. Deep Partition Aggregation. ICLR 2021. https://arxiv.org/abs/2006.14768

**Parsing, program synthesis and termination**
- Keysers et al. CFQ. ICLR 2020. https://arxiv.org/abs/1912.09713
- Yao, Koller. Structural generalization is hard. EMNLP 2022. https://arxiv.org/abs/2210.13050
- Qiu et al. CSL. NAACL 2022. https://arxiv.org/abs/2112.07610
- Fuchs, Schwitter. Attempto Controlled English. https://arxiv.org/pdf/cmp-lg/9603003
- Shin et al. Constrained LMs Yield Few-Shot Semantic Parsers. EMNLP 2021. https://arxiv.org/abs/2104.08768
- Li et al. RAINFALL. 2026, unreviewed. https://arxiv.org/abs/2610.35523
- LLMs on SV-COMP termination (GPT-5, Claude Sonnet 4.5). 2026. [abstract] https://arxiv.org/abs/2601.18987
- Kamath et al. LOOPY. FMCAD 2024. https://repositum.tuwien.at/bitstream/20.500.12708/200783/1/Kamath-2024-Leveraging%20LLMs%20for%20Program%20Verification-vor.pdf
- Polikarpova et al. Synquid. PLDI 2016. https://people.csail.mit.edu/polikarn/publications/pldi16.pdf
- Brandfonbrener et al. VerMCTS. https://arxiv.org/abs/2402.08147
- Bagnara et al. Automatic Synthesis of Linear Ranking Functions. https://arxiv.org/abs/1004.0944

**Statistics**
- Lakens. Equivalence Tests (TOST). https://pmc.ncbi.nlm.nih.gov/articles/PMC5502906/
- Sellam et al. MultiBERTs and Multi-Bootstrap. https://arxiv.org/abs/2106.16163
- Bouthillier et al. Accounting for Variance in ML Benchmarks. https://arxiv.org/abs/2103.03098
- Card et al. With Little Power Comes Great Responsibility. https://arxiv.org/abs/2010.06595
- Owen. The Pigeonhole Bootstrap. [abstract] https://arxiv.org/abs/0712.1111
- Cameron, Gelbach, Miller. Bootstrap with clustered errors. [abstract] https://econpapers.repec.org/RePEc:tpr:restat:v:90:y:2008:i:3:p:414-427
- Dodge et al. Fine-tuning: initialisations, data orders, early stopping. https://arxiv.org/abs/2002.06305
- Heineman et al. Signal and Noise. https://arxiv.org/abs/2508.13144
- Cawley, Talbot. Over-fitting in model selection. https://jmlr.org/papers/v11/cawley10a.html
- Wu et al. Short-Horizon Bias. https://arxiv.org/abs/1803.02021
- TMLR acceptance criteria. https://jmlr.org/tmlr/acceptance-criteria.html
- Insights from Negative Results in NLP, 2026 proceedings. https://aclanthology.org/2026.insights-1.0/

**Compute**
- NVIDIA T4 product page. https://www.nvidia.com/en-us/data-center/tesla-t4/
- Jia et al. Dissecting the Turing T4. https://arxiv.org/abs/1903.07486
- PyTorch sdp_utils.cpp. https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/sdp_utils.cpp
- PyTorch gemm_kernel_utils.h. https://github.com/pytorch/pytorch/blob/main/aten/src/ATen/native/transformers/cuda/mem_eff_attention/gemm_kernel_utils.h
- torch.cuda.is_bf16_supported. https://docs.pytorch.org/docs/2.16/generated/torch.cuda.is_bf16_supported.html
- Micikevicius et al. Mixed Precision Training. https://arxiv.org/abs/1710.03740
- PyTorch AMP examples. https://docs.pytorch.org/docs/2.16/notes/amp_examples.html
- Kaplan et al. Scaling Laws. https://arxiv.org/abs/2001.08361
- FlashAttention v1.0.9 README. https://github.com/Dao-AILab/flash-attention/blob/v1.0.9/README.md
- flash-attention-turing. https://github.com/ssiu/flash-attention-turing

**Named in the text but not re-checked for this report (no links given; verify before citing)**
- Invariant theory: Le Bruyn–Procesi; Aslaksen–Tan–Zhu.
- Determinants and curvature: Forman (determinants of graph Laplacians); Kenyon (vector-bundle Laplacian and cycle-rooted spanning forests); Ollivier and Forman curvature.
- Sheaves, gauge and graph methods:
  - MagNet (magnetic Laplacian);
  - Robinson (consistency radius);
  - Magnot (holonomy contextuality index);
  - Huntsman et al. (sheaf checks of LLM claims);
  - Yokoyama (cone diagnostics);
  - CycleNet;
  - Cyclic_CKGE;
  - Bayesian Sheaf Neural Networks.
- KG noise and KGQA: TripleNet (relation-error injection); CQD (found by search only); KB-BINDER; StructGPT (numbers from the project's literature list).
- Verification and repair: InterrogateLLM (ACL 2024; search level only); ITP 2026 (LLM+ACL2s); Olausson et al. (self-repair, ICLR 2024).
- Venue: ICBINB workshop (ICLR 2026 edition).

The scratch scripts behind the numeric checks cited above are not part of this repository. They lived in a temporary folder that a reboot may clear. Any number from them must be recomputed by committed code, under a dated note, before it is cited anywhere.