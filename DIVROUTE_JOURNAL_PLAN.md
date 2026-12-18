# DivRoute-FL journal submission plan

Last researched: 2026-11-12 (Asia/Calcutta). Baseline inspected: `438ec0f40d54a7dfa22d6d8b629033ee17ae0aa9`.

Status: planning complete; implementation, new experiments, manuscript, and submission are NOT complete. This document supersedes earlier journal-extension recommendations where they conflict. It does not supersede historical experiment records. Update evidence and checkboxes as work proceeds; never silently rewrite the historical protocol.

## 1. Decisions and boundaries

- **Provisional target: The Journal of Supercomputing, subscription publication route.** Its publisher explicitly says this route has no APC. Scope fit is a recommendation, not an editorial decision. The paper must explain its relevance to distributed-computing resource allocation and evaluation. [Publishing options](https://link.springer.com/journal/11227/how-to-publish-with-us), [scope](https://link.springer.com/journal/11227/aims-and-scope).
- User constraint: no mandatory publication fee. IEEE Access is not the working target because its current APC is US$2,160 plus applicable taxes. Reconsider only if funding becomes available. [Official fee](https://ieeeaccess.ieee.org/about/article-processing-charges/).
- User constraint: preserve the original implementation and claim. Do not replace parameter cosine divergence, thresholding, local optimization, error feedback, models, or aggregation to manufacture a positive result.
- Compute verified locally with `nvidia-smi`: NVIDIA GeForce RTX 3050 6GB Laptop GPU, 6144 MiB, driver 581.86. User also reports access to five Kaggle accounts. Available hours, concurrency, accelerators, storage persistence, and authorization are not verified; do not budget five times a nominal quota or design around circumventing service limits.
- Each Kaggle invocation must finish within six hours. Multi-session experiments require validated resumption and exported checkpoints.
- No research process can prove absence of all prior work or guarantee acceptance. Novelty remains **conditional**, with explicit literature gates below.
- Training stays on hold until the protocol, resume correctness, sample size, and compute budget are validated. This hold includes real-data timing pilots. Use existing timing evidence and non-training checks while preparing a bounded pilot protocol for a separate launch decision if representative timing is still missing.

### Proposed question and claim

Question: Does the implemented local/global **parameter-cosine** routing signal assign sparse-update capacity usefully, relative to flat, randomized, and reversed allocation, when realized upload capacity is controlled?

Existing result: original routing has lower final-window accuracy than random and approximately matched flat controls on the eight-seed FEMNIST study. This is exploratory evidence about the tested rule, not a universal statement about adaptive compression.

Candidate extension: test whether that observation survives **reference-budget replay controls**, then relate the ranking to common-budget compression-error reduction. This is an empirical contribution to be established, not a new algorithm already proved useful.

Working title: *Evaluating Parameter-Divergence Routing for Client-Level Sparse-Update Allocation in Federated Learning*.

## 2. Novelty research: what is already known

Searches conducted on 2026-11-11 included: `federated learning divergence aware client compression budget allocation cosine similarity adaptive sparsification`; `federated learning compression allocation randomized reversed equal budget negative results`; `federated cosine compression ratio divergence clients`; exact-title searches for DCCF, DAGC, AdaFL, FEDCODE, and FedCSPACK; official publisher scope/author/fee pages. Screened primary material is distinguished from discovery-only material below. This is a targeted literature audit, not a systematic review claiming exhaustive coverage.

| Work and inspected evidence | Overlap and consequence | Remaining check |
|---|---|---|
| **DAGC**, Lu et al., arXiv:2311.07324v3; full HTML, especially Section III, Fig. 2, Sections IV and VI | Already studies nonuniform client compression, opposite size-allocation directions, and fixed total communication. Exact-budget comparisons, inverted controls, and cross-client allocation are NOT independently novel here. Its signal is data volume; our candidate question concerns parameter cosine and its diagnostic value. | Read relevant appendix/configurations before attributing a discrepancy to algorithm design. Our proportional adaptation is not full DAGC. |
| **AdaFL**, *Resilient Federated Learning on Embedded Devices with Constrained Network Connectivity*; author-hosted PDF, Section IV and Algorithm 1 inspected | Uses cosine-based local/reference gradient utility with selection and adaptive compression. Broad claims that cosine-based compression allocation is new are untenable. Our parameter-state score, fixed participation controls, and empirical question differ. | Compare equations, reference vectors, compression rule, controls, and experiments explicitly; do not assume it lacks any control not yet checked. |
| **DCCF**, Sun et al., DOI 10.1016/j.eswa.2026.132239; publisher preview retrieved through search; direct full-text requests returned 403 | Preview describes discrepancy-based client selection, personalized compression, and residual accumulation. This is a major overlap risk, not a peripheral citation. | Obtain full text/supplement through legitimate access. Record discrepancy formula, ratio convention, participation, ablations, and code availability. No claim that our rule is different or their result is refuted until these are checked. |
| **FedCG**, Jiang et al., arXiv:2212.09483; abstract inspected | Joint client selection and compression considers statistical heterogeneity and system capabilities. Do not describe it as channel-only optimization. | Inspect full methods/experiments if used for a detailed comparison or implemented baseline. |
| **Discrepancy-aware calibration**, Wan et al., ICLR 2026; official abstract inspected | Uses local calibration to choose compression units. This overlaps with measuring compression utility, but is not automatically the same client-budget intervention. | Read full paper before claiming a missing control or novel marginal-benefit diagnostic. |
| **FEDCODE**, Sensors 2026, DOI 10.3390/s26196297; primary-index excerpts inspected; publisher fetch failed | Existing controlled compression evaluation and accounting framework. A reproducible simulator or controlled benchmarking alone is not enough novelty. | Obtain article to compare experimental questions and analyses. Do not confuse this with other papers named FedCode. |
| **FedCSPACK**, AAAI 2026, article 39979 | Primary search discovered cosine sparsification and dual weighting; full PDF access was denied. | Discovery-only lead: inspect before deciding relevance; no detailed claim is established. |

Sources:

- [DAGC full text](https://arxiv.org/html/2311.07324v3)
- [AdaFL author PDF](https://bio.tomson.li/assets/pdf/AdaFL_DAC25.pdf)
- [DCCF publisher record](https://www.sciencedirect.com/science/article/pii/S0957417426011528)
- [FedCG](https://arxiv.org/abs/2212.09483)
- [Discrepancy-aware calibration](https://proceedings.iclr.cc/paper_files/paper/2026/hash/72235260ae8d57ac42638a26d3b7d089-Abstract-Conference.html)
- [FEDCODE primary archive](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667620/)
- [FedCSPACK primary PDF endpoint](https://ojs.aaai.org/index.php/AAAI/article/download/39979/43940)

### Gate N: required before a large experiment batch

Create a paper-by-paper evidence table with page/section references for signal, reference vector, budget definition, ranking direction, residual rule, participation, controls, datasets, and the claimed finding. Complete DCCF and AdaFL first; follow their relevant references and citing papers. Repeat targeted searches immediately before submission.

Write one paragraph explaining a finding the proposed experiment could establish that these works do not already establish. Distinguish an original empirical finding from a replication or a useful validation. Replicating baseline behavior is legitimate and necessary; misrepresenting that replication as new is not.

**Pass:** a specific unresolved question is supported by the comparison table. **Fail:** same signal, controls, and conclusion already established with comparable evidence; do not add cosmetic features or more seeds and call it novel. Narrow to a materially different question, or describe the contribution honestly as replication and reconsider venue fit. Literature access gaps remain visible; the novelty gate is currently OPEN.

Do not implement all prior systems merely to fill a baseline table. If the paper claims to challenge a named system, faithful reproduction and matching settings become necessary. If it audits our heuristic, explicitly limit claims accordingly.

### 2026-11-12 novelty audit

| Work and locator | Signal, reference and allocation | Participation, residuals and experimental evidence |
|---|---|---|
| [DCCF, publisher abstract and introduction](https://www.sciencedirect.com/science/article/abs/pii/S0957417426011528) | Compares locally trained models with a central aggregated model. Higher discrepancy gets more retained information, the opposite direction of the original low-divergence preference. Exact distance, reference timing and realized byte constraint require the full methods. | Discrepancy-driven selection includes random exploration. Untransmitted information is carried forward. Publisher reports accuracy, convergence and communication gains, including on strongly non-IID CIFAR-10. Exact residual recurrence, datasets beyond the confirmed example, isolated allocation controls and code availability are unresolved. DOI, author/title and code searches surfaced the publisher preview but no accessible full methods. |
| [AdaFL, §IV Eq. 6 and Algorithm 1, §V Tables I–II](https://bio.tomson.li/assets/pdf/AdaFL_DAC25.pdf) | Cosine compares a local gradient to the previous-round global gradient. The utility score also uses link bandwidth. Higher utility gets more gradient capacity after warm-up. | Utility thresholding and ranking change participation. DGC-style local accumulation, momentum correction and clipping are described. MNIST and CIFAR-100 comparisons use fixed link bandwidth, with different realized participation and update sizes. The reported baselines and overhead breakdown leave the equal-participant, equal-realized-upload question open. |
| [DAGC, §III Fig. 2, §VI and §IX-A](https://arxiv.org/html/2311.07324v3) | Uses local data volume. Fig. 2 holds the sum of retention ratios fixed and compares uniform allocation with both directions of size-based allocation. | Fig. 2 uses 11 workers, Fashion-MNIST logistic regression and Speech Commands LSTM under Dirichlet 0.5. More capacity for the large worker performed better in those comparisons. Appendix §IX-A analyzes error-feedback SGD. Cite this as precedent for budget-matched directional controls and describe the historical proportional implementation as DAGC-inspired. |
| [FedCSPACK, introduction and cosine sparsification method](https://arxiv.org/html/2601.01840v1) | Uses cosine between local and global parameters at packet granularity to choose the top K packets within a client. Cosine also contributes to the aggregation weight. | The intervention changes shared packets and uses a mask with directional and distribution weights. Its benchmark and ablation question concerns packet selection and aggregation. Error-feedback recurrence is outside the inspected comparison. |
| [Discrepancy-aware calibration, §§3.2–3.3 and Algorithms 1–2](https://openreview.net/pdf/30debe04bd6935df8595e63aabcfbc73b4d38330.pdf) | Ranks compression units using the output error caused by removing a unit on local calibration examples. Uses a layer or global compression budget. | Samples clients and aggregates by sample size. Describes compatibility with residual compensation. It motivates measuring marginal compression error, while the proposed diagnostic here compares clients on the same two retained-coordinate budgets. |
| [FEDCODE, §§2.3 and matched comparisons](https://pmc.ncbi.nlm.nih.gov/articles/PMC13667620/) | Evaluates update representations, quantization scales and payload coders. CAADS adapts delta scaling. | Matches sampled clients and other training settings across competitive baselines and accounts for serialized metadata. Adaptive coder settings show mixed benefits. Use it as evaluation precedent. |

**Candidate contribution.** For FEMNIST at the historical low-budget setting, estimate the final-window accuracy difference attributable to the allocation policy on the original router's realized participant and upload schedules. The random control preserves the per-round count multiset and isolates the value of assigning those counts using the router. The flat control estimates the value of retaining allocation heterogeneity under the same round total. A common-budget diagnostic could test whether the score ranks clients by reduction in their compensated update reconstruction error. This is a scoped empirical question about the implemented policy and its generated schedules. The DCCF methods and ablations are still needed to judge the overlap. Gate N remains **OPEN**.

## 3. Repository findings that determine the plan

These are source-inspection findings, not newly executed training tests.

| Evidence | Verified behavior / action |
|---|---|
| `main.py::_raw_client_score` | Default cosine compares trained local parameters with global parameters using PyTorch cosine and a nonnegative distance clamp. Preserve it. |
| `config.py`, `client.py`, runner `_PURE` | EMA 0.85; SGD weight decay 5e-4; pure controls disable layerwise Top-k and divergence weighting and set gamma=1. Preserve resolved experiment settings, not generic defaults. |
| `compression.py::apply_tiered_compression` | Effective update is delta + residual momentum times buffer; no second LR multiplier. Preserve recurrence and ordering. |
| `compression.py::compress_delta` | Global sparse Top-k rounds retention down, minimum one; FP32 values and int32 indices cost eight modeled bytes per retained coordinate. Dense and FP16 paths have different costs. |
| `main.py::_assign_client_tiers` | Random tiers use a separate RNG, but `natural_tier` is overwritten during shuffling. Log pre-intervention tiers separately rather than trusting this field as the natural allocation. |
| `checkpointing.py::_save_checkpoint` | `latest.pt` already uses a temporary file and `os.replace`. Do not rebuild this feature. Milestones are saved directly. |
| `main.py` initialization and checkpoint payload; `checkpointing.py::_restore_checkpoint` | `_rolling_ema_history`, `_last_tau_low`, `_last_tau_high`, and `_previous_client_tiers` are initialized fresh and absent from saved/restored loop state. `_tau_score_history` is a different variable. Missing rolling history can change post-resume thresholds; previous tiers affect diagnostics. This is a concrete resume-parity risk. |
| Checkpoint compatibility | Checks only a subset of fields; planned horizon and new protocol identity must also be checked. RNG restoration can warn and continue; audited prospective runs must fail or explicitly invalidate reproducibility on restoration failure. |
| `logger.py::_flush` | JSON is overwritten directly. Add atomic replacement; checkpoint atomicity does not make the log atomic. |
| `config.py::_cifar10s_common` | Default horizon is 100, while historical reported CIFAR runs explicitly used 150. New run manifests must contain an explicit horizon. |
| `results/CONSOLIDATED_RESULTS.md`, CSV and statistics | 118 rows; 28-run recent batch; heterogeneous provenance; exploratory inference. Preserve these files as historical evidence. Its statement that results are ignored is stale for files force-tracked in the artifact commit. |

The experimenter confirmed that all historical runs completed without interruption or resume. Record this as experimenter-reported provenance. The missing restore state applies to prospective interrupted runs.

2026-11-12 inventory verified all 28 SHA-256 entries in `results/completed_batch_manifest.json`. The 118 endpoint rows include 105 JSON rows, eight earlier-session rows whose JSON was not reread, three console-derived rows and two reconstructed logs. The two tracked source consoles contain round 1 through 150 and checkpoint-save messages, with no explicit checkpoint-load or resume lines. Four results-pipeline fixture tests passed.

The two manifest-backed FEMNIST `pure` logs (seeds 48 and 49) each contain 150 rounds with 15 uploads per round. Every client byte count was divisible by eight and the client bytes summed to the recorded total for every round. Counts were 8,450 or 33,800 coordinates out of 1,690,046. There were 10 and 11 distinct round totals respectively. These logs can supply read-only count and schedule fixtures for replay. Their original order, dataset identity and RNG state still need prospective capture.

## 4. Minimal-change experimental design

### Primary extension: reference-budget replay, not router replacement

The earlier normalized fixed-budget proposal changes the original method's budgets. To honor the minimal-change constraint, first use replay controls. This is an explicit methodological choice, not a claim that replay is universally preferable.

For each new seed and dataset:

1. Run the unchanged `pure` routing policy under the pinned, resume-corrected implementation. Record ordered participants, initialization/partition identities, raw/EMA scores, natural tiers, exact retained counts, and each round's total `B[t]`.
2. Replay that participant and budget schedule for three controls, each training its own evolving model:
   - **replay_flat:** divide B[t] as equally as possible across the same m clients; distribute the integer remainder using a frozen independent tie schedule.
   - **replay_random:** uniformly permute the reference round's retained-count multiset across those clients, independently of score.
   - **replay_reverse_rank:** assign the reference multiset in ascending retained-count order to ascending EMA-divergence ranks computed on this control's own model; highest divergence receives most capacity. Use fixed independent ties. This is NOT the historical `pureinvert` threshold policy; give it a distinct name.
3. Original and controls have equal B[t] and matching participant lists. Random and reverse also share the original retained-count multiset. Flat intentionally removes allocation heterogeneity.

For each original sparse FP32 round, B[t] = sum(k[i,t]) and simulated upload = 8 B[t]. Flat counts are floor(B[t]/m), plus one for exactly B[t] mod m clients. Require 1 <= k[i,t] < model parameter count; reject unsupported dense, FP16, excluded-tier, heartbeat, dynamic-payload, or layerwise modes for this protocol. Do not silently claim the same accounting for those modes.

This answers a **reference-conditioned** question: how do controls perform on capacity trajectories generated by the original router? The reference budget schedule is endogenous, not an externally fixed budget. State this limitation. Resample/analyze whole seed blocks containing the reference and its controls, not individual control runs independently. Identical input seeds alone do not prove identical random streams.

Preserve initialization, partition, sample weighting, local epochs, LR horizon, augmentation, NTD, EF, and selection schedule across the new cohort. Diagnostic computations must consume no training RNG and mutate no training state. First verify current random-stream parity; add isolated local RNG schedules only if needed, uniformly across all new arms, and document the intervention.

**Optional later sensitivity:** an externally fixed B[t] with normalized original tiers. It must be named as a normalized-policy experiment, not retroactively called the original algorithm. Do not make this change before replay results and literature comparison justify the extra question. Report all completed conditions regardless of outcome.

### Planned experiment matrix

| Block | Data/model | Methods | New training count | Supported scope |
|---|---|---|---:|---|
| H | Existing FEMNIST and CIFAR artifacts | Existing variants | 0 | Exploratory historical results only |
| P | Technical pilot, disjoint from main cohort | Relevant execution paths | Measured and recorded | Memory, runtime, state equivalence; not hypothesis evidence |
| A | FEMNIST/FemnistCNN, natural writers | pure reference + three replay controls | 4 n_F | Same-dataset bridge preserving original policy |
| B | CIFAR-10/SimpleCNN, alpha=0.1 | Same four | 4 n_C | Cross-dataset reference-budget evaluation |
| C | Second predeclared compression scale on a selected dataset | Same four | 4 n_B | Budget sensitivity only |
| D | Second predeclared CIFAR heterogeneity setting | Same four | 4 n_H | Heterogeneity sensitivity only |

Working scope for feasibility planning is FEMNIST first, with pure reference, replay-flat and replay-random (3 n_F runs). Decide before the cohort whether the secondary reverse-rank arm fits the budget (4 n_F with it). Keep both primary contrasts and one two-test family for this scope. CIFAR-10 requires a separate predeclared expansion with its own sample-size and capacity evidence. If both datasets are declared as a single confirmatory study before launch, use the four-test family. No seed count or launch is approved yet.

Base protocol proposal: retain historical low-budget scale 0.1 and 150 rounds, with the existing LR schedule and final-20-round outcome. This tests fixed-horizon performance, not convergence. If a longer horizon is selected before main data collection, use it for every method in that dataset block and disclose the changed question. Do not tune horizon on main test accuracy or selectively extend a run. Historical CIFAR drift is a limitation, not a mandate to promise convergence at an arbitrary 200/300 rounds.

Blocks C/D are optional, prospectively planned secondary studies. Record their budget, sample size, and decision to launch before inspecting their outcomes. They are not necessary journal rules. No architecture sweep, full DAGC reproduction, new compressor, new optimizer, or hardware network deployment is currently planned.

## 5. Implementation tasks and acceptance criteria

| ID | Files/functions | Small change | Required evidence before training |
|---|---|---|---|
| I1 | `main.py`, `checkpointing.py` | Version checkpoint schema; persist/restore complete rolling history and last thresholds; validate horizon/protocol/config digest. Preserve current atomic latest save. | Uninterrupted versus resumed trajectory parity across rolling-window boundaries and freeze cases; old checkpoints explicitly flagged or rejected for prospective use. |
| I2 | `logger.py` and run setup | Atomic JSON; immutable resolved-config/source/environment manifest; separate mutable status and checksum files. | Interrupted-write recovery; complete versus incomplete status validation; hashes recompute correctly. No self-hashing manifest. |
| I3 | New small replay helper plus `config.py`, `main.py`, `server.py::_accumulate_client_update`, `compression.py` | Optional exact integer count override passed end-to-end; read/validate hashed reference schedule. Default None leaves legacy behavior unchanged. | Global Top-k count tests, payload count/byte invariants, reference mismatch rejection; legacy output parity when disabled. No k-to-ratio-to-k round trip. |
| I4 | Dedicated prospective runner under `scripts/` | Unique protocol/config-hash run IDs and namespaces; reference dependency validation; one run/resume per invocation. | No collision with old logs/checkpoints; skip only matching completed configurations, not filename/round count alone. |
| I5 | Diagnostics helper, client result schema, logger | Read-only common-budget measurements and actual allocation fields. | Diagnostics on/off preserves model, residuals, participant schedule, and training RNG. |
| I6 | Separate prospective analysis/plotting scripts | Read only validated complete new cohorts; provenance table and paired analyses. | Hand-calculated fixtures; duplicate/partial/mismatched cohort rejection; historical tables unchanged. |

Preserve local optimizer lifecycle. Do not introduce optimizer persistence across FL rounds merely because checkpoints exist. Same-environment CPU deterministic checks establish logic parity; T4/RTX3050 checks must document nondeterministic numerical tolerances rather than promise bitwise equality across hardware. Prefer whole paired seed blocks on one hardware/software environment. If a run migrates hardware, record it and apply a predeclared sensitivity policy.

**Gate R:** I1-I4 pass before any expensive cohort. Check full tensors/residuals, thresholds, EMA histories, client IDs, counts, RNG, LR, and logs after resumption, not accuracy alone. A correctness fix is necessary for faithful multi-session execution but cannot retroactively certify historical runs.

Implementation sequence. Reversible offline checks can proceed while Gate N is open. The full training cohort and any novelty claim still depend on the evidence and launch gates.

1. Preserve the existing uninterrupted path. Save both threshold histories, cached thresholds, previous tiers and the enabled detailed-diagnostic history and rank state. Record the initial resolved config digest before round-dependent changes. Prospective checkpoints require schema, protocol, config, data identity and planned horizon matches, plus compatible RNG state. Legacy recovery needs a visible provenance warning. Use one explicit checkpoint root for both load and save in the prospective runner.
2. First exercise interruption and recovery with scripted per-client deltas, controlled RNG draws, and a fixed final horizon. Interrupt directly after a checkpoint save so the test covers an actual resumed trajectory. Include a threshold freeze with previous thresholds different from the candidate percentiles, a rolling-window eviction, and a log ahead of the checkpoint. Treat the checkpoint's committed round/history as authoritative during recovery. The existing uniform-mode resume test does not exercise rolling state.
3. Log participant order and exact payload counts directly. Where `gamma=1` and participation is unaffected by tiers, verify the selection RNG naturally produces the reference's ordered IDs and reject divergence. This retains normal RNG advancement. Keep separate natural tiers and actual counts. Require plain error feedback with tier-aware resets disabled for the first replay protocol so tier labels do not change residual recurrence independently of the assigned counts.

## 6. Diagnostics that can explain, not invent, a mechanism

Log at selected predeclared rounds (proposal: every fifth round after warm-up, fixed before launch) to limit overhead. Record scalar summaries rather than full client tensors.

- Raw and EMA parameter divergence, client sample count, raw model-delta norm, effective EF-corrected update norm, actual allocated count and aggregation weight.
- At common k_low=max(1,floor(0.005 N)) and k_high=max(1,floor(0.02 N)), measure reconstruction error of the SAME effective update without updating EF twice. Record absolute squared error reduction and normalized reduction; zero norms get a validity flag. Actual assigned-budget error alone does not measure marginal value.
- Compare divergence ranking with that common-budget benefit. Top-k error reduction is not evidence of improved generalization; make that distinction in captions.
- Optional leave-one-out weighted aggregate alignment using raw deltas; record the reference and guard zero norms/zero remaining weight. Do not include a client's own delta in its comparison reference.
- Aggregate within rounds and within runs; independent seeds, not client-round rows, determine inferential sample size. Predeclare treatment of undefined Spearman correlations/ties.

Candidate interpretation only: parameter-state cosine may primarily reflect update geometry or client size rather than useful compression allocation. Do not present this as discovered until measured, and do not claim a causal mechanism from correlations. Literature gate must also check whether the same diagnostic conclusion is already known.

## 7. Statistical and compute planning gates

**Gate S: freeze a prospective protocol before main results.** Primary contrasts are reference-original minus replay-flat and reference-original minus replay-random. Use the multiplicity family specified for the selected scope in §4. Reverse-versus-original/flat and diagnostics are secondary. Define their correction family separately and label exploratory unless separately powered. Keep historical estimates exploratory.

Unit: independent seed/partition block; endpoint: mean test accuracy in the final 20 of the predeclared T rounds. Report all seed differences, sample SD, paired effect CIs, and drift separately. Specify what variation the seed covers; with one model seed per partition, do not claim to separately estimate partition and initialization variance.

Exact two-sided sign flips have minimum p=2/2^n. Five seeds cannot reach 0.05 even uncorrected. For four primary tests, seven only permits the first Holm threshold mathematically; it does not establish useful power. Paired exchangeability/sign symmetry is an assumption, not guaranteed by sharing seed IDs. Discuss its plausibility for reference-conditioned controls; report paired t sensitivity and do not label inference assumption-free. [SciPy paired permutation documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats/permutation_test.html).

Before choosing n_F/n_C:

1. Produce a planning report from existing paired differences, explicitly marking their selection history and protocol mismatch. Historical DAGC variability is not an unbiased variance estimate for replay routing.
2. Authors select and justify a smallest practically meaningful effect and CI-width target; these are scientific choices, not facts that literature can automatically supply. Do not invent a margin in this document.
3. Use disjoint pilot blocks if needed to assess variance; they remain excluded from confirmatory estimates. Lock sample size before main outcomes. Compare conservative variance scenarios and small-sample uncertainty, not just the most favorable estimate.
4. Simulate the planned family and test under stated assumptions; target 80% power at the chosen effect as a proposed planning criterion and report precision too. If infeasible within measured compute, narrow claims or use an explicitly precision-focused descriptive design. Do not substitute a test after seeing results to achieve significance.
5. Fix seeds, partition generation, hardware assignment, horizon, stopping, completion checks, missingness, and failure policy. No significance-based stopping. Numerical instability without demonstrated infrastructure malfunction is an outcome, not a reason to silently replace a seed.

Existing inference remains exploratory, including its history of adding seeds. CIs from the old analysis are unadjusted paired t intervals; do not relabel as simultaneous intervals. No equivalence claim without a justified prospective margin and adequate precision.

#### Planning evidence from archived endpoints

Paired standard deviations calculated from `results/plateaus.csv` in percentage points. These are sensitivity anchors from historical controls with different matching and provenance, with especially high uncertainty for CIFAR-10.

| Dataset | Paired seeds | Original minus historical random SD | Original minus approximately matched flat SD | Illustrative 95% paired t half-width at n=8, using the larger SD |
|---|---:|---:|---:|---:|
| FEMNIST, 0.5%, EF on | 8 | 0.070 | 0.094 | 0.079 pp at observed SD, 0.157 pp at twice that SD |
| CIFAR-10, 0.5% | 3 | 0.908 | 0.818 | 0.759 pp at observed SD, 1.518 pp at twice that SD |

The illustration uses `t(0.975, 7) × SD / sqrt(8)` for one interval, conditional on the assumed SD. It gives neither simultaneous precision nor a power result. With two Holm tests, six independent paired blocks are the mathematical floor for a two-sided exact sign-flip rejection. If replay variance is larger or the meaningful effect is small, six or eight may give poor precision or power. Choose the effect and precision target before simulating power or locking seeds. FEMNIST uses the same fixed held-out writers across seeds, so uncertainty is conditional on that test set. The seed varies the sampled training writers, initialization and training randomization.

#### Main FEMNIST protocol frozen before data collection

- 32 seed blocks, using every integer seed from 3500 through 3531 inclusive. Pilot seed 3402 is excluded. Each block runs the original router, flat replay and random replay on one Kaggle T4 with matching source, environment, dataset revision and initialization. Use revision `df739a2b09df2b5cc1ec93107659b9a9a8566487`, the runner's 0.1 retention scale and the 150-round horizon. Allocate blocks in ascending seed order, with 6/7/6/7/6 planned blocks per session and 45 minutes budgeted per block.
- Compute each arm's mean logged test accuracy over rounds 131–150, converted to percentage points. Primary outcomes are paired original-minus-flat and original-minus-random mean differences. Report all seed differences and paired SDs. Use two 97.5% paired t confidence intervals for at least 95% simultaneous coverage under the paired t assumptions. Target precision rather than a significance threshold or equivalence claim.
- Validate completion markers, log hashes, all 150 rounds, participant order, exact per-round upload totals, flat count spread and random count multiset before analysis. Include only complete three-arm blocks in the primary analysis. List every incomplete block and reason. Resume infrastructure failures from verified checkpoints with the same settings. Preserve numerical failures in the ledger. No substitute seeds, outcome-driven retries, sample-size increases or early stopping based on accuracy.
- Archive logs, manifests, completion markers and console evidence after each block and verify the archive off-session before relying on it. Keep recoverable checkpoints while a block is unfinished. The verified pilot evidence ZIP was exported. The 1.93 GiB final-checkpoint ZIP was verified in Kaggle, but its local download was not confirmed. Do not budget checkpoint downloads at the earlier reported one-second rate.
- This freezes the statistical choices. The evidence-only validator passed against the downloaded pilot ZIP and rejected a modified log. It verifies logged evidence and records the checkpoint checksum from each completion marker. Verifying the actual checkpoint bytes still requires the checkpoint file. Keep it through block completion and the off-session evidence check. Use the evidence validator to recognize archived blocks rather than rerunning the training command after checkpoint removal.
- Contribution decision for launch: study the original DivRoute policy on FEMNIST as a reference-conditioned empirical audit. The DCCF public preview establishes overlap in adaptive client allocation and residual feedback. Its exact controls remain unverified, so claims of novelty relative to DCCF and claims about its performance are outside this study. Gate N remains open for journal novelty. The audit has a defined question and value as a controlled validation even if a later full-text review finds similar controls.

**Gate C: measured compute/storage budget.** All prospective GPU work runs on Kaggle. On the actually assigned GPU, benchmark representative rounds after the epoch warm-up (round 16 onward), preprocessing, checkpoint serialization, diagnostics, and evaluation. Record peak VRAM/system RAM, wall time, and checkpoint/log/dataset sizes. No batch-size, precision, or accumulation changes to fit hardware without protocol review. First try identical settings; a verified OOM makes that hardware unsuitable for that run until reviewed.

Historical FEMNIST timing anchors are 11.1–11.7 minutes per 150-round T4 run for the 5% `pureinvert` variant and 32–38 minutes per 150 rounds extrapolated from two 60-round dense FedAvg RTX3050 runs. See [accuracy master plan](DIVROUTE_ACCURACY_MASTER_PLAN.md), §§31 and 45. These are different settings from prospective replay. Use them for initial feasibility estimates.

| FEMNIST paired seeds (illustrative) | Runs with three arms | T4 time at historical rate | RTX3050 time at extrapolated historical rate |
|---|---:|---:|---:|
| 6 | 18 | 3.3–3.5 h | 9.6–11.4 h |
| 8 | 24 | 4.4–4.7 h | 12.8–15.2 h |
| 12 | 36 | 6.7–7.0 h | 19.2–22.8 h |

Times exclude prospective setup, checkpoint export, diagnostics and retries. For an illustrative eight-seed scope, reserve about 6–8 T4 hours across sessions or 16–20 RTX3050 hours as initial planning allowances. Schedule complete individual runs within sessions where measured runtime permits. Gate R still covers unexpected interruption and recovery. The local RTX3050 is visible with 6,144 MiB VRAM. Actual GPU access and peak memory for replay remain open.

Archived CIFAR-10 console runs report 55.9 and 80.9 minutes for 150-round DAGC-inspired controls. At those rates, 32 CIFAR runs alone would take about 30–43 run-hours before setup, diagnostics, exports and retries.

Start with the hardware actually intended for FEMNIST. Verify its storage and ability to export and recover files with synthetic payloads. Use any representative archived measurements with recorded hardware/config identity to set the initial ceiling. If representative real-data timing still requires training, resolve the launch hold before executing a timing pilot. A short pilot protocol must fix its resource ceiling, define an interruption at a committed checkpoint, reach the post-warm-up regime, and exclude pilot seeds from main inference. Full-cohort Gate C still requires a defensible upper time estimate and actual available hours. Additional hardware needs testing only if the cohort will use it.

Estimate total time as setup + sum(measured costs by round regime) + diagnostics + saves + expected replay after interruptions. Calibrate against a completed pilot; report uncertainty. Record actually available GPU hours before approving A+B. Account count is not a compute guarantee.

The runner is `scripts/run_femnist_replay.py`. It defaults to dry-run and prepares one arm and seed with an explicit final horizon and pinned FEMNIST revision. `--stop-after-round` ends at a five-round checkpoint boundary without changing the horizon. Export the entire run directory and restore it under the output root before resuming. The same source, package versions, GPU model, dataset revision and config must be available in the new session. The `--execute` launch path is pending Kaggle validation and protocol approval under Gates R/S/C.

**Bounded timing pilot.** Use one Kaggle T4, reference arm, pilot-only seed 3402 and FEMNIST revision `df739a2b09df2b5cc1ec93107659b9a9a8566487`. Keep the 150-round learning-rate horizon and stop after the round-25 checkpoint. Record rounds 16–25, initialization, checkpoint size and peak memory. Limit the process to 45 minutes plus up to 30 seconds to terminate. Export the pilot directory separately from prospective study runs. A timeout or OOM is a feasibility result. Full-cohort launch remains gated.

**Pilot outcome, 2026-11-14.** The T4 reference pilot stopped at round 25 with exit code 0 and a 644.8 MiB checkpoint. The interval between saved checkpoints at rounds 15 and 25 was 48 s, or 4.8 s per full-epoch round including periodic saves. Extrapolating from round 1 through the round-15 checkpoint (53 s) and 135 full-epoch rounds yields about 12 minutes per 150-round reference run after initialization. At that rate 24 runs take about 4.8 run-hours before setup, export and contingency. Control timing, startup duration, peak GPU/host memory and Kaggle hours available were unmeasured in the supplied excerpt. Eight seeds remains an illustration. Keep pilot seed 3402 out of the main cohort.

**Budget and precision proposal.** The user can commit 30 T4 hours in six-hour sessions and prefers the smallest resolvable gap. Plan around 32 paired seeds (96 runs) with a precision-focused endpoint. Allocate 15 minutes per run provisionally, giving 24 run-hours and six hours for setup, exports and retries. A five-session layout of 6/7/6/7/6 complete seed blocks fits arithmetically. Keep each block on one T4 and one software environment. For 32 blocks, Bonferroni-adjusted paired t intervals for the two contrasts have approximate half-widths of 0.04, 0.08 and 0.12 percentage points at paired SDs of 0.094, 0.188 and 0.282 pp. These are planning scenarios based on historical variability and do not establish replay precision. Use the existing disjoint pilot seed to measure full-run reference, flat and random costs including exports before freezing the count. Reduce the proposed count before main results if measured costs require it. Avoid an equivalence claim without a justified margin.

**Completed pilot block, 2026-11-14.** Seed 3402 resumed from round 25 and completed its reference arm in 10.9 minutes including reinitialization. Both 150-round controls finished in 12.6 minutes each, with exit code 0 and all three completion markers present. Allow roughly 37–38 minutes per block from the pilot, accounting for the initial reference segment. This projects roughly 20 hours for 32 blocks before session setup, exports and retries. The 45-minute block allocation still gives a total of 24 run-hours. Full-run archive footprint, export time and peak memory remain unmeasured. Check free disk space and stage verified exports by block because the runner retains checkpoints at rounds 50, 100 and 150 plus `latest.pt`. Seed 3402 is excluded from the main analysis.

**Pilot archive, 2026-11-15.** All three completed arms were packaged in a verified 7.69 GiB ZIP. Creation took 16.1 s, and ZIP verification plus SHA-256 took 27.8 s. Free space was 10.74 GiB before creating the ZIP. SHA-256: `975f62268ac26ce0a1e9fbb7904a916db6f50c8db4b350aac4e77a43300ed413`. Download time and destination capacity remain unknown. Retaining all checkpoints at this rate would require about 246 GiB for 32 blocks. For feasibility planning, test a per-block archive with the final checkpoint for each arm, logs, manifests, completion markers and console output. Keep intermediate milestones while the run is active and verify the archived final checkpoints against their completion markers before deciding on cleanup. The smaller export has not yet been measured.

Export checkpoint, manifest, log, and hashes before leaving a session; verify restore in the next session. Notebook working storage persistence is not assumed. Keep latest plus one validated recovery checkpoint while active, clean old milestones only after verification, and measure free space before data downloads. Do not delete sole raw sources or unfinished-run checkpoints. Archive completed evidence before optional checkpoint removal. Keep a launch ledger and detect duplicate run IDs across workers.

## 8. Journal requirements and manuscript deliverables

The following requirements were checked on the journal's official author page; refresh them before submission. This is not a declaration that the unfinished paper already complies. [Author instructions](https://link.springer.com/journal/11227/submission-guidelines).

| Check | Status |
|---|---|
| Choose subscription route; publisher currently states no APC | Verified route; submission pending |
| Title page with authors, affiliations and corresponding-author contact details | Pending authors |
| Abstract 100-150 words; 4-6 keywords | Pending draft |
| Editable sources, figures/style files and matching compiled PDF; LaTeX encouraged, Word accepted | Pending artifact |
| Decimal headings, at most three levels; defined abbreviations; correctly formatted references and artwork | Pending review |
| Data Availability Statement; supporting data access and restrictions described | Pending release |
| Author contributions and competing interests supplied through submission interface; funding/ethics statements as applicable | Pending authors |
| Coauthor approval, permissions where needed, no simultaneous submission | Pending authors |
| No author biographies/photos: journal has discontinued them | Apply at drafting |

AI-assisted drafting must follow the current publisher policy; keep an accurate usage record and human verification. [Policy](https://www.springernature.com/gp/policies/editorial-policies/ai-manuscript-preparation).

Local editorial checks we impose, not invented publisher rules:

- Main figures: paired historical effects with provenance; replay paired effects for A/B; accuracy versus cumulative payload; reference/controls byte-equality audit; common-budget marginal-benefit diagnostics; optional sensitivity panels.
- Tables: complete resolved settings, data splits and leakage checks, model sizes, run/provenance inventory, prior-work distinction, limitations, compute/diagnostic overhead with actual measurements.
- Generate scientific plots from archived numerical data with reproducible plotting code, not generated illustrative curves. Link every figure/table to input hashes and script.
- Report uplink separately from downlink and any modeled control metadata. The simulator centrally sees dense states; no claim of measured end-to-end traffic or wireless efficiency. Count/reveal that assumption rather than claiming a free deployable score protocol.
- Manuscript order: Methods and Experiments; Results; Discussion/Limitations; Related Work/Introduction; Abstract last. Prism may assist drafting; repository artifacts remain authoritative.
- Provide minimal reproducible configs, environment lock, dataset acquisition instructions/licenses, source snapshot, analysis commands and artifact checksums. Archive a persistent release if possible. Do not redistribute datasets without rights.
- Record author-approved contribution paragraph and scope rationale. Recheck recent journal papers and obtain scope clarification if fit remains doubtful; no email has been sent by this assistant.

No claim that there is a mandatory journal seed count, dataset count, theorem, real-network experiment, or successful p-value. Scientific adequacy and editorial acceptance remain review judgments. If this target is unsuitable, research another no-mandatory-APC journal before reformatting; IEEE Access is not a cost-free fallback.

## 9. Ordered work packages and completion ledger

| Order | Deliverable | Exit condition | State |
|---:|---|---|---|
| 1 | Literature comparison and contribution decision (Gate N) | DCCF/AdaFL overlap resolved to the extent needed; specific open question documented | OPEN |
| 2 | Baseline evidence inventory | Existing hashes checked and experimenter-reported uninterrupted execution recorded | VERIFIED for the archived manifest |
| 3 | Resume and atomic-log hardening (I1/I2) | Full-state resumed/uninterrupted tests pass (Gate R) | CPU scripted recovery and atomic logs implemented. Prospective manifest and hardware validation pending. |
| 4 | Replay integer-count plumbing and runner (I3/I4) | Legacy parity and byte/multiset/schedule invariants pass | Runner and prospective capture implemented. Scripted CPU and Kaggle T4 resume checks pass for reference, flat and random. Real-data pilot pending. |
| 5 | Read-only diagnostics (I5) | On/off parity and common-budget metric fixtures pass | PLANNED |
| 6 | Technical and planning pilots | Measured Kaggle resources, variance limitations and time estimates recorded | PLANNED |
| 7 | Frozen protocol/statistics/compute authorization (Gates S/C) | Actual n, seeds, costs, horizon, effects and failure rules fixed | OPEN |
| 8 | A+B or explicitly narrowed A cohort | Complete paired blocks or documented failures, no selective reporting | NOT STARTED |
| 9 | Analysis, figures, optional prespecified sensitivity | Reproducible outputs; all completed arms included | NOT STARTED |
| 10 | Manuscript and journal compliance review | Requirements matrix, citation audit, author approvals and data release complete | NOT STARTED |
| 11 | Submission and revisions | User submits/authorizes submission; address actual reviewer comments | NOT STARTED |

Immediate next implementation task, after the contribution gate: **resume-state parity**, not new experiments. The original routing equation is frozen. New code must be small, optional, and tested against the legacy path.

Unresolved inputs: full DCCF details; exact novelty distinction; author identities/contributions and submission timeline; smallest meaningful effect/desired precision; available Kaggle hours and session persistence; measured GPU time/memory; final seed counts. These are deliberately unresolved rather than assumed. Independent work can proceed where these inputs are not dependencies.

## 10. Maintenance and submission gate

For each update record date, evidence, decision, affected claims and completed checks here. Keep proposed and executed experiments separate. Do not mark the journal goal complete on manuscript completion or submission: publication requires acceptance and final publication steps outside our control.

Before submission: every primary claim must map to inspected artifacts; every literature distinction to a verified source; every requirement to a completed check. If evidence contradicts the original expectation, revise the conclusion rather than the data. If novelty remains unresolved, do not assert it in the abstract or cover letter.

### Change log

- 2026-11-11: Initial plan saved after code and primary-source research. Incorporated user's no-mandatory-fee constraint and verified RTX3050 hardware. Replaced normalized-router-first recommendation with minimally invasive reference replay. Identified existing atomic checkpoint save and missing rolling-threshold resume state. Added DAGC/AdaFL/DCCF novelty risks. Left statistical sample size and publication outcome explicitly unguaranteed.
- 2026-11-12: Compared the accessible DCCF preview, AdaFL methods/evaluation, and related primary sources. DCCF's exact metric and controls still require the full methods. Verified historical manifest hashes and FEMNIST payload fixtures. Scoped feasibility planning to three FEMNIST arms with reverse rank and CIFAR-10 conditional. Added archival precision and timing checks. Springer reconfirmed that the subscription option has no APC and online color is free. Use figures that also read in grayscale for print. Routing code and historical files were untouched. No training or timing pilot was launched.
- 2026-11-12: Recorded experimenter confirmation that historical runs never resumed. Added FEMNIST-specific estimates from archived T4 and RTX3050 timings.
- 2026-11-12: Continued general recovery work while DCCF full methods remain inaccessible. New checkpoints persist routing history and diagnostic state, validate the original horizon and resolved configuration, and fail on RNG restore errors. Legacy resume provenance is flagged. JSON logs now use atomic replacement. CPU tests use scripted updates and no local optimizer steps. Prospective protocol identity, run manifests, replay controls and device validation remain pending. No training was launched.
- 2026-11-12: Approved offline replay development as a reversible step while DCCF's exact controls remain unverified. Manifest-hashed historical FEMNIST logs are fixtures only. Flat and random allocation passed participant and byte checks for all 300 archived rounds. Scripted server aggregation confirmed exact sparse FP32 payloads and plain error-feedback residuals. No training runner was enabled.
- 2026-11-14: Kaggle exposed two Tesla T4s. The runner dry run and scripted GPU checks used one T4. The dry run resolved FEMNIST revision `df739a2b09df2b5cc1ec93107659b9a9a8566487`. A synthetic checkpoint passed SHA-256 verification and tensor restore in a second session. The runner test copied each round-5 checkpoint directory within a single session, then resumed to round 10. Reference, flat and random matched uninterrupted logs, model, server, routing, residual, client and RNG state exactly. No real FEMNIST training ran.
