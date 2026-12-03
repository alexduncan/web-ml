# Rigorous Model Evaluation Framework for `web-ml`

**Status:** planned — [Rigorous Model Evaluation Framework](../../plans/archive/rigorous-model-evaluation.md)\
**Updated:** 2026-11-21  
**Proposed location:** `specification/plans/rigorous-model-evaluation.md`  
**Purpose:** Implementation specification for coding agents; academic evaluation evidence for a master's dissertation.  
**Verification:** Expanded into [Rigorous Model Evaluation Framework](../../plans/archive/rigorous-model-evaluation.md); review tracked there.

## 1. Context and objective

`web-ml` is a machine-learning library for training models in the browser, with an educational application focused on accessible machine-learning and responsible AI literacy. The repository already implements an optional scikit-learn differential suite described in `specification/internals/testing/` and run with `bun run benchmark:sklearn`.

The existing suite fits **real `web-ml` worker-backed models** through the Bun browser harness, production orchestrator, compute worker and WASM artifacts, and compares them with **scikit-learn 1.9.1** using pinned Python dependencies. It currently covers **15 cases** across linear regression (3), Bernoulli NB (1), Multinomial NB (1), Gaussian NB (1), KNN (3), decision tree (1), logistic regression (2), MLP (1) and SVC (2). It focuses on numerical agreement, has case-specific tolerances, and explicitly **does not** time training.

**Do not replace or weaken that suite.** Add a reproducible evaluation framework that answers four distinct questions:

1. **Numerical correctness:** Does `web-ml` implement its documented mathematical and API semantics correctly?
2. **Predictive equivalence:** Under matched conditions, is generalisation performance comparable to scikit-learn?
3. **Robustness:** Does `web-ml` behave correctly across a deliberately varied input and configuration space?
4. **Browser feasibility and computational performance:** How do training, prediction, loading and responsiveness scale in the actual browser environment? What is the native scikit-learn reference performance on the same machine, interpreted as a *cross-runtime* comparison?

The goal is **well-supported evidence**, not a claim of byte-for-byte scikit-learn compatibility or identical algorithms, runtimes, RNG streams, weight initialisation or speed.

## 2. Non-negotiable requirements

- **Inspect the repository first.** Read `AGENTS.md`, `CONTRIBUTING.md`, the specification index, the public model inventory, the existing differential-testing document, the Python reference helper, its dependency lock/pins, the Bun harness, and relevant package scripts. Reconcile this plan with the actual public model catalogue; do not assume unlisted implementations or options exist.
- Preserve `bun run benchmark:sklearn`, its existing fixtures, tolerances, version pin, exit codes, error handling and CI behaviour. New capabilities should reuse existing infrastructure without introducing Python into normal browser packages or `bun run test`.
- For all end-to-end `web-ml` comparisons, use the **public model and worker/WASM training path** already exercised by the benchmark; never replace it with `fitInternal()` or a local TypeScript approximation. Unit-level mathematical tests may target lower-level functions separately and must be labelled as such.
- Treat scikit-learn as a **reference implementation**, not as the source of truth when algorithms legitimately admit different solutions.
- Each comparison must document matched estimator semantics, reference mapping, options, precision, class ordering, preprocessing, target definition, solver, regularisation, convergence and exclusions. If comparable semantics are unavailable, mark the comparison `not-comparable` with a reason; **never silently adapt either model**.
- Do not alter model implementations, hyperparameters, tolerances, targets, dataset splits or reporting thresholds simply to make benchmarks pass. Expose failures and document the explanation. Any implementation fixes must be separate, reviewable changes.
- All experiments must be reproducible: immutable case IDs, seeded dataset and split generation, exact sample indices, pinned dependencies, recorded seeds/toolchain/runtime configuration, git commit and dataset hashes.
- No dataset leakage: split data before fitting transforms; fit scaling, imputation or feature selection on the training portion of each fold only. Both implementations must receive identically transformed arrays, or equivalent explicitly documented training-only pipelines.
- Never assert that native Python and WebAssembly timings measure pure algorithmic efficiency. Report the environments and timing boundaries separately.
- Avoid excessive build, test or browser dependencies in the normal development loop; keep full evaluations opt-in.

## 3. Research design and test layers

### 3.1 Layer A — mathematical and numerical correctness (CI gate)

Retain the 15 existing differential cases. Expand coverage across the public catalogue with small, deterministic, hand-verifiable cases and carefully constructed edge cases. For each model, add only checks justified by its semantics:

- Linear models: fitted coefficients/intercepts where uniquely identifiable, holdout predictions, residuals, and objective or optimality conditions where practical.
- Classifiers: fitted class set and order, prediction shape and labels, probability or decision-score shape, finite outputs, and exact class identity when the reference decision is well away from ties/boundaries.
- Probabilistic classifiers: compare aligned class probabilities when semantics genuinely match; verify finite values, valid ranges and normalisation **when the API promises normalised probabilities**.
- Neighbour/tree models: voting, distance, split/leaf and tie rules when defined; use a unique optimum where an exact match is required.
- SVMs: class-label orientation, decision score and margin semantics, support-vector-derived predictions where compatible; account for solver tolerances and known sign differences.
- Optimisation-based and stochastic models: compare invariant properties, loss/convergence diagnostics where exposed, and downstream predictive quality; do not demand matching weight vectors when initialisation or optimiser trajectories differ.
- Rank-deficient linear systems: compare fitted values/residuals rather than non-unique coefficients.
- Regression and classification metrics: independently test their calculation on small hand-derived examples if metrics are implemented in `web-ml`.

Use the existing comparison rule `abs(actual - reference) <= atol + rtol * abs(reference)`, with per-case tolerances. Record maximum absolute error, maximum normalised error and case-level pass/fail. Shape errors, non-finite unexpected outputs, missing outputs and unexpected exceptions fail immediately. Tolerances must be selected and justified *before interpreting final results*, not relaxed retrospectively.

Add **metamorphic and property-based tests**, where their mathematical assumptions hold (for example: predictions are invariant to permuting inference row order, and returning to the original order restores the original outputs; probability values are valid; fitting does not mutate caller-owned inputs). Condition training-row permutation invariance on model and optimiser semantics; it is **not universal**. Include repeat-fit determinism only when an API promises it.

For negative-input tests, distinguish between documented validation failures and unsupported input capabilities. Invalid dimensions, invalid targets, non-finite data, empty inputs and single-class cases should produce actionable, documented failures where applicable. Do not make unsupported features mandatory solely because scikit-learn accepts them.

### 3.2 Layer B — predictive equivalence (dissertation evidence)

Use **exactly the same dataset arrays, feature ordering, targets, train/validation/test indices and preprocessing** for `web-ml` and scikit-learn. Construct a manifest before fitting either model, then share it with both runners. The implementation may generate data using Python/NumPy, but only a **materialised dataset/manifest**, not separately seeded RNGs in two languages, guarantees identical inputs.

Dataset families (start modest and make sizes configurable):

| Family | Proposed cases | Purpose |
|---|---|---|
| Simple synthetic | Separable and overlapping binary classification; 3-class classification; linear and nonlinear regression; n≈100–500 | Diagnosable behaviour and basic generalisation |
| Challenging synthetic | Class imbalance, feature noise, redundant/collinear columns, different feature scales, nonlinearity; n≈500–2,000 | Detect configuration and stability problems |
| Canonical public datasets | e.g. Iris/Wine or Breast Cancer for classification; Diabetes for regression, with provenance | External validity beyond hand-designed fixtures |
| Larger synthetic | e.g. n≈1,000/5,000/10,000 where feasible per model | Scaling, runtime and resource limits; not a universal requirement |
| Educational-domain datasets (optional) | One appropriately licensed, documented dataset already used in the application | Illustrate practical relevance and limitations |

Choose datasets **per model**: algorithms have different requirements, and not every dataset/model combination is meaningful. Add dataset cards/manifests recording provenance, license, class balance, n, p, preprocessing, split method, seed, feature/target meaning and any subgroup attributes. Do not add sensitive personal datasets without a clear, documented basis. Public illustrative datasets do not automatically confer external validity to all browser use cases.

For a feasible default dissertation profile, use **5 folds × 3 predetermined repeat/split seeds**, where size and compute allow; use fewer runs only with an explicit reason and retain the exact fold results. For classification use stratification where supported; for regression use suitable K-fold splits. Dataset-specific non-IID structure may require group- or time-aware splits instead of random stratification. Do not assume correlated folds are independent observations. All preprocessing must be fitted inside each training fold. Use a separate untouched test set when tuning or choosing models; if hyperparameters are selected through automated search, use a valid inner-validation/nested-CV design rather than reporting tuned validation scores as unbiased test performance.

Do not tune each implementation until its performance matches the other. Prefer a small set of **pre-registered matched configurations**; where solvers or parameterisations differ, explicitly explain what is and is not equivalent. Random seeds make each implementation reproducible, **not** guaranteed to follow the same random path.

Measure on the same validation/test rows:

- Classification: accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1, confusion matrix; ROC-AUC and log loss **only when defined and the supplied scores/probabilities have compatible semantics**. Include a majority-class baseline for context.
- Regression: MAE, RMSE and R² where defined, plus residual diagnostics. Include a mean-target baseline for context.
- Compare **paired results** by case/fold/repeat: `web-ml - scikit-learn` (specify sign; for loss metrics negative means improvement), prediction agreement, and appropriate probability-score distances when comparable. Report the distribution of differences, not just the mean. Record per-fold raw scores to enable reanalysis.
- Treat accuracy/F1/RMSE differences as **predictive performance evidence**, not proof that individual algorithms have identical internal parameters.

**Threshold policy:** A universal “within 1%” rule is scientifically unjustified across all models and datasets. Agree on model/dataset-specific acceptance criteria before inspecting final results. Illustrative screening thresholds (e.g. absolute mean macro-F1 difference of 0.02) may be reported as *provisional diagnostics* but must not become automatic CI gates without empirical/algorithmic justification. If results differ, investigate solver choices, convergence, split indices, numerical precision, implementation bugs and legitimate model variations. Do not silently drop failed cases.

Statistical summary: show mean, SD or robust spread of paired differences over repeated splits, with clear n and the unit of repetition. Any confidence interval must respect paired/correlated resampling and be interpreted cautiously for small datasets; avoid naive significance tests treating every CV fold as independent. Raw per-fold results are mandatory even if no inferential statistics are used.

### 3.3 Layer C — robustness and specification compliance

Construct a model capability matrix and run supported variants on: tiny/medium datasets, one/many features, binary/multiclass where supported, different label encodings, imbalance, duplicated observations, constant/redundant features, varied magnitudes, near-boundary inputs, and train/predict shape errors. Vary a limited number of meaningful hyperparameters per model. Enumerate unsupported cases rather than treating them as defects.

Require predictable handling of invalid or degenerate inputs, no accidental mutation of user data, stable class-label mapping, well-formed/finite output, documented worker errors, no unhandled promise rejection, cancellation recovery (where supported) and repeatability under stated conditions. Include a model's documented convergence or degenerate cases in the result rather than suppressing warnings.

Consider a small additional metamorphic suite independent of scikit-learn (for example, applying a known permutation to prediction rows, or duplicating inference rows). Keep numerical tolerances and preconditions explicit. Add lightweight fuzz/property tests if an existing compatible library is already in the repository; otherwise deterministic generated cases are sufficient initially.

### 3.4 Layer D — performance and browser feasibility (separate, non-gating)

Implement **two different timing perspectives**, labelled unambiguously:

1. **Actual-browser `web-ml` timings** using a pinned Chromium version (e.g. an existing Playwright setup if already available):
   - `cold_start_ms`: initial script/worker/WASM initialisation and ready-to-train time, separately reported.
   - `fit_worker_ms`: time from worker fit entry to completed trained representation, measured using `performance.now()` inside the worker, where an instrumentation boundary can be added without perturbing behaviour.
   - `train_end_to_end_ms`: public training request through worker messaging, fit and result hydration until ready to predict, measured on the initiating page; document whether one-time setup is excluded.
   - `predict_ms`: fixed-size inference call on an already trained model. State whether this includes message transport and hydration.
   - `responsiveness`: during training, run a lightweight, documented main-thread interval/animation-frame latency probe (where feasible); report main-thread blocking or long-frame behaviour without equating this with comprehensive UX testing.
   - Optional peak memory only if a reliable, supported measurement API exists; otherwise report `not-measured`, **not an estimate invented from payload size**.
2. **Native scikit-learn timings** on the **same host**, using `time.perf_counter()` around estimator `fit()` and `predict()` only, with input preparation and interpreter startup excluded. Record NumPy/SciPy, Python, BLAS/threadpool and scikit-learn versions. Where possible set/record a controlled thread limit (e.g. `threadpoolctl` / BLAS env); state whether `web-ml` is single-threaded. This is a *cross-runtime, cross-implementation* reference, not like-for-like computational efficiency.

Use independent fresh estimator objects for each measured fit; do not repeatedly fit a stateful model unless fresh fit semantics are guaranteed. Preload all inputs outside measured sections. Warm up the runtime before **warm** benchmarks, explicitly separate one cold run, and collect repeated wall-clock samples (suggested minimum: 3–5 warmups and 10–20 measured repeats for reasonably short cases; fewer for expensive cases with the reduction documented). Collect raw times, median, p95 and spread. Avoid claiming the p95 of 10 samples is a stable tail-latency estimate. Keep measurements sequential and record interference, CPU power mode and thermal conditions where possible.

Measure at least three input sizes where algorithm-specific practical limits permit, for example n=100/1,000/5,000 with a fixed feature count; add a second feature-count sweep where useful. Use a bounded workload budget, explicit timeouts and resource caps so SVC/MLP cases cannot make CI unusable. Report growth descriptively, not an asserted theoretical complexity estimate from three points.

**Important:** The existing Bun browser harness is sufficient for worker-path *correctness* but must **not be labelled a real-browser performance test**. Browser feasibility claims require execution in an actual browser. If a real-browser harness is unavailable, leave this task explicitly incomplete and still report native and Bun-harness diagnostics separately, correctly labelled.

Timing experiments must not run as release-blocking PR checks. They should be manually reproducible and optionally run on a controlled machine as a scheduled or pre-dissertation evidence collection job. Never assert benchmark regressions across different CI hardware are meaningful without controls.

### 3.5 Optional educational/fairness validation

If a dataset with appropriately documented subgroup attributes is used, compute **descriptive** subgroup confusion matrices, positive prediction rates, TPR/FPR and group sample counts, with labels and denominators recorded. Preserve the same decision threshold and label orientation across implementations. These statistics are pedagogical illustrations of how training decisions affect outputs; **matching scikit-learn is not evidence that a model is fair**. Do not claim a particular fairness criterion or individual-level fairness without separately defining and validating it. Clearly identify historical bias and dataset-specific limitations.

## 4. Architecture and proposed repository changes

Follow current repository conventions; below are **proposed** names, not a license to overwrite existing files:

```text
scripts/
  benchmark-sklearn.ts               # PRESERVE existing CI numerical suite
  sklearn-reference/                # EXTEND existing pinned Python reference
  evaluation/
    manifest.ts                      # schema, metadata and validation
    catalogue.ts                     # model/case registry and capability mapping
    datasets.ts                      # deterministic materialised datasets/splits
    compare.ts                       # reusable per-model comparisons and metrics
    quality.ts                       # paired fold evaluation orchestrator
    robustness.ts                    # supported edge-case matrix
    report.ts                        # JSON/CSV/Markdown summarisation
    browser-benchmark.ts             # actual browser benchmark entrypoint
    reference-benchmark.py           # native fit/predict timing (can live in existing Python dir)
specification/internals/testing/
  differential-testing.md            # KEEP existing methodology (actual name as discovered)
  model-evaluation.md                # document protocol, metrics and limitations
  model-evaluation-inventory.md      # capability / coverage matrix
reports/model-evaluation/            # generated, gitignored by default
```

Do not duplicate worker model adapters or maintain two contradictory model inventories. Reuse the shared fixture model IDs and Python helper where feasible. Keep Python dependency isolation and version enforcement unchanged. If filenames differ in the actual repository, adapt them after inspection and document the mapping.

Provide the following **optional** package scripts, using repository naming conventions:

```text
bun run benchmark:sklearn              # existing: unchanged
bun run evaluation:quality             # predictive equivalence and summary metrics
bun run evaluation:robustness          # supported case matrix
bun run evaluation:browser             # real-browser benchmark; opt-in
bun run evaluation:report              # regenerate report from saved results
```

Useful options: `--model`, `--dataset`, `--profile fast|dissertation`, `--seed`, `--output`, `--format json|csv|md`, `--max-runtime-ms`, and `--help`. Define defaults and ensure unknown model/dataset IDs fail clearly. Any run requiring scikit-learn uses the existing `WEB_ML_SKLEARN_PYTHON` mechanism. Use a deliberately different command for timing; do not quietly add clocks to `benchmark:sklearn`'s stable reports.

## 5. Case schema, outputs and provenance

Use typed, validated, versioned case manifests with (at minimum):

```json
{
  "schema_version": 1,
  "id": "logistic-regression/synthetic-overlap/seed-17/fold-1",
  "model_id": "logistic-regression",
  "family": "quality",
  "dataset_id": "synthetic-overlap-v1",
  "dataset_sha256": "<computed hash>",
  "split_seed": 17,
  "train_indices": [0, 1, 3],
  "test_indices": [2, 4],
  "class_labels": ["negative", "positive"],
  "preprocessing": { "name": "standard-scaling", "fit_scope": "train-only" },
  "web_ml_options": { "<parameter>": "<value>" },
  "sklearn_estimator": "sklearn.linear_model.LogisticRegression",
  "sklearn_options": { "<parameter>": "<value>" },
  "comparability": "matched-with-documented-exclusions",
  "metrics": ["balanced_accuracy", "macro_f1"],
  "notes": "Indices illustrative; the actual generator must supply complete indices"
}
```

The example is **schematic**, not a required parameter mapping; each actual case needs valid options and a complete fold. Validate unique indices, no train/test overlap, in-range indices, class coverage and data shape; do not use placeholder data in generated runs. Use a schema version and a separately hashed materialised dataset so the same case is repeatable without dependency on a future RNG implementation.

Each run writes:

- `manifest.json`: schema version, timestamp, command/config, git SHA/dirty status, dataset hashes, model inventory version, exact seed/split IDs, installed package/toolchain versions, OS/architecture/CPU, browser/build details, flags/thread counts and limits; record unknown values as `unknown`.
- `cases.jsonl`: one record per run/case/fold with status (`pass`, `fail`, `warn`, `unsupported`, `not-comparable`, `error`), reason, raw predictions/target or pointers to their separate artefacts, metric values, error measures and all IDs.
- `summary.csv`: tidy tabular results for plotting and dissertation tables, with a row per model × dataset × metric × implementation × fold/repeat.
- `timings.csv`: one row per timing repetition with timing-boundary definitions and runtime label.
- `report.md`: clear summary of scope/coverage, pass/fail counts, model comparisons, descriptive paired quality differences, timing tables, robustness findings and documented exclusions.
- Optional graphs in SVG/PNG, generated deterministically from the saved data: per-model paired quality-difference plots; training time vs data size with medians and spread; coverage matrix. Label all units and axes.

Do not commit generated result bundles by default. For final dissertation evidence, create a separately identifiable, immutable output bundle with hashes, methodology and raw data sufficient for independent reanalysis. **Failures, skipped cases and unsupported comparisons must remain visible** in all reports; no successful aggregate can hide them.

## 6. Implementation phases

**Phase 0 — repository audit and scope reconciliation (mandatory).** Inventory implemented public estimators and configurations, test harness, WASM build path, Python reference code, existing CI and constraints. Produce a coverage table identifying existing vs missing cases, and note ambiguities/incompatible semantics. Do not implement comparisons against nonexistent features.

**Phase 1 — shared evaluation schema and fixtures.** Implement versioned manifests, deterministic datasets/splits, SHA-256 hashes, reference option mappings, validation, CLI filtering and stable machine-readable outputs. Add offline unit tests for manifest integrity, metric calculations and comparison/error helpers.

**Phase 2 — expanded numerical and robustness checks.** Preserve all 15 original cases. Add model-appropriate mathematical invariants, boundary cases and contract tests; fill coverage gaps in the public model inventory. Keep fast numerical correctness gated by the existing CI workflow where feasible.

**Phase 3 — paired predictive-quality evaluation.** Add synthetic and canonical datasets; shared folds and preprocessors; matched estimator configurations; per-fold metrics and baseline; paired summaries and model/dataset-specific documented interpretations. Implement the `fast` profile first, followed by the `dissertation` profile with prescribed repeated folds/seeds.

**Phase 4 — actual browser timings.** Add a real-browser runner; measure cold start, fit worker, end-to-end training, prediction and responsiveness with separate native scikit-learn fit/predict reference timings. Implement controlled warmups, repeats, dataset-size sweeps and non-gating output. If a real-browser harness cannot run in the environment, do not mislabel results from Bun.

**Phase 5 — evidence and documentation.** Generate JSON/CSV/Markdown and optional charts from raw results; provide an executable reproduction guide and a dissertation-ready table describing experimental setup, validity limitations, capabilities/coverage and discovered failures. Document any incomplete phases honestly.

Each phase should be delivered as small, separately reviewable changes with tests and documentation updated in the same change. Keep the overall plan in `draft` until an independent plan review; do not mark it `ready` on the basis of this draft alone.

## 7. Acceptance criteria

1. All existing 15 differential cases still run unchanged and pass or fail by their original rules; `bun run test` and browser package remain free of new mandatory Python dependencies.
2. A generated, reviewed inventory maps **every publicly exposed model** to applicable numerical, quality, robustness and benchmark coverage; every unsupported or pending case has an explicit reason.
3. At least one complete end-to-end quality-evaluation case exists per model **for which a defensible reference mapping and meaningful dataset can be established**; impossible mappings are recorded without fabricated results.
4. Both implementations consume identical manifest-defined arrays and folds, and the runner asserts split non-overlap, class mapping, train-only preprocessing and output shapes.
5. The runner detects and reports non-finite results, invalid reference payloads, incompatible settings, unexpected errors and comparison failures; no case is silently skipped.
6. Numerical checks use justified per-case tolerances; stochastic models are not held to unjustified parameter identity.
7. Quality reports contain raw per-fold results, paired differences, baselines, sample counts, seeds and transparent uncertainties/exclusions; performance reports use clearly separated browser/native timing boundaries and preserve raw repetitions.
8. The real-browser suite only claims real-browser results when actually run in a browser. No uncontrolled cross-runtime timing threshold gates PRs.
9. Local reproduction commands succeed on a documented clean environment, and all generated reports contain source revision, exact dependency versions, dataset hashes and machine metadata.
10. Existing tests, builds, a11y/browser behaviour and publicly documented API remain intact. Code additions are appropriately typed, linted and unit-tested.

## 8. Explicit exclusions and threats to validity

- **Not evidence of mathematical correctness by itself:** numerical agreement with one independent implementation can reproduce shared assumptions or miss untested errors; include analytical/property tests.
- **Not universal equivalence:** different solvers, optimiser initialisation, convergence criteria, floating-point precision and legitimate ties may differ.
- **Not unbiased if tuned on test data:** retain test isolation and use nested evaluation when automated hyperparameter tuning is part of the experiment.
- **Not independent repeated observations:** repeated cross-validation folds are correlated; do not conduct naive unpaired tests across fold rows.
- **Not an apples-to-apples speed race:** browser JS/WASM and native Python scikit-learn use different execution and native-library stacks, and the harness itself affects timings.
- **Not universal browser performance:** a single machine/browser or headless Chromium test does not establish cross-device/accessibility behaviour; disclose tested platforms.
- **Not fairness verification:** subgroup parity between implementations does not establish that either model is fair, appropriate or safe for high-stakes use.
- **Not all possible inputs:** report the evaluated model catalogue, hyperparameter configurations, dataset types and constraints rather than describing the suite as exhaustive.

## 9. Agent execution instructions

1. Read the repository instructions and existing differential-testing specification in full before changing anything.
2. Inspect the real model catalogue and existing scripts, then write a compact **phase-0 audit** with a proposed file-by-file implementation map and a list of semantic mismatches requiring human judgement.
3. Follow phases 1–5 in order, avoiding duplicate frameworks or unnecessary dependencies. When a proposed file/feature already exists, extend it rather than create a rival implementation.
4. Maintain an explicit checklist mapping requirements/acceptance criteria to tests and generated artefacts. Do not weaken existing tests, alter pinned reference versions or increase tolerances without independent justification.
5. Keep correctness, quality, robustness and runtime reports separate and preserve provenance in a shared report schema.
6. Run relevant builds and tests after each phase. Do not present tests as passed if they were not executed. Include the exact commands run and results in the completion notes.
7. At completion, report actual coverage, any failed/unsupported comparisons, scientific limitations, and the specific paths/commands a researcher can use to reproduce the findings.

## 10. External methodological references

- scikit-learn documentation — Common pitfalls, data leakage, random states and repeated cross-validation: https://scikit-learn.org/stable/common_pitfalls.html
- scikit-learn documentation — Cross-validation design: https://scikit-learn.org/stable/modules/cross_validation.html
- scikit-learn documentation — Classification and regression metrics: https://scikit-learn.org/stable/modules/model_evaluation.html
- scikit-learn documentation — Estimator checks and common contract testing: https://scikit-learn.org/stable/modules/generated/sklearn.utils.estimator_checks.check_estimator.html
- MDN — `performance.now()` and web-worker timing: https://developer.mozilla.org/en-US/docs/Web/API/Performance/now
- scikit-learn 1.9.1 release notes and reference-version provenance: https://scikit-learn.org/stable/whats_new/v1.9.html

**Research note:** This document is an implementation specification, **not a claim that any expanded experiments have yet been run**. The dissertation must report only actual observed evidence, with the corresponding run manifests and limitations.

## Request dispositions

```json
{
	"schema": 1,
	"owners": [
		"rigorous-model-evaluation"
	],
	"items": [
		{
			"item": "Q1",
			"passage": "### 3.1 Layer A — mathematical and numerical correctness (CI gate)",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/benchmark-sklearn.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/sklearn-reference/extended-cases.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/metamorphic.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/rigorous-model-evaluation.md#L472"
			]
		},
		{
			"item": "Q2",
			"passage": "### 3.2 Layer B — predictive equivalence (dissertation evidence)",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/quality.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/manifest.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/datasets.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation-inventory.md"
			]
		},
		{
			"item": "Q3",
			"passage": "### 3.3 Layer C — robustness and specification compliance",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/robustness.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/catalogue.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation-inventory.md"
			]
		},
		{
			"item": "Q4",
			"passage": "### 3.4 Layer D — performance and browser feasibility (separate, non-gating)",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/browser-benchmark.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/sklearn-reference/reference_benchmark.py",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/rigorous-model-evaluation.md#L458",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation.md"
			]
		},
		{
			"item": "Q5",
			"passage": "### 3.5 Optional educational/fairness validation",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/quality.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/report.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation.md"
			]
		},
		{
			"item": "Q6",
			"passage": "## 5. Case schema, outputs and provenance",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/manifest.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/report.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation.md"
			]
		},
		{
			"item": "Q7",
			"passage": "**Phase 0 — repository audit and scope reconciliation (mandatory).**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation-inventory.md",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/rigorous-model-evaluation.md#L149"
			]
		},
		{
			"item": "Q8",
			"passage": "Provide the following **optional** package scripts, using repository naming conventions:",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:package.json",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/cli.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation.md#L36"
			]
		},
		{
			"item": "Q9",
			"passage": "**Phase 5 — evidence and documentation.**",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/report.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/report.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation.md#L36",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/rigorous-model-evaluation.md#L470"
			]
		},
		{
			"item": "Q10",
			"passage": "For final dissertation evidence, create a separately identifiable, immutable output bundle with hashes, methodology and raw data sufficient for independent reanalysis.",
			"state": "delivered",
			"evidence": [
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/report.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:scripts/evaluation/report.test.ts",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/plans/archive/rigorous-model-evaluation.md#L470",
				"web-ml@9fd1c016a0fdff9ce36b64be423c60e739fab19a:specification/internals/testing/model-evaluation.md#L36"
			]
		}
	],
	"attestation": {
		"complete": true,
		"reviewer": "Codex (gpt-6.2-astra)",
		"utc": "2026-11-25T11:51:12Z",
		"body_sha256": "28df1a6b8e69e17dc6bead10bed28d32de4a01dfa062330eed406a48cbed6802",
		"inventory_sha256": "582522917f554234a16b0b05ad6c331c9a4e6b3b543d4303dba41661f4f1c45b"
	}
}
```
