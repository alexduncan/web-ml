# Differential testing for all implemented classifiers

**Status:** archived | **Updated:** 2026-11-20T18:11:57Z
**Authors:** Codex (GPT-6) | **Created:** 2026-11-20T18:00:35Z
**Verified by:** Codex (GPT-6) | **Verified:** 2026-11-20T18:03:01Z | **Verification:** approved
**Verified hash:** sha256:8926bd78ecf6405cffd1fd7adbfb37a15a5457973094d24eb8b8b9d17cf8d8f0
**Implementation verified by:** Codex (GPT-6) | **Implementation verified:** 2026-11-20T18:11:57Z

## Goal

**Current behaviour:** The optional command and its CI job compare three worker-fitted LinearRegression OLS cases with scikit-learn 1.9.1. All eight classifiers have model tests. None enters this reference benchmark.

**Target behaviour:** The same optional benchmark gates OLS and a deterministic held-out comparison for every implemented classifier. Developers can select one model for diagnosis.

**Why:** A public worker fit exercises target encoding, fitting, hydration and synchronous inference together. Independent predictions can reveal errors that holdout accuracy alone misses.

## Scope

**In scope**

- Benchmark fixtures, reference protocol, comparison tests, dedicated CI and internal testing documentation.

**Out of scope**

- Other model families, exhaustive option combinations, new estimators and performance measurements.

**Constraints and invariants**

- Preserve the OLS cases, tolerances, per-model invocation and diagnostics. Keep Python exclusive to the optional command and its CI job. Keep public API, worker protocol and estimator behaviour stable. Use small fixed synthetic inputs without external data, network access during fitting or user information. There is no UI.

## Required reading

- `specification/internals/testing/differential-testing.md` and `specification/internals/testing/unit-tests.md` for comparison semantics and existing coverage.
- `specification/public-api/models.md`, classifier sections of `specification/public-api/hyperparameters.md` and `specification/internals/model-backends.md` for supported model semantics and build inputs.

## Codebase context

- `scripts/benchmark-sklearn.ts` selects OLS and consumes the production worker event stream and hydrated outputs. `scripts/sklearn-reference/reference.py` and `compare.ts` in that directory each currently accept OLS alone.
- `test/datasets/training-data.ts` supplies training fixtures. Classifier targets use class indices and an explicit label axis. The Python estimator consumes the original labels.
- `specification/public-api/model-specifications/index.json` identifies implemented classifiers by taskType. `.github/workflows/sklearn-differential.yml` currently builds only Zig.
- Domain skills, visual references and web guidance are inapplicable to test-only changes. Use the existing build commands.

## Technical decisions

| Decision | Chosen approach and rationale | Trade-off |
| --- | --- | --- |
| Coverage | Derive a test of case registry completeness from the public model catalogue. Run each registered case via the public worker client against a freshly fitted reference. | Model-level coverage leaves extra hyperparameters for future cases. |
| Comparison | Compare exact held-out labels in every classifier case. For deterministic probability cases align columns by class identity and compare each cell with the existing absolute-relative rule. | Optimisers can reach the same decisions through different fitted states. |
| Entry point | Keep `--model <id>` and add an aggregate invocation that CI runs, including the three OLS cases. Report model, case, installed version, options, checked outputs and failures. | A per-model invocation helps isolate a failing comparison. |

### Interfaces and behaviour

Use finite, single-label fixtures whose holdouts exercise at least two distinct predicted classes. Keep the positive and negative sides of binary decisions away from a tie. Use one shared source for training and inference inputs on both sides. Each fixture records both option mappings and the compared outputs.

| Model ID | Fixture and reference settings | Outputs |
| --- | --- | --- |
| bernoulli-nb | Binary events or thresholded features, positive scalar alpha and explicit binarisation | Labels and probabilities |
| multinomial-nb | Non-negative counts, positive scalar alpha, empirical priors | Labels and probabilities |
| gaussian-nb | Continuous features with positive within-class variance, matched variance smoothing | Labels and probabilities |
| k-neighbors-classifier | Brute-force Euclidean neighbours, explicit k, no ties at the selection or winning-vote boundary | Labels and probabilities |
| decision-tree-classifier | One informative feature, unique best split, Gini and bounded depth | Labels and leaf probabilities |
| logistic-regression | Binary overlapping classes with finite unpenalised optimum, intercept and L-BFGS on both sides | Labels and probabilities |
| mlp-classifier | Separable binary data, explicit seed per implementation, matched architecture, full batch and explicit training options | Labels on both sides of the decision boundary. Independent initialisation precludes weight or probability parity. |
| support-vector-classifier | Binary linear C-SVC with matching positive C and tolerance, calibration disabled | Labels. Native calibration has separate randomness. |

For statistical, neighbour and tree probabilities start at atol and rtol of 1e-9. For logistic probabilities start at 1e-5 for both to allow different L-BFGS termination paths. Record observed discrepancies before changing a bound. Exact labels always have zero tolerance. Check response model/case identity and uniqueness, version, class set, prediction count, matrix dimensions, finite values and tolerance. A malformed or missing result must fail with a diagnostic.

## Specification changes

- [x] `specification/internals/testing/differential-testing.md` describes runnable classifier cases, matched settings, exclusions, comparison rules, aggregate/single-model commands and both artifact builds.
- [x] `specification/internals/testing/unit-tests.md` records helper and catalogue coverage. The specification index links this plan.

## Implementation tasks

### T1 — Extend the optional reference benchmark and gate its coverage

- **Depends on:** None
- **Risk:** needs care — preserve meaningful numerical comparisons across independent estimator implementations.
- **Likely files:** `scripts/benchmark-sklearn.ts`, `scripts/sklearn-reference/`, `.github/workflows/sklearn-differential.yml`, `specification/internals/testing/differential-testing.md`, `specification/internals/testing/unit-tests.md`, `specification/README.md`
- **Must not touch:** `src/`, `test/`, `specification/public-api/`
- **Implementation:** Extend the existing runner, fixtures, Python helper and typed response checks using the table above. Use a checked mapping from each worker model/options pair to its sklearn estimator and settings. Preserve OLS behaviour and per-model selection. Build Zig and pinned Emscripten artifacts in the existing CI job and run the aggregate comparison. Document fixtures, tolerances and actual exclusions. Fail clearly if any required result or classifier is missing.
- **Acceptance criteria:**
    - [x] All eight classifier IDs in the catalogue have executable cases. The aggregate command passes those cases and the three existing OLS cases against scikit-learn 1.9.1. Single-model selection exercises only the requested model.
    - [x] Every classifier compares exact predictions on held-out examples spanning classes. The six probability cases validate row/column shape, class-axis identity and finite, tolerance-bounded values. Synthetic regressions cover a reordered axis, wrong label, malformed matrix, duplicate/missing case and catalogue drift.
    - [x] The dedicated job builds both backends and runs every case. The normal Bun suite requires no Python. The run guide reproduces both modes and records all compared quantities.
- **Verification:** `bun test scripts/sklearn-reference`, `bun run typecheck`, `bun test`, `bun run build:zig-wasm`, `bun run build:svm-wasm`; run the documented optional aggregate and single-model benchmarks as acceptance checks.
- **Progress:** [x] Completed (2026-11-20T18:09:19Z)

## Verification and definition of done

- [x] All task acceptance criteria met and relevant verification commands pass.
- [x] Specifications describe the verified fixtures, reference pin and outputs.
- [x] No unintended changes outside the plan scope.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** Investigate mismatches using per-case diagnostics. A legitimate estimator defect needs separate review before any product change.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| --- | --- | --- | --- |
| — | — | — | Not started |
| 2026-11-20T18:09:19Z | T1 | Codex (GPT-6) | Extended the runner, cases, parser, comparison tests, Python reference, CI and internal testing docs. bun test scripts/sklearn-reference: 9 pass, 0 fail. bun test: 557 pass, 0 fail. bun run typecheck, bun run build:zig-wasm, bun run build:svm-wasm, bun run build and bun run validate:model-specifications passed. Independent Python 3.12.14 / scikit-learn 1.9.1: bun run benchmark:sklearn passed 11/11, bun run benchmark:sklearn -- --model logistic-regression passed 1/1. Maximum logistic probability error 2.676e-9. Expanded script typecheck matches baseline (11 unrelated validator diagnostics). |
| 2026-11-20T18:09:33Z | Implement | Codex (GPT-6) | Marked implemented |
| 2026-11-20T18:11:18Z | Review | Codex (GPT-6) | Independently audited T1 (081aecc) against the catalogue, worker fit and hydrated inference, option mappings and documented outputs. With scikit-learn 1.9.1, `bun run benchmark:sklearn` passed 11/11 cases and 32/32 classifier predictions. All six probability matrices passed, with a largest absolute error of 2.6761e-9. Filtered runs for logistic-regression and linear-regression passed 1/1 and 3/3 respectively. `bun test scripts/sklearn-reference` passed 9/9, including reordered axes, invalid data and catalogue drift. `bun test` passed 557/557 across 59 files. `bun run typecheck`, `bun run build` (both WASM builds and package checks), catalogue validation and the approval, task and plan checks passed. Formatted the classifier guide table and clarified the CI Zig pin. Source, public contracts, user guides, UI and native code are outside this test-only change. The hosted CI run awaits integration. |
| 2026-11-20T18:11:57Z | Review | Codex (GPT-6) | Closed: Verified eight classifier and three OLS cases against scikit-learn 1.9.1, all six probability matrices, filtered runs, 557 tests, typecheck and the full package build. |

## Plan review history

| Reviewed (UTC) | Agent (model) | Decision | Findings |
| --- | --- | --- | --- |
| 2026-11-20T18:03:01Z | Codex (GPT-6) | approved | Scout verified all eight catalogue IDs, classifier options, original-label predictions, probability axes, worker fixture and CI pin. T1 covers catalogue drift, malformed responses, class order and OLS regressions. Build both WASM assets before Bun tests on a clean checkout. The primary session will run the documented aggregate and single-model acceptance checks. No blockers. |

## Change log

| When (UTC) | Change | Reason |
| --- | --- | --- |
| 2026-11-20T18:00:35Z | Initial draft | Expand differential testing to every implemented classification model. |
