# Classifier differential tests for duplicate votes, multiclass probabilities and margins

**Status:** archived | **Updated:** 2026-11-20T18:44:33Z
**Authors:** Codex (GPT-6) | **Created:** 2026-11-20T18:34:03Z
**Verified by:** Codex (GPT-6) | **Verified:** 2026-11-20T18:36:41Z | **Verification:** approved
**Verified hash:** sha256:87b1cc6eb5d522a99768ce87bcda728f0c555b046f5ca179acbf1eef2070f40f
**Implementation verified by:** Codex (GPT-6) | **Implementation verified:** 2026-11-20T18:44:33Z

## Goal

**Current behaviour:** The pinned reference suite passes 11 cases. KNN uses uniform votes without ties, logistic regression compares two probability columns, and linear SVC checks labels only.

**Target behaviour:** Add four cases across these three classifiers. Expose differences in duplicate weighting, multiclass head probabilities and signed nonlinear decision scores through the optional aggregate and per-model commands.

**Why:** A wrong vote rule, class-column permutation or distorted margin can pass the existing fixtures.

## Scope

**In scope**

- Add two duplicate-vote fixtures sharing data, one multiclass logistic fixture and one binary RBF SVC fixture, with corresponding reference, comparison and reporting support.

**Out of scope**

- Multilabel fits, calibrated SVC, new estimators or options, native or production code changes.

**Constraints and invariants**

- Keep the 11 existing comparisons, the public worker fit, scikit-learn 1.9.1 and Python-free ordinary unit tests. Use fixed synthetic data. No public API, user guide, UI or browser deployment changes.

## Required reading

- `specification/internals/testing/differential-testing.md` and `specification/internals/testing/unit-tests.md` for existing comparison policy.
- `specification/public-api/hyperparameters.md` sections on the three classifiers, `specification/public-api/current-limitations.md` on raw OvR outputs and `specification/internals/svm.md` on binary margin orientation.

## Codebase context

- `scripts/sklearn-reference/classifier-cases.ts` holds typed options and common input data. `scripts/benchmark-sklearn.ts` fits the public worker client and drains its event stream.
- `test/datasets/training-data.ts` derives sorted labels for its categorical helper. An explicit worker axis requires encoding target indices against that same axis before submission.
- `src/models/linear/logistic-regression.ts` exposes raw independent head sigmoids. `src/models/support-vector-machines/support-vector-classifier.ts` exposes the binary decision tensor and native class ordering. No estimator internals need edits.
- `scripts/sklearn-reference/reference.py` computes reference results, `compare.ts` in the same directory checks case identities and aligns probability columns. Each case must exercise at least two reference labels.
- Web guidance, visual references and domain skills are inapplicable to this test-tooling change.

## Technical decisions

| Decision | Chosen approach and rationale | Trade-off |
| --- | --- | --- |
| KNN | Set k=5 with three coincident rows labelled A,A,B and two nearer nonzero-distance B neighbours. Use exactly these five nearest at the coincident query. Supply other holdouts and training rows so both weighting modes also predict the other class. | Two fits isolate the effect of the weights setting. |
| Logistic | Match unpenalised binary L-BFGS heads with intercept on imbalanced overlapping three-class data. Fit sklearn OneVsRestClassifier(LogisticRegression) and obtain each positive probability from its binary estimator in wrapper class order. Compare wrapper-predicted labels and the full matrix against the raw web-ml probabilities after alignment by original label. | The multiclass wrapper normalises its own probability matrix. Extracting the heads matches the model's documented semantics. |
| SVC | Fit a binary RBF model with explicit numeric gamma, C, strict matching solver tolerance and calibration disabled. On fixed nonlinear data probe both signs, including points on either side near the decision boundary. Convert native positive votes for web-ml classes_[0] and sklearn positives for classes_[1] to a single case-declared label using each fitted axis. | Source margin arrays have different shapes and sign conventions. Preserve magnitude. |

### Interfaces and behaviour

Opt cases into non-default behaviour explicitly. Preserve existing defaults. Multiclass must exercise all three predicted classes, distinguish raw and row-normalised probabilities on at least one probe, and use an explicit worker label order different from sklearn's. Encode inputs in that order. KNN must compare both complete class columns at the duplicate and across other holdouts. For SVC, validate two classes, named label membership, raw worker shape [rows,1], finite signed reference vector of length rows, and an explicit nonzero numeric tolerance. Missing requested margins and count/shape failures fail the case. Include margins in the per-case report and aggregate verdict. Start with existing KNN tolerance 1e-9 and logistic 1e-5; for SVC use solver tol 1e-8 and comparison atol/rtol 1e-5, recording measured differences before adjusting any bound.

## Specification changes

- [x] `specification/internals/testing/differential-testing.md` describes the four cases and actual equivalences, outputs and tolerances.
- [x] `specification/internals/testing/unit-tests.md` records added helper coverage and `specification/README.md` indexes the plan.

## Implementation tasks

### T1 — Compare duplicate votes, OvR head probabilities and signed RBF margins

- **Depends on:** None
- **Risk:** needs care — preserve class identity throughout encoding and output comparison.
- **Likely files:** `scripts/benchmark-sklearn.ts`, `scripts/sklearn-reference/`, `specification/internals/testing/differential-testing.md`, `specification/internals/testing/unit-tests.md`, `specification/README.md`
- **Must not touch:** `src/`, `test/`, `specification/public-api/`
- **Implementation:** Extend the existing benchmark along the decisions above. Keep reference values independently computed by sklearn. Add focused checks for comparison failures and fixture discrimination. Include a reproducible verification record.
- **Acceptance criteria:**
    - [x] At the exact duplicate, uniform voting yields B with 3/5 and distance weighting A with 2/3. Each worker agrees with its independently fitted reference across both label and probability columns.
    - [x] All three reordered logistic head columns and exact labels agree with sklearn. The fixture exposes a swapped column or row normalisation.
    - [x] Signed SVC margins and labels agree on held-out probes on both sides. A sign reversal, missing margins or malformed output shape cannot pass.
    - [x] The three filtered commands pass 3 KNN, 2 logistic and 2 SVC cases. The aggregate command passes 15 cases. The existing classifier CI job runs these automatically.
- **Verification:** `bun test scripts/sklearn-reference`, `bun run typecheck`, `bun test`. The coordinating session runs the specification's optional `bun run benchmark:sklearn` command in aggregate and with each selected model, and checks script TypeScript diagnostics against baseline.
- **Progress:** [x] Completed (2026-11-20T18:41:16Z)

## Verification and definition of done

- [x] Acceptance checks pass with the pinned reference and existing worker builds.
- [x] Updated specifications match the verified cases and no unintended paths changed.
- [x] Relevant Bun tests and type checks pass with no new diagnostics.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** Optimiser stopping and LIBSVM versions can introduce small numerical differences. Record maximum observed per-case errors.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| --- | --- | --- | --- |
| — | — | — | Not started |
| 2026-11-20T18:41:16Z | T1 | Codex (GPT-6) | Updated scripts/benchmark-sklearn.ts, scripts/sklearn-reference and the testing specifications/index. bun test scripts/sklearn-reference: 13 passed, 0 failed. bun test: 561 passed, 0 failed. bun run typecheck passed, script diagnostics matched baseline. Python 3.12 with scikit-learn 1.9.1: bun run benchmark:sklearn passed 15/15. -- --model k-neighbors-classifier, logistic-regression and support-vector-classifier passed 3/3, 2/2 and 2/2 respectively. New maximum absolute errors: KNN uniform 0, distance 1.39e-16, OvR 2.87e-9, RBF margins 2.23e-16 (upper bounds). Substituted KNN votes, swapped or normalised OvR columns and reversed SVC margins each failed the live reference comparison as expected. |
| 2026-11-20T18:41:46Z | Implement | Codex (GPT-6) | Marked implemented |
| 2026-11-20T18:43:55Z | Review | Codex (GPT-6) | Independently audited `a970d11` and `e5a092a` against the approved scope, cases and testing specifications. With scikit-learn 1.9.1, `bun run benchmark:sklearn` passed 15/15. KNN, logistic and SVC model filters passed 3/3, 2/2 and 2/2. The duplicate query selected B (3/5) or A (2/3) as specified. All 15 raw OvR probabilities and four signed RBF margins agreed. The two boundary scores were −0.07094 and +0.05328 towards outer. All four deliberately perturbed references exited 1. `bun test scripts/sklearn-reference` passed 13/13, `bun test` passed 561/561, `bun run typecheck` passed, and `bun run typecheck -p tsconfig.scripts.json` reproduced the 11 pre-existing catalogue-validator diagnostics byte for byte. The approved fingerprint, task completion, plan structure and TypeScript formatting checks passed. The existing CI job invokes the aggregate command. |
| 2026-11-20T18:44:33Z | Review | Codex (GPT-6) | Closed: Independently verified all four edge cases with scikit-learn 1.9.1. Aggregate 15/15, filters 3/3, 2/2 and 2/2, and four perturbed references rejected. Full suite 561/561 and typecheck passed. Script diagnostics match baseline. |

## Plan review history

| Reviewed (UTC) | Agent (model) | Decision | Findings |
| --- | --- | --- | --- |
| 2026-11-20T18:36:41Z | Codex (GPT-6) | approved | Verified KNN duplicate votes, worker class-axis encoding, unnormalised logistic heads and native binary margin orientation against implementation and pinned sklearn 1.9.1. Existing aggregate CI and model filters cover the four cases. No blockers. |

## Change log

| When (UTC) | Change | Reason |
| --- | --- | --- |
| 2026-11-20T18:34:03Z | Initial draft | User requested three additional classifier comparisons against scikit-learn. |
