# Preserve label identity in KNeighborsClassifier votes

**Status:** archived | **Updated:** 2026-11-20T17:56:13Z
**Authors:** Codex (gpt-6.2-sol) | **Created:** 2026-11-20T17:41:18Z
**Verified by:** Codex (gpt-6-astra) | **Verified:** 2026-11-20T17:45:44Z | **Verification:** approved
**Verified hash:** sha256:5656cbb7b7ae904591f150f98c511459e09175295af101b760e063c49fc97e29
**Implementation verified by:** Codex (gpt-6.2-sol) | **Implementation verified:** 2026-11-20T17:56:13Z

## Goal

**Current behaviour:** `KNeighborsClassifier.predict()` and `predictProba()` tally votes in an object keyed by `String(label)`. With `nNeighbors: 1`, rows `[[0], [1]]` and labels `[1, "1"]`, a query at `[[1]]` returns numeric `1` and `[1, 1]` in both weighting modes. Labels such as `"constructor"` also collide with inherited properties and can produce `NaN`. [Current limitations](../../public-api/current-limitations.md#classification-fixes-in-recommended-order).

**Target behaviour:** Count votes for distinct strings, finite numbers and booleans by their original label identity. For the example above, return the string `"1"` and probabilities `[0, 1]` on the fitted class axis.

**Why:** Callers can use every supported label in synchronous predictions, probability reports and threshold-based prediction. An exact match gives its vote to its own class.

## Scope

**In scope**

- Share typed vote accumulation between the classifier's two prediction methods. Exercise both weighting modes through public worker training and through restored fitted state.
- Document how votes, ties and probability columns correspond to the fitted labels.

**Out of scope**

- Neighbour search, distance calculations, indexing, changes to the regressor and numerical hardening for extreme distances.
- Public type or option changes, a fitted-state version change, and changes to threshold selection or evaluation.

**Constraints and invariants**

- Training remains worker-backed and uses zero-based target codes with typed `classLabels`. Inference stays synchronous and returns the existing `ClassificationLabel[]` and `NumericTensor` results.
- Keep the fitted class axis, neighbour order, tie rules, weight formulas, probability fallback and binary threshold semantics. Existing valid fitted states remain readable as stored.

## Required reading

- [Vision](../../VISION.md) § Architectural principles and [Architecture](../../ARCHITECTURE.md) § Public API and page-side client.
- [Hyperparameters](../../public-api/hyperparameters.md) § KNeighborsClassifier, [Metrics](../../public-api/metrics.md) § classifier probability sources and [Current limitations](../../public-api/current-limitations.md) § Classification fixes in recommended order.
- [Unit tests](../../internals/testing/unit-tests.md) § All Classification Models and § Estimators and dimensionality reduction, and the [classifier guide](../../../user-guide/models/k-neighbors-classifier.md) § Hyperparameters.

## Codebase context

- **Relevant specifications:** `specification/public-api/hyperparameters.md:304–322` defines weight modes and the exact-match rule. The [live training diagnostics draft, T8](live-training-diagnostics.md#t8--knn-kd_treeball_tree-integration-and-live-index-metrics) covers neighbour selection and optional index state. Both changes can use the same voting code.
- **Relevant implementation:** `src/types.ts:71` defines `ClassificationLabel`. `src/training/training-engine.ts:2947–2956` decodes the targets and stores the original labels and fitted class axis. `src/training/hydrate.ts:121–122` loads that state through `KNeighborsClassifier.fromJSON()`.
- **Relevant implementation:** `src/models/distance-based/k-neighbors-classifier.ts:184–321` contains neighbour selection and the two voting loops. Lines 361–389 export and restore fitted state and threshold fields. `src/core/classification-threshold.ts:37–58,94–140` contains the shared cutoff logic and saved fields.
- **Tests and commands:** `bun test src/models/distance-based/k-neighbors-classifier.test.ts` covers existing uniform predictions, normalized rows, exact distance matches, invalid inputs and an in-memory state round trip. The audit's baseline passed all nine tests in that file and reproduced typed-label collisions through the standard Bun worker harness.
- **Web guidance:** None. The change is internal to numerical inference.
- **Visual reference:** None.
- **Domain skills:** None. The TypeScript classifier owns the affected path.
- **Assumptions requiring verification:** None.

## Technical decisions

| Decision | Chosen approach and rationale | Rejected alternative / trade-off |
| -------- | ---------------------------- | -------------------------------- |
| Vote storage | Use a private per-query `Map<ClassificationLabel, number>` in one shared accumulator. The keys preserve primitive type and value. | A null-prototype object handles inherited keys but still conflates numeric, boolean and string values with the same spelling. |
| Class axis | Use the existing fitted `classes_` order for both output columns and default prediction tie-breaking. | Map iteration follows neighbour encounter order and would change which label wins a tie. |
| Persistence | Create the tally during inference from the stored `trainLabels`. | Persisting another label representation would add a migration and duplicate information in the snapshot. |

### Interfaces and behaviour

The shared private accumulator consumes the neighbour distances and indices for a query row, and returns the vote map and the total weight. Accumulate both in the same neighbour order as today. For uniform weighting, give each selected neighbour weight 1. For distance weighting, give each selected neighbour weight `1 / distance` when every distance is positive. If the selected neighbours include any zero-distance matches, give those matches weight 1 and all other neighbours weight 0.

For default `predict()`, select the first class in the fitted axis that has the largest raw vote weight. For `predictProba()`, emit one column per fitted class in axis order and divide its vote weight by the total when positive. Preserve the uniform row fallback when the total is zero. A stored binary cutoff uses the existing threshold helper and the corrected probability row. Keep the state fields `params`, `classes`, `trainPoints`, `trainLabels`, `nFeatures` and the optional cutoff fields as before.

## Specification changes

- [x] `specification/public-api/hyperparameters.md` § KNeighborsClassifier — Votes use original class labels as keys. Probability columns and default vote tie-breaking follow the fitted `classes_` order.
- [x] `specification/public-api/current-limitations.md` § Classification fixes in recommended order — Remove the resolved KNeighborsClassifier item and retain the order of the remaining fixes.
- [x] `specification/internals/testing/unit-tests.md` § All Classification Models and § Estimators and dimensionality reduction — Record typed-label worker coverage, weighting checks and the JSON text restore case.
- [x] `user-guide/models/k-neighbors-classifier.md` § Hyperparameters — Explain typed votes, exact matches for distance weighting and reading probability columns through `classes_`.

## Implementation tasks

### T1 — Count votes by label identity and verify the worker and restore paths

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `src/models/distance-based/k-neighbors-classifier.ts`, `src/models/distance-based/k-neighbors-classifier.test.ts`, `specification/public-api/hyperparameters.md`, `specification/public-api/current-limitations.md`, `specification/internals/testing/unit-tests.md`, `user-guide/models/k-neighbors-classifier.md`
- **Must not touch:** `src/training/`, `src/models/distance-based/k-neighbors-regressor.ts`, `src/models/distance-based/types.ts`, `specification/public-api/model-specifications/`, `specification/plans/live-training-diagnostics.md`
- **Implementation:** Replace the two object tallies with the shared private accumulator. Keep the public methods' selection, normalization and threshold paths. Run the new regression tests against the baseline to confirm that they expose the defect. Update the listed documentation in the same task commit.
- **Acceptance criteria:**
    - [x] Fit via `createTrainingClient().train()` with `nNeighbors: 1` in each weighting mode, one distinct finite row per label and `classLabels` containing `1`, `"1"`, `true`, `"true"`, `"constructor"` and `"__proto__"`. Predict each training row. Predictions match the typed labels, and each probability row has exactly one 1 in the matched class's `classes_` column and zeros elsewhere.
    - [x] Restore a pre-fix-format JSON snapshot with `classes: ["1", 1]`, `trainPoints: [[0], [3]]`, `trainLabels: [1, "1"]`, `nFeatures: 1` and `params` specifying two Manhattan neighbours. For query `[[1]]`, uniform weighting returns `"1"` and `[0.5, 0.5]` by axis-order tie-breaking. Distance weighting returns numeric `1` and approximately `[1/3, 2/3]` on the stored axis. Query `[[3]]` in distance mode returns `"1"` and `[1, 0]` because the exact match suppresses the other vote.
    - [x] Configure the distance-weighted snapshot with `decisionThreshold: 1 / 3` and `decisionThresholdPositiveLabel: "1"`. At `[[1]]`, `predict()` selects `"1"` at the cutoff even though the numeric class has the greater vote. Assert that a subsequent `JSON.stringify()`/parse/restore preserves the fitted axis, cutoff behaviour and probability row.
    - [x] Existing assertions for unfitted or wrong-width queries, supported metrics, duplicate exact matches and ordinary labels continue to pass. Documentation updates match the observed behaviour.
- **Verification:** `bun test src/models/distance-based/k-neighbors-classifier.test.ts` / `bun run typecheck` / `bun run test`
- **Progress:** [x] Completed (2026-11-20T17:51:48Z)

## Verification and definition of done

- [x] All task acceptance criteria met, with the defect reproduced before the fix.
- [x] Focused tests, strict typecheck and the full Bun suite pass. The full suite rebuilds the existing WASM artefacts.
- [x] Public signatures, tensor shape, worker path and fitted-state compatibility match the existing contracts.
- [x] Every specification and guide item above is updated.
- [x] No unintended changes outside the task's likely files. Record T1's commit ID and verification results in the log.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** The neighbour-index draft lists the same estimator file. When that plan is implemented, retain the shared vote accumulator for every search mode. The current fix requires no index changes.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| ---------- | ---- | ------------- | ----------------------------- |
| —          | —    | —             | Not started                   |
| 2026-11-20T17:51:48Z | T1 | Codex (gpt-6.1-terra) | Red baseline `bun test src/models/distance-based/k-neighbors-classifier.test.ts`: 9 passed, 3 failed as expected for typed and inherited label collisions and the restored vote row. After fix: 12 passed, 0 failed (1,165 assertions); `bun run typecheck` passed; `bun run test` rebuilt both WASM providers and passed 552 tests with 0 failures across 59 files. T1 scope check passed with six paths and zero warnings. Shared typed tally and regression tests in src/models/distance-based/k-neighbors-classifier.ts and k-neighbors-classifier.test.ts. Updated specification/public-api/hyperparameters.md, specification/public-api/current-limitations.md, specification/internals/testing/unit-tests.md and user-guide/models/k-neighbors-classifier.md. |
| 2026-11-20T17:52:23Z | Implement | Codex (gpt-6.2-sol) | Landed T1 as `5c62d726f2c9` on `plan/knn-classifier-vote-label-identity`. |
| 2026-11-20T17:52:42Z | Implement | Codex (gpt-6.2-sol) | Marked implemented |
| 2026-11-20T17:55:22Z | Review | Codex (gpt-6.2-sol) | Independently audited T1 `5c62d726f2c9` against every acceptance criterion and confirmed the six approved paths, fitted-state compatibility, unchanged public signatures and worker contract, and four specification and guide updates. The T1 log records the expected three baseline failures. On `7e560e7`, `bun test src/models/distance-based/k-neighbors-classifier.test.ts` passed 12 tests (1,165 assertions), `bun run typecheck` passed, and `bun run test` rebuilt both WASM backends and passed 552 tests across 59 files. Approval fingerprint, task completion and plan validation passed. Shortened and aligned the two updated test inventory rows so the six implementation paths pass Prettier. |
| 2026-11-20T17:56:13Z | Review | Codex (gpt-6.2-sol) | Closed: verified typed worker votes, legacy snapshot and cutoff behavior, strict TypeScript and all 552 tests after both WASM rebuilds |

## Plan review history

| Reviewed (UTC) | Agent (model) | Decision | Findings |
| -------------- | ------------- | -------- | -------- |
| 2026-11-20T17:45:44Z | Codex (gpt-6-astra) | approved | Independent fresh-session review with read-only codebase-scout verified typed-label worker decoding, fitted-axis tie order, uniform and reciprocal weights, exact-match suppression, reversed-axis restoration, 1/3 cutoff arithmetic and JSON preservation. T1 boundaries, specification and guide updates, and verification commands are complete; no blocking findings. UI, new worker schemas and catalogue option changes are not applicable. Residual risk: future neighbour-index work must retain shared voting. |

## Change log

| When (UTC)           | Change        | Reason                       |
| -------------------- | ------------- | ---------------------------- |
| 2026-11-20T17:41:18Z | Initial draft | Address the first classifier correctness issue in [Current limitations](../../public-api/current-limitations.md#classification-fixes-in-recommended-order). |
