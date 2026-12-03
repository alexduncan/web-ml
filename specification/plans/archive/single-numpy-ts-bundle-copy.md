# One `numpy-ts` copy per browser bundle: unified imports and a built-bundle prediction check

**Status:** archived | **Updated:** 2026-12-03T19:53:02Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-12-03T18:14:34Z
**Verified by:** Claude Code (claude-opus-5-5) | **Verified:** 2026-12-03T18:31:29Z | **Verification:** approved
**Verified hash:** sha256:3ed7d3ff620106af4f459b9a1d3b9fea8e8e54edd997276f30a14c01c635bd68
**Implementation verified by:** Claude Code (claude-opus-5-5) | **Implementation verified:** 2026-12-03T19:53:02Z

**History:** [history/single-numpy-ts-bundle-copy.md](history/single-numpy-ts-bundle-copy.md)

## Goal

**Current behaviour:** Six source files import the root `numpy-ts` specifier, and every other
`numpy-ts` import in `src/` uses `numpy-ts/core`. The root export of `numpy-ts@1.8.0` has a `browser`
condition (`node_modules/numpy-ts/package.json` `exports["."].browser` →
`dist/numpy-ts.browser.js`), a prebuilt, self-contained copy with its own `NDArray` classes. The
`./core` export resolves to `dist/esm/core.js`. `scripts/build-browser.ts` builds with
`target: 'browser'`, so the built `dist/index.js`, `dist/training-orchestrator.js` and
`dist/training-orchestrator-dedicated.js` each contain two `numpy-ts` copies. numpy-ts 1.8.0 rejects
an array made by the other copy with `TypeError: Expected an NDArray, got <class>. Wrap plain arrays
and scalars with np.array(...)`; 1.7.0 had no such check, which hid the duplicate. Under `bun test`
the root export resolves to `dist/esm/index.js`, which shares classes with `core`, so the source
suite passes. The result is that `predict` throws from the built package for `DecisionTreeClassifier`,
`DecisionTreeRegressor`, `MLPClassifier` and `MLPRegressor`, as does the public `evaluateRegression`.
Holdout and cross-validation evaluation for these models fails in the orchestrator bundles, and so
does every tree/MLP case of the scikit-learn differential fixtures when run in a browser.

**Target behaviour:** Every built JavaScript artifact under `dist/` contains at most one `numpy-ts`
copy. Prediction from the built package matches prediction from source for those four estimators,
and so does `evaluateRegression`. The build fails if a second copy returns, and also if a
bundled-package prediction diverges from source.

**Why:** The published 0.3.0 build cannot predict with four estimators or evaluate regression in any
browser. A source-only test suite cannot detect this, so the regression check must run against the
built bundle.

## Scope

**In scope**

- Replace the six root `numpy-ts` imports in `src/` with `numpy-ts/core` imports of the same
  functions.
- Add a build-time verifier that counts `numpy-ts` copies in every `dist/*.js` artifact. It also
  restores fitted estimators from their JSON state through `dist/index.js`, then compares their
  predictions and `evaluateRegression` with source.
- Wire the verifier into `build:js`, unit-test its detector and document the import rule.

**Out of scope**

- Changing the `numpy-ts` version, the `Bun.build` resolution conditions or the bundle entrypoints.
- Running a real browser inside `bun run verify`. Chromium is an optional prerequisite (Layer D)
  and cannot launch inside the agent sandbox.
- `artifacts/dissertation/figure-6-2/`, a recorded measurement of the defective build.
- Bumping the package version or cutting a release (maintainer decision).

**Constraints and invariants**

- Numerical results, option handling, JSON state formats and public declarations are unchanged:
  the `core` functions are the same implementations the root re-exports.
- Do not add `any`, `@ts-ignore` or new `as unknown as` casts. Use the existing `NDArrayCore` type
  for values that were typed by root `NDArray`.
- No Node-specific runtime code in `src/`. The verifier is a build script under `scripts/`.

## Required reading

- `specification/internals/numerical-computing-core.md` §Design rules — where the import rule goes.
- `specification/internals/worker-training.md` §Worker profiles and artifact packaging — bundle
  invariants that the verifier complements.
- `scripts/verify-worker-bundles.ts` — style and failure-message conventions of build verifiers.
- `node_modules/numpy-ts/package.json` `exports` — the `browser` condition on `"."`.

## Codebase context

- **Relevant specifications:** `specification/internals/numerical-computing-core.md` (design rules for
  the `numpy-ts` provider; no import rule today); `specification/internals/testing/unit-tests.md`
  (script verifier inventory near the "Public package verifier" entry). No current specification
  states the import-specifier rule or forbids duplicate bundling.
- **Relevant implementation (root `numpy-ts` imports; none in `index.ts`, `test/` or `scripts/`):**
  - `src/metrics/regression-report.ts:1` — `array` (L107–108).
  - `src/models/neural-networks/_base.ts:1` — `array` (L382, 406, 528, 726, 730).
  - `src/models/neural-networks/mlp-classifier.ts:8` — `array` (L205, 208 in `fromJSON`; L306, 317).
  - `src/models/neural-networks/mlp-regressor.ts:8` — `array` (L124, 127 in `fromJSON`; L174, 176).
  - `src/models/trees/decision-tree-classifier.ts:1` — `import * as np`: `array`, `ones`, `zeros`,
    `sum`, `copyto`, `where`, `less_equal`, `logical_and`, `logical_not`, `expand_dims`, `compress`,
    `divide`, `greater`, `log2`, `negative`, `multiply`, `square`.
  - `src/models/trees/decision-tree-regressor.ts:1` — `import * as np`: `ones`, `zeros`, `sum`,
    `copyto`, `where`, `array`, `less_equal`, `logical_and`, `logical_not`, `compress`, `mean`, `min`,
    `max`.
  - All 20 distinct names are exported by `node_modules/numpy-ts/dist/types/core/index.d.ts`. Root
    `array` returns `NDArray<D>`; core `array` returns `NDArrayCore`.
- **Restoring without a worker:** each of the four estimators has `static fromJSON(state)` and
  `toJSON()`, plus a synchronous `@internal` `fitInternal(X, y, options?)`
  (`decision-tree-classifier.ts:498`, `decision-tree-regressor.ts:229`, `mlp-classifier.ts:97`,
  `mlp-regressor.ts:65`). All four are exported from `index.ts`, and `evaluateRegression` is
  exported through `src/metrics/index.ts:6`.
- **Reproduction (2026-12-03, numpy-ts 1.8.0, `bun run scripts/build-browser.ts`):** a Bun script
  fitted each estimator from `index.ts` with `fitInternal`, round-tripped `toJSON()` through
  `JSON.stringify`, then called `fromJSON` and `predict` from `dist/index.js`. All four threw
  `Expected an NDArray, got S3` (trees) or `got A` (MLPs). `dist/index.js` `evaluateRegression({ yTrue,
  yPred, sampleCount: 4, outputCount: 1 })` threw `got A`. The message text `Wrap plain arrays and
  scalars` occurs twice in `dist/index.js` and both orchestrator bundles, and once in each compute
  worker bundle. `// node_modules/numpy-ts/dist/numpy-ts.browser.js` occurs only in those three.
- **Existing checks:** `scripts/verify-worker-bundles.ts` (run by `build:js`) checks substrings per
  worker bundle and does not count `numpy-ts` copies. `scripts/verify-public-package.ts` imports
  `dist/index.js` in Bun but only checks exports. `scripts/package-release.ts` `findBundledPackages`
  collapses duplicates into a set. No test launches a real Chromium.
- **Tests and commands:** `bun test src/models/trees`, `bun test src/models/neural-networks`,
  `bun test src/metrics/regression-report.test.ts`, `bun run typecheck`, `bun run build`,
  `bun run verify`.
- **Web guidance:** None.
- **Visual reference:** None.
- **Domain skills:** None. No `.zig`, LIBSVM bridge, `*-wasm.ts` or WASM build script changes.
- **Assumptions requiring verification:** None.

## Technical decisions

| Decision          | Chosen approach and rationale                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     | Rejected alternative / trade-off                                                                                                                                                                                                                      |
| ----------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Single copy       | Import `numpy-ts` only through `numpy-ts/core` in `src/`, matching the large majority of existing imports. All needed names exist there, and `core` has no `browser` condition.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   | Resolving the root specifier to `dist/esm/index.js` via build conditions or an alias: fragile across Bun versions and still pulls the larger `full` surface. Pinning `numpy-ts@1.7.0`: hides the defect and keeps a second copy in every page bundle. |
| Static detector   | Count, per `dist/*.js` artifact, occurrences of the numpy-ts input-check message `Wrap plain arrays and scalars with np.array(` (at most 1) and of the marker `numpy-ts/dist/numpy-ts.browser.js` (must be 0). Require exactly one message occurrence in `dist/index.js`, so a future numpy-ts wording change fails loudly instead of passing vacuously. The message count is authoritative. The marker is a bundler path comment: it catches the browser copy under the current `minify: { syntax: true }` build, including when tree-shaking leaves only one message occurrence, but it would be vacuous under full minification.                                                                                                                                                                                                               | Counting `// node_modules/numpy-ts/` comments alone: comments vanish under full minification. Checking only `dist/index.js`: misses the orchestrator bundles that run holdout and cross-validation scoring.                                           |
| Functional check  | A Bun build script fits each estimator from source with `fitInternal` on a small fixed fixture, round-trips `toJSON()` through `JSON.stringify`/`JSON.parse`, then restores it with `fromJSON` from `dist/index.js` and runs `predict` (plus `predictProba` for both classifiers). It compares the results with the source model's, and also compares `evaluateRegression` from both entries. It runs in Bun because the duplicate is baked into the bundle and reproduces there without a browser.                                                                                                                                                                                                                                                                                                                                               | A Playwright test inside `bun run verify`: Chromium is optional and cannot launch in the agent sandbox. The real-browser confirmation stays a manual step (see Risks).                                                                                |
| Placement         | New `scripts/verify-bundled-numpy-ts.ts`, run by `build:js` after `scripts/verify-worker-bundles.ts`. It exports its detector and comparator. All `dist/` reads and imports happen only under `import.meta.main`, so `bun test` passes without a build.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Folding it into `verify-worker-bundles.ts`: that script is about worker profile contents, has no `import.meta.main` guard, and its name would mislead.                                                                                                |
| Negative evidence | `bun test scripts/verify-bundled-numpy-ts.test.ts` proves that the checks catch the defect without a defective `dist/`. (1) It runs `Bun.build` with `target: 'browser'` on two temporary entries: one imports `array` from `numpy-ts` and `zeros`, `less_equal` from `numpy-ts/core` and calls `less_equal(zeros([1]), 0)` and `array([1])`; the other imports all three from `numpy-ts/core`. The detector flags the first and passes the second. `less_equal` is needed because tree-shaking drops core's input check when only creation functions are used. A planning probe on 2026-12-03 gave 2 message occurrences plus the marker for the mixed entry, and 1 occurrence with no marker for the core-only entry. (2) The comparator gets fake bundled entries whose restored `predict` throws or returns shifted values, and reports both. | Reverting T1 in the working tree or running the script against a base-commit build: not a registered verification command and not reproducible by the implementer.                                                                                    |

### Interfaces and behaviour

- `scripts/verify-bundled-numpy-ts.ts` exports
  `findNumpyTsDuplication(artifacts: ReadonlyArray<{ readonly path: string; readonly contents: string }>): string[]`.
  It returns one human-readable problem per violation (empty means pass). The rules:
  1. any artifact with more than one occurrence of the message marker — problem names the path and count;
  2. any artifact containing the browser-copy marker — problem names the path;
  3. no artifact whose `path` ends with `dist/index.js` and has exactly one message occurrence. When
     `dist/index.js` is present but has zero occurrences, the problem says that the marker was not
     found and the verifier needs updating for the installed numpy-ts.
- `scripts/verify-bundled-numpy-ts.ts` also exports
  `compareBundledPredictions(source: BundleEntry, bundled: BundleEntry): string[]`. Here
  `BundleEntry` is a structural type declared in the script, listing only the members it uses:
  the four estimator classes (`fitInternal` is needed on `source` only) and `evaluateRegression`.
  The comparator fits each estimator on `source` with `fitInternal` on a fixed fixture and
  round-trips `toJSON()` through `JSON.stringify`/`JSON.parse`. It restores the model with
  `bundled.<Estimator>.fromJSON`, then compares `predict` (and `predictProba` for both
  classifiers) with the source model's output. It also compares `evaluateRegression` on a fixed
  input. It returns one problem per estimator and method that throws or diverges, naming both and
  including any thrown message; an empty array means pass. Do not use `any`. Where the source
  types make the structural type awkward, type the fakes in the test as `BundleEntry` instead.
- When run as the main module (`import.meta.main`), and only then, the script reads every
  `dist/*.js` file (not subdirectories) and applies the detector. It then imports `../index` and
  `../dist/index.js` (a relative dynamic import like `scripts/verify-public-package.ts` L354) and
  runs the comparator. It throws an `Error` listing every problem from both, or logs one
  `console.info` success line.
- Functional fixture: a deterministic 3-class dataset of at least 12 rows and 2 features for both
  classifiers and a continuous target for both regressors. Use `randomState` where the estimator
  accepts it (the MLPs; the trees have none) and a small iteration budget for the MLPs.
  Comparison: predicted labels exactly equal, and numeric outputs within absolute `1e-12`.
- Temporary builds in the test: create the directory with `mkdtemp` under the repository's
  git-ignored `node_modules/.cache/`, so package resolution walks up to the repository's
  `node_modules/numpy-ts`. Build in memory (no `outdir`), read the entry output's text, and
  remove the directory in `finally`/`afterAll`.

## Specification changes

- [x] `specification/internals/numerical-computing-core.md` §Design rules — Source code imports
      `numpy-ts` only through `numpy-ts/core`. The root specifier's `browser` export condition
      resolves to a separate prebuilt copy, so mixing specifiers bundles two copies whose arrays
      reject each other. Each built `dist/*.js` artifact contains at most one copy, and the
      built package's predictions match source. `scripts/verify-bundled-numpy-ts.ts` enforces both
      during `build:js`.
- [x] `specification/internals/testing/unit-tests.md` — script-verifier inventory lists the bundled
      `numpy-ts` verifier and its detector test.

## Implementation tasks

### T1 — Import `numpy-ts` only through `numpy-ts/core`

- **Depends on:** None
- **Risk:** needs care — root `array` returns `NDArray` and core returns `NDArrayCore`, so field and
  local types may need narrowing to `NDArrayCore` without changing behaviour.
- **Likely files:** `src/metrics/regression-report.ts`, `src/models/neural-networks/_base.ts`, `src/models/neural-networks/mlp-classifier.ts`, `src/models/neural-networks/mlp-regressor.ts`, `src/models/trees/decision-tree-classifier.ts`, `src/models/trees/decision-tree-regressor.ts`
- **Must not touch:** `node_modules/`, `package.json`, `bun.lock`, `scripts/build-browser.ts`, `artifacts/dissertation/figure-6-2/` — the fix is in the import specifiers only.
- **Implementation:** Change each root `numpy-ts` import to a `numpy-ts/core` import of the same
  names. In the two tree files, either keep a namespace import (`import * as np from 'numpy-ts/core'`)
  or use named imports, whichever keeps the diff smallest. Where a declaration or a cast referred to
  the root `NDArray` type, use `NDArrayCore` from `numpy-ts/core`. Do not change any numerical call,
  dtype, disposal or control flow. Preserve TSDoc.
- **Acceptance criteria:**
  - [x] No file under `src/` or `index.ts` imports the root `numpy-ts` specifier, by static,
        type-only or dynamic import. A search for `from 'numpy-ts'` and `import('numpy-ts')`
        returns nothing.
  - [x] Typecheck passes without new `any`, `@ts-ignore` or `as unknown as`.
  - [x] The existing tree, MLP and regression-metric tests pass unchanged.
- **Verification:** `bun run typecheck`; `bun test src/models/trees`;
  `bun test src/models/neural-networks`; `bun test src/metrics/regression-report.test.ts`
- **Progress:** [x] Completed (2026-12-03T18:37:56Z)

### T2 — Built-bundle verifier for one `numpy-ts` copy and source-equal prediction

- **Depends on:** T1
- **Risk:** needs care — the check must fail on the defective build and must not depend on a browser.
- **Likely files:** `scripts/verify-bundled-numpy-ts.ts`, `scripts/verify-bundled-numpy-ts.test.ts`, `package.json` — the `build:js` script string only
- **Must not touch:** `scripts/verify-worker-bundles.ts`, `scripts/build-browser.ts`, `src/`, `artifacts/dissertation/figure-6-2/`
- **Implementation:** Write the script as specified under _Interfaces and behaviour_. Insert
  `bun run scripts/verify-bundled-numpy-ts.ts` into `build:js` immediately after
  `bun run scripts/verify-worker-bundles.ts`, joined with `&&`. Convert outputs to plain numbers
  with the same accessor the estimators' existing tests use. The colocated test covers the detector
  (synthetic strings and the two temporary `Bun.build` entries) and the comparator (source entry as
  both arguments, plus fake bundled entries). It never reads `dist/`.
- **Acceptance criteria:**
  - [x] Detector, synthetic strings: one message occurrence in `dist/index.js` and in a worker
        artifact passes. Two occurrences in any artifact fail and name it. The browser-copy marker
        fails. Zero occurrences in `dist/index.js` fail with the "update the verifier" problem.
  - [x] Detector, temporary builds: the mixed-specifier entry is flagged by both the count and the
        marker rule; the core-only entry passes.
  - [x] Comparator: `compareBundledPredictions(source, source)` returns `[]` for the real source entry.
        A fake bundled entry whose restored `predict` throws produces a problem that names the
        estimator, the method and the thrown message. One whose `predict` returns values shifted by
        1 produces a divergence problem.
  - [x] `bun test scripts/verify-bundled-numpy-ts.test.ts` passes with no `dist/` directory present.
  - [x] `bun run build` runs the verifier and passes after T1, and the success line is printed. Each
        `dist/*.js` artifact contains at most one message occurrence and no browser-copy marker.
        Record the `dist/index.js` size before (4,364,903 bytes at plan time) and after in the evidence.
- **Verification:** `bun test scripts/verify-bundled-numpy-ts.test.ts`; `bun run build`
- **Progress:** [x] Completed (2026-12-03T18:44:14Z)

### T3 — Document the import rule and the verifier

- **Depends on:** T2
- **Risk:** routine
- **Likely files:** `specification/internals/numerical-computing-core.md`, `specification/internals/testing/unit-tests.md`, `CONTRIBUTING.md` — `build:js` row and build paragraph only
- **Must not touch:** `specification/public-api/`, `user-guide/` — no public contract changes
- **Implementation:** Make the two specification changes listed above. In `CONTRIBUTING.md`, extend
  the `bun run build:js` table row and the build paragraph so they mention that the build checks for a
  single bundled `numpy-ts` copy and compares the built package's predictions with source.
- **Acceptance criteria:**
  - [x] Both _Specification changes_ items are present and ticked.
  - [x] Markdown link checks pass.
- **Verification:** `bun test scripts/check-markdown-links.test.ts`; `bun run verify`
- **Progress:** [x] Completed (2026-12-03T18:48:27Z)

## Verification and definition of done

- [x] All task acceptance criteria met.
- [x] Relevant verification commands from `AGENTS.md` pass with no new failures (`bun run verify`).
- [x] Type-check, lint, and build checks pass; the staged-file hook and landing gate enforce formatting.
- [x] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable.
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** The real-browser confirmation (DecisionTree and MLP `predict`, holdout and
  cross-validation, and the differential fixtures in Chromium from `dist/`) needs Chromium outside the
  agent sandbox. The maintainer runs it after implementation with the browser evaluation harness
  (`bun run evaluation:browser`, or the Figure 6.2 harness on its own branch) and records the result
  in the history log. Owner: maintainer.
- **Non-blocking:** The message-text marker depends on numpy-ts internals. The "exactly one in
  `dist/index.js`" rule turns a wording change into a build failure that names the verifier.
- **Non-blocking:** The 0.3.0 tarball is defective for these paths. Whether to publish a patch
  release is a maintainer decision outside this plan.

## Escalations

None.

## Review fixes

None.
