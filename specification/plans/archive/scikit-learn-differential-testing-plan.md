# Scikit-learn Differential Testing Plan

**Status:** archived | **Updated:** 2026-11-19T10:38:02Z

**Target documentation:**
[`specification/internals/testing/unit-tests.md`](../../internals/testing/unit-tests.md) and
[`specification/internals/testing/differential-testing.md`](../../internals/testing/differential-testing.md).

## Summary

Create a developer-only differential benchmark that compares web-ml's fitted
model outputs with scikit-learn on identical, deterministic inputs. Run
comparisons through Bun and web-ml's existing worker test harness. Python remains
an optional development and CI dependency; it does not enter the browser package
or the standard `bun run test` path.

Split the testing documentation into a Bun unit-test inventory and a
scikit-learn differential-testing guide. Defer Playwright end-to-end
documentation and tests until that work begins.

## Implementation

- Move and expand the current coverage inventory into
  `specification/internals/testing/unit-tests.md`, preserving its assertions, known gaps,
  Bun harness description, and audit notes.
- Add `specification/internals/testing/differential-testing.md` for the reference process,
  supported comparisons, versions, tolerances, failure behavior, and run
  instructions. Update the specification index, `CONTRIBUTING.md`, and
  `AGENTS.md`; link the method from numerical-computing verification guidance.
- Add `bun run benchmark:sklearn -- --model <model-id>`. The Bun runner invokes
  a Python helper with `Bun.spawn`, passes cases as JSON, receives reference
  results as JSON, fits web-ml through the real worker harness, and compares the
  hydrated estimator outputs.
- Keep Python code and pinned requirements under
  `scripts/sklearn-reference/`. Pin scikit-learn to `1.9.1`, record the
  installed version in successful reports, and fail clearly on a mismatch.
  Keep transient reference data in a temporary location; do not commit generated
  outputs.
- The first milestone covers `LinearRegression` OLS. Compare coefficients,
  intercept, predictions, and residuals for well-conditioned full-rank cases.
  For a rank-deficient case, compare predictions and residuals without requiring
  identical coefficients. Fit through the production worker/WASM path.
- Add a separate GitHub Actions workflow for pull requests and pushes to `main`.
  Use Python 3.12 and the pinned scikit-learn environment, install Bun
  dependencies from the lockfile, install pinned Zig, build the required WASM
  artifact, and run the benchmark.
- Use case-specific absolute and relative tolerances, report maximum error and
  threshold ratio, align estimator semantics explicitly, and document
  exclusions. Treat scikit-learn as an independent reference, not as authority
  over web-ml specifications. The benchmark measures numerical fidelity, not
  runtime speed.

## Test and acceptance plan

- The regular `bun run test` path passes without Python or scikit-learn.
- `bun run benchmark:sklearn -- --model linear-regression` runs the Python
  reference and worker-backed web-ml fit, prints version/configuration and
  numerical deltas, and exits nonzero when a tolerance is exceeded.
- Repeated runs on the same deterministic inputs produce the same numerical
  report. Missing Python, missing scikit-learn, version mismatch, malformed
  output, and numerical mismatch have distinct helpful failures.
- Tolerance comparisons are scale-aware and case-specific. Rank-deficient OLS
  compares invariant predictions and residuals, not unique coefficients.
- CI gates only implemented cases and expands as each model's parity cases are
  added.
- Documentation links and index coverage are checked after moving the existing
  unit-test inventory.
- No public API or user-guide changes are required. Python stays optional and
  Playwright remains deferred.

## Rollout

1. LinearRegression OLS.
2. Deterministic statistical and geometric models.
3. Optimization- or initialization-sensitive models.
4. Expand toward every currently implemented model ID; future proposals are out
   of scope until implemented.
