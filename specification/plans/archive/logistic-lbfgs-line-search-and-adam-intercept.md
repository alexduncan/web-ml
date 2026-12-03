# LogisticRegression solver fixes: rounding-aware L-BFGS line search and Adam `fitIntercept: false`

**Status:** archived | **Updated:** 2026-12-03T12:59:37Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-12-03T11:43:13Z
**Verified by:** Claude Code (claude-opus-5-5) | **Verified:** 2026-12-03T12:31:05Z | **Verification:** approved
**Verified hash:** sha256:d53380910ecb5ac3a580c1553df401e0a12f9f7b6f36835e9304355eed3d2ed0
**Implementation verified by:** Claude Code (claude-opus-5-5) | **Implementation verified:** 2026-12-03T12:59:37Z

**History:** [history/logistic-lbfgs-line-search-and-adam-intercept.md](history/logistic-lbfgs-line-search-and-adam-intercept.md)

## Goal

**Current behaviour:** Two existing worker-solver defects in `LogisticRegression` were reproduced during the closure audit of the archived [multinomial plan](multinomial-logistic-regression.md), which had to leave one-vs-rest behaviour unchanged.

1. **L-BFGS line search fails near the optimum.** `logisticLbfgsStep` (`src/training/worker-compute.ts` L2085–2202) accepts a trial only when `candidateEvaluation.loss <= evaluated.loss + 1e-4 * rate * directionalDerivative` (L2145), halving `rate` up to 20 times (L2127–2152). Near the optimum the predicted decrease (`|directionalDerivative|` about `1e-16` to `1e-23`) is far below the rounding error of the Float64 loss (about `1e-16`). The exact test then fails at every rate, and `trainLogistic` throws `TrainingError('numerical-failure', 'L-BFGS line search failed to find an acceptable step within 20 evaluations.')` (`src/training/training-engine.ts` L4700–4704) before the `tol` stop test (L4844–4848) can run. The defect is not limited to `penalty: 'none'`. Reproduced at this commit with the existing 90-row, three-class fixture in `training-engine.test.ts` (seed `987654`): `solver: 'lbfgs'`, `penalty: 'none'`, `tol` `1e-9`, `1e-10` or `1e-12` throws for both `multiClass: 'ovr'` and `'multinomial'`, while `tol: 1e-8` converges in 24 iterations. A 300-row, three-class fixture (seed `31337`, spread `2.0`) also throws with `penalty: 'l2'` at `tol: 1e-9` for both strategies. A 400-row binary fixture (seed `777`, spread `2.5`) throws with `penalty: 'l2'` at `tol: 1e-12`.
2. **One-vs-rest, binary and multi-label Adam ignore `fitIntercept: false`.** `trainLogistic` zeroes the packed intercept gradients only when `multinomial && !fitIntercept` (`training-engine.ts` L4780–4783). For every other target mode the WASM `logistic-gradient` kernel returns the intercept gradient unconditionally, `packLogisticAdamPartial` (L4991–5013) copies it, and `adam-update` moves the intercept. The task also never sees `fitIntercept`. Reproduced at this commit: an Adam fit with `fitIntercept: false` returns exactly the same intercepts and coefficients as `fitIntercept: true`. Examples are about `[-0.188, -0.185, -0.189]` on the three-class fixture (`penalty: 'none'`, `maxIter: 200`, `tol: 0`), and `-0.0199` on a five-row binary dataset. SGD (`logistic_regression.zig` L96–101), L-BFGS (`if (task.fitIntercept)` gates in `worker-compute.ts`: `logisticObjectiveGradient` L2501–2504 for one-vs-rest and `softmaxObjectiveGradient` L2720 for multinomial), coordinate descent (`logisticCoordinateSweep` L2309 and L2397, `softmaxCoordinateSweep` L2751 and L2797), multinomial Adam and the page-side `fitInternal` Adam path (`logistic-regression.ts` L331–350) all keep intercepts at 0.

**Target behaviour:**

1. L-BFGS accepts a trial that passes either the existing exact Armijo test or an approximate sufficient-decrease test. The approximate test applies only when the loss change is within a rounding allowance. Fits whose `tol` is below what the exact test can resolve therefore reach `tol` or `maxIter` instead of throwing. A search in which no trial passes either test still throws the existing `numerical-failure`.
2. Every LogisticRegression Adam fit with `fitIntercept: false` keeps every intercept at exactly `0`, whatever the target mode (binary, one-vs-rest, multi-label or multinomial). This matches the other solvers and the page-side path.

**Why:** Small `tol` values are documented as valid (`≥ 0`), and the scikit-learn differential cases already run L-BFGS at `tol: 1e-10`. A documented option that silently has no effect (`fitIntercept: false` under the default solver) produces a different model from the one requested.

## Scope

**In scope**

- The L-BFGS trial-acceptance rule in `logisticLbfgsStep`, shared by the one-vs-rest and multinomial objectives, extracted as one exported internal pure function.
- Zeroing packed Adam intercept gradients for every LogisticRegression target mode when `fitIntercept` is `false`.
- Seeded reproducing tests that fail before each fix, plus tests of the acceptance rule and its rejection cases.
- The specification and user-guide text that describes the line search and `fitIntercept`.

**Out of scope**

- The L-BFGS curvature-pair threshold `ys > 1e-12` (L2171), history size, the 20-evaluation cap, the steepest-descent fallback and the gradient infinity-norm stop. Probes show convergence to `tol: 1e-12` without changing them.
- A `converged` flag or a warning when `maxIter` is exhausted (results expose only `history`/`iterations`).
- Harmonising the reported loss scales across OvR solvers (archived multinomial plan, non-blocking risk 2).
- The `adam-update` worker protocol and `packLogisticAdamPartial` signature, which stay unchanged (see Technical decisions). The page-side `fitInternal` already honours `fitIntercept` and is not touched.
- LinearRegression and PolynomialRegression Adam, which already reset the intercept after every update (`training-engine.ts` L4408).
- The Zig WASM kernels (`logistic_regression.zig`), which are not changed.
- The model-specification catalogue: no option, default, constraint or metric changes, and the `fitIntercept` description ("Whether to fit an intercept term.") becomes accurate without edits.

**Constraints and invariants**

- **Bug 1 effect on existing results.** The exact Armijo test is evaluated first on every trial, so an iteration in which the exact test accepts the first trial it accepted before is bit-identical to today. Results change only for fits in which some trial at a larger rate fails the exact test but passes the approximate one. This happens only in the rounding regime near the optimum. In the probes below, previously successful fits changed by at most `2.9e-12` in any coefficient or intercept, and some needed fewer iterations (binary L2 `tol: 1e-12`: 12 → 11; three-class multinomial L2 `tol: 1e-12`: 21 → 19). Fits that threw before now return a model. No objective evaluations are added (the cap stays 20), and the worker output layout (`22·P + 14`) and failure flag position are unchanged.
- **Bug 2 effect on existing results.** Every LogisticRegression Adam fit with `fitIntercept: false` and a non-multinomial target mode (binary, one-vs-rest multiclass and multi-label, including CV folds, tuning trials, refits and PCA-pipeline estimators) changes. Intercepts become exactly `0`, and coefficients, history losses and predictions change accordingly. Fits with `fitIntercept: true`, multinomial fits and every other solver are bit-identical to today.
- No public type, option, default, error code or message changes. The browser-first, worker-only training path is unchanged, and no WASM pointer or memory view crosses a worker boundary.
- Float64 throughout. The new rule uses only values the step already computes, plus one dot product per trial.
- Tuning continuation (`run.resume`) is built from in-run checkpoints (`training-engine.ts` L1638–1651), which the fixed code produces. A resumed `fitIntercept: false` Adam state therefore already has zero intercepts and zero intercept moments.

## Required reading

- `specification/internals/numerical-computing-core.md` L90–137 — Adam, logistic L-BFGS and multinomial bullets that this plan edits.
- `specification/public-api/hyperparameters.md` L200–248 — LogisticRegression option table and solver paragraph.
- `src/training/worker-compute.ts` L2082–2202 — `logisticLbfgsStep` and its line search.
- `src/training/training-engine.ts` L4671–4704 and L4745–4830 — L-BFGS dispatch and failure, and the Adam partial packing and update.
- `src/training/training-engine.test.ts` L2086–2154 and L2392–2406 — the seeded multinomial fixture, the `dataOf` and `fit` helpers and the multinomial `fitIntercept` test to mirror.

## Codebase context

Facts verified by `codebase-scout` and by direct probes at `34db36d`, with line references re-checked by `codebase-scout` at `6c598db`, so downstream agents need not re-sweep the tree.

- **Relevant specifications:** `specification/internals/numerical-computing-core.md` L97–103 (L-BFGS: Armijo `1e-4`, halving, cap 20, failed search is a numerical failure, infinity-norm stop) and L128–130 (in the multinomial bullet that starts at L115; states intercept zeroing only for multinomial Adam). `specification/public-api/hyperparameters.md` L212 (`fitIntercept` row), L216 (`tol`) and L219–226 (solver paragraph; the L-BFGS line-search sentence is L220–222). `user-guide/models/logistic-regression.md` L198 (`fitIntercept` row) and L206–208 (line-search sentence). `specification/internals/testing/unit-tests.md` L125 (LogisticRegression coverage row). `specification/public-api/current-limitations.md` L191–197 says "at most `20` Armijo line-search evaluations", which stays true, so it is unchanged.
- **Request validation:** `classLabels` is optional and defaults to `[0, 1]` (`training-engine.ts` L4562). `validateMetadata` requires `data.targetCount` to equal `classLabels.length` when `options.multiLabel` is `true` and `1` otherwise (L6372–6381), and at least two labels (L6395–6396). Binary targets are class indices into `classLabels` (L6992–6997, L4595–4597); multi-label targets are row-major `0`/`1` indicators, `targets[row·outputs + output]` (L4624–4626). `multiLabel` is `options.multiLabel` (`LogisticRegressionOptions`, `src/models/linear/logistic-regression.ts` L71).
- **Relevant implementation:**
  - `src/training/worker-compute.ts`. Constants `LOGISTIC_LBFGS_HISTORY = 10` and `LOGISTIC_LINE_SEARCH_STEPS = 20` (L2082–2083). `logisticLbfgsStep` L2085–2202: `evaluate` switches on `task.objective` and always passes `l1Rate = 0` (L2101–2104). `directionalDerivative = dotArray(evaluated.gradient, direction)` (L2114), with a steepest-descent fallback when it is not negative (L2114–2123). Line search L2124–2152. Curvature update L2153–2182. Output `[accepted, loss, gradientInfinityNorm, count, gradient, S, Y, rho, acceptedStep]` (L2193–2201). `dotArray` is the existing helper defined at L2814 and used at L2114, L2122 and L2170. `adamUpdate` L2012–2080 exempts `unregularizedParameters` from both L2 (L2066–2067) and L1 (L2073), but uses their gradients.
  - `src/training/training-engine.ts`. `trainLogistic` from L4554; `fitIntercept = request.options?.fitIntercept ?? true` (L4578); initial `state` is zeros or `run.resume.parameters` (L4651–4655); L-BFGS loop L4671–4712; Adam/SGD gradient shards L4745–4776; Adam packing and multinomial-only zeroing L4778–4786; `adam-update` with `unregularizedParameters` = intercept slots (L4787–4811); `packLogisticAdamPartial` L4991–5013 (no `fitIntercept` argument). `LogisticRegressionTrainingResult` (`src/training/types.ts` L592–599) always has the scalar `intercept` (output 0's bias) and has `intercepts` (a `TrainingTensor` with `data`) only when there is more than one output (`training-engine.ts` L4880–4901), so a binary fit has no `intercepts`.
  - `src/training/worker-protocol.ts` L211–224 (`adam-update`, no `fitIntercept`) and L140–150 (`logistic-gradient`, no `fitIntercept`). Unchanged.
- **Tests and commands:**
  - `src/training/training-engine.test.ts`: describe `multinomial logistic worker fits` (L2086). Its seeded fixture (seed `987654`, a mulberry32-style generator, `gaussian = sqrt(−2·ln(1−u))·cos(2π·u')`, centres `[2,0]`, `[−1,1.7]`, `[−1,−1.7]`, spread `1.4`, 90 rows, label `row % 3`) is at L2087–2112, with `type Fixture = { features: number[]; labels: number[] }` at L2111. `dataOf(source)` (L2114–2126) builds a `TrainingData` (`sampleCount`, `featureCount: columns` = 2, `targetCount: 1`, and `batches` yielding one `{ rowCount, features: Float64Array, targets: Float64Array }` batch). The `fit(options, source = fixture, extra = {})` helper (L2127–2154) calls `createTrainingEngine().train({ algorithm: 'logistic-regression', classLabels, data: dataOf(source), options, ...extra } as never)`, so `extra` overrides `classLabels: ['a','b','c']`; labels are class indices. The multinomial test `L-BFGS, coordinate descent and Adam agree on an L2 fit` (L2265–2279) runs L-BFGS at `tol: 1e-9` and coordinate descent at `tol: 1e-12`, and asserts agreement within `1e-5` (L2275–2276). The multinomial `fitIntercept` test is at L2392–2406.
  - `src/training/worker-compute.test.ts`: OvR `logistic-lbfgs-step` leak tests (L859–899), and the multinomial L-BFGS helper `lbfgsTask` (L1306).
  - `src/training/training-client.test.ts` L2485–2508: the SGD `fitIntercept: false` worker test. It cannot be mirrored for Adam because its symmetric four-row data has a zero intercept gradient.
  - There is no existing test of L-BFGS at tight `tol` with no penalty, no test mentioning the line search, no OvR Adam `fitIntercept: false` test, and no pinned exact OvR Adam values.
  - Baseline at `34db36d`: after `bun run build:zig-wasm`, `bun test src/training/worker-compute.test.ts src/models/linear/logistic-regression.test.ts src/training/training-engine.test.ts` gives 156 pass, 1 skip, 1 fail. The only failure is `worker LIBSVM diagnostics > reports observed-class pair totals…`, because this worktree has no built `libsvm.js` (`bun run build:svm-wasm` not run). It is an environment failure unrelated to this plan.
- **Probe evidence (scratch copies of `src/` outside the repository, not committed):**
  - The chosen rule makes every reproduced failure converge by `tol`. Three-class `none`: 28–47 iterations for `tol` `1e-9`–`1e-12` (OvR and multinomial). 300-row L2: 59–121 (OvR) and 21–29 (multinomial). Binary L2 `tol: 1e-12`: 13.
  - On the existing fixture, `tol: 1e-12` coefficients agree with the `tol: 1e-8` fit within `6.7e-8` (`none`) and `5.1e-9` (`l2`).
  - A rejected "fallback only after 20 failed exact trials" variant left existing fits bit-identical, but ran three-class `none` `tol: 1e-12` and 300-row OvR L2 `tol: 1e-12` to `maxIter: 1000`.
  - The Adam fix (`if (!fitIntercept)`) gave intercepts exactly `0` for binary, OvR and multi-label fits, and left `fitIntercept: true` results bit-identical.
- **Web guidance:** None — no UI.
- **Visual reference:** None.
- **Domain skills:** None — no `.zig`, `libsvm-bridge.cpp`, `*-wasm.ts` or WASM build-script change. `zig-wasm-memory-audit` does not apply.
- **Assumptions requiring verification:** None.

## Technical decisions

| Decision                 | Chosen approach and rationale                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Rejected alternative / trade-off                                                                                                                                                                                                                                                                                                                                                                                                  |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| L-BFGS acceptance rule   | On each trial, accept if the exact Armijo test `f_t ≤ f_0 + c₁·t·φ'(0)` holds, **or** if the approximate test holds: `f_t ≤ f_0 + ε_f` **and** `φ'(t) ≤ (2c₁ − 1)·φ'(0)`. Here `c₁ = 1e-4`, `ε_f` is the rounding allowance in the next row, `φ'(0) = directionalDerivative` (negative) and `φ'(t) = gradient(x + t·d)·d` from the candidate's already computed smooth gradient. This is the approximate Armijo condition of Hager and Zhang (SIAM J. Optim. 16(1), 2005, §4). For a quadratic it is equivalent to Armijo. It uses derivatives, which keep full relative precision where loss differences cancel. The objectives are convex (`none`/`l2`, both strategies), so `f_t ≤ f_0 + t·φ'(t) ≤ f_0 − t·(1 − 2c₁)·φ'(0)`, which bounds any accepted increase by the tiny predicted change `t·abs(φ'(0))`; `ε_f` is a further guard. | A "fallback only after all 20 exact trials fail" rule keeps old results bit-identical, but spurious exact acceptances at tiny rates stall progress, so tight-`tol` fits run to `maxIter` (probe). Treating a failed search as convergence would hide genuine failures and change the documented `numerical-failure` contract. A loss-only allowance (`f_t ≤ f_0 + ε`) could accept overshooting steps with no curvature evidence. |
| Rounding allowance `ε_f` | `ε_f = 1e-10·max(1, abs(f_0))`. At `abs(f_0) ≈ 1` this is about 450,000 times Float64 epsilon (`2.2e-16`), so it exceeds the worst-case linear accumulation of row-loss rounding for up to about 450,000 rows (typical √n growth is far smaller). It is 10⁴ times tighter than Hager–Zhang's `1e-6`. Observed loss changes when the approximate test fired were `5.6e-17`–`2.2e-16`.                                                                                                                                                                                                                                                                                                                                                                                                                                                      | `1e-6` (Hager–Zhang default): looser than needed. A pure ulp multiple (for example `64·ε·abs(f_0)`): too tight for large `n`, because the sum of `n` row losses accumulates rounding.                                                                                                                                                                                                                                             |
| Where the rule lives     | A new exported internal pure function `lbfgsTrialAcceptable(currentLoss, directionalDerivative, rate, candidateLoss, candidateDirectionalDerivative): boolean` in `worker-compute.ts`, with named constants `LOGISTIC_ARMIJO_COEFFICIENT = 1e-4` and `LOGISTIC_LINE_SEARCH_ROUNDING = 1e-10`. The loop calls it once per trial, and the first trial (largest rate) for which it returns `true` is accepted.                                                                                                                                                                                                                                                                                                                                                                                                                               | Inline expression only: the rejection cases (NaN, overshoot, beyond allowance) could then be tested only through hard-to-construct full fits.                                                                                                                                                                                                                                                                                     |
| Adam intercept fix       | Change `if (multinomial && !fitIntercept)` to `if (!fitIntercept)` at `training-engine.ts` L4781, so every target mode zeroes each head's packed intercept gradient `packed[output·(columns+1) + columns]`. With a zero gradient from a zero start, Adam's moments stay 0 and the update leaves the intercept exactly 0. The intercept is already exempt from L1/L2 in `adamUpdate`. This is the mechanism multinomial already uses and that the specification already states.                                                                                                                                                                                                                                                                                                                                                            | Adding `fitIntercept` to `adam-update` or `packLogisticAdamPartial`: changes a worker protocol type for no behavioural gain. Resetting `state` intercepts after each update (the LinearRegression pattern) alone: leaves non-zero intercept moments in the returned optimizer state.                                                                                                                                              |

### Interfaces and behaviour

`lbfgsTrialAcceptable` (exported for tests, TSDoc with `@param`, `@returns`, `@throws` "Never throws." and an `@example`, marked `@internal`):

```ts
export function lbfgsTrialAcceptable(
	currentLoss: number, // f_0, finite
	directionalDerivative: number, // φ'(0), negative
	rate: number, // t > 0
	candidateLoss: number, // f_t
	candidateDirectionalDerivative: number // φ'(t) = dot(candidate gradient, direction)
): boolean;
// exact  = candidateLoss <= currentLoss + LOGISTIC_ARMIJO_COEFFICIENT * rate * directionalDerivative
// approx = candidateLoss <= currentLoss + LOGISTIC_LINE_SEARCH_ROUNDING * Math.max(1, Math.abs(currentLoss))
//          && candidateDirectionalDerivative <= (2 * LOGISTIC_ARMIJO_COEFFICIENT - 1) * directionalDerivative
// return exact || approx
```

- Any `NaN` operand makes the corresponding comparison false. A `NaN` candidate loss is rejected by both tests, and a `NaN` candidate slope is rejected by the approximate test.
- In `logisticLbfgsStep` replace the condition at L2145 with `lbfgsTrialAcceptable(evaluated.loss, directionalDerivative, rate, candidateEvaluation.loss, dotArray(candidateEvaluation.gradient, direction))`. Compute the dot product on every trial before the call (an `O(P)` cost against an `O(n·P)` objective evaluation), so the function stays pure and receives plain numbers. `direction` is the final search direction, including the steepest-descent replacement. Everything else in the step (`rate` halving, 20-trial cap, `acceptedStep` flag, curvature update, outputs) is unchanged.
- In `trainLogistic` (Adam branch) zero the packed intercept gradient whenever `!fitIntercept`. The packing loop, `lossDivisor`, `unregularizedParameters` and multinomial loss reporting are unchanged.

## Specification changes

- [x] `specification/internals/numerical-computing-core.md` §Logistic L-BFGS (L97–103) — Each trial accepts the exact Armijo test with coefficient `1e-4`, or, when the loss change is within `1e-10·max(1, abs(f₀))`, the approximate sufficient-decrease test `φ'(t) ≤ (2·1e-4 − 1)·φ'(0)` on the candidate's directional derivative, so tight `tol` values are not defeated by Float64 loss rounding. The first acceptable trial is taken. A search in which no trial is acceptable still ends the fit with a numerical failure. Status ✅ unchanged.
- [x] `specification/internals/numerical-computing-core.md` §Full-batch Adam (L90–93) and §Multinomial logistic objective (the intercept sentence at L128–130 of the bullet that starts at L115) — With `fitIntercept: false` every LogisticRegression Adam fit (binary, one-vs-rest, multi-label and multinomial) zeroes the packed intercept gradients, so every solver keeps the intercepts at exactly 0. The multinomial bullet's sentence is replaced by a reference to this rule. Status ✅ unchanged.
- [x] `specification/public-api/hyperparameters.md` §LogisticRegression — The `fitIntercept` row (L212) reads "Learn an intercept. With `false`, every solver keeps the intercepts at exactly `0`.", and the solver paragraph (L219–226) adds the approximate sufficient-decrease rule and its `1e-10·max(1, abs(loss))` allowance after the Armijo sentence (L220–222).
- [x] `user-guide/models/logistic-regression.md` §options table (L198) and the solver note (L206–208) — Same two facts in user wording: `fitIntercept: false` keeps intercepts at 0 for every solver, and the line search tolerates Float64 rounding near the optimum so very small `tol` values converge rather than fail.
- [x] `specification/internals/testing/unit-tests.md` L125 (LogisticRegression coverage row) — Adds "L-BFGS line-search acceptance (exact and rounding-aware) and tight-`tol` convergence; `fitIntercept: false` keeps Adam intercepts at zero in binary, one-vs-rest and multi-label modes."

## Implementation tasks

### T1 — Rounding-aware L-BFGS trial acceptance

- **Depends on:** None
- **Risk:** needs care — changes iterates of near-converged L-BFGS fits; the exact test must stay first so non-rounding iterations are bit-identical.
- **Likely files:** `src/training/worker-compute.ts`, `src/training/worker-compute.test.ts`, `src/training/training-engine.test.ts`
- **Must not touch:** `src/training/training-engine.ts` — the failure message and stop test are unchanged; `src/training/worker-protocol.ts` — no protocol change; `src/models/linear/logistic_regression.zig`, `src/models/linear/logistic-regression-wasm.ts` — WASM paths are unaffected
- **Implementation:** Add `LOGISTIC_ARMIJO_COEFFICIENT`, `LOGISTIC_LINE_SEARCH_ROUNDING` and the exported `lbfgsTrialAcceptable` exactly as under Interfaces, next to `LOGISTIC_LINE_SEARCH_STEPS`. Replace the acceptance condition at L2145 with a call to it, passing `dotArray(candidateEvaluation.gradient, direction)` as the candidate directional derivative. Keep everything else in `logisticLbfgsStep` unchanged. Write the engine reproducers first and confirm they fail (reject with `numerical-failure`) on the unmodified code.
  - Add a file-local seeded fixture builder to `training-engine.test.ts`: `gaussianClassFixture(seed, rows, centres, spread)`. It uses the same mulberry32-style generator and Box–Muller `gaussian` as L2094–2104, with its own `seed` variable. Labels are `row % centres.length`, and each row draws `centres[label][0] + spread·gaussian()` then `centres[label][1] + spread·gaussian()`. It returns a `Fixture`.
- **Acceptance criteria:**
  - [x] `lbfgsTrialAcceptable` unit tests in `worker-compute.test.ts` (new describe `L-BFGS trial acceptance`):
    - (a) An exact Armijo pass returns `true`: `(1, −1, 1, 1 − 1e-3, 10)`.
    - (b) The rounding case returns `true` while the exact test alone fails: `(0.9895636767145367, −1.0977401976328456e-16, 1, 0.9895636767145367 + 1.1102230246251565e-16, −6.672382391740675e-17)`; the test asserts `candidateLoss > currentLoss + 1e-4·rate·φ'(0)`.
    - (c) An overshooting slope with the loss inside the allowance returns `false`: `(1, −1e-16, 1, 1 + Number.EPSILON, 1e-15)`. The candidate loss is one ulp above `f₀` (`1 + 1e-16` would round to `1` and pass the exact test), and the test asserts `candidateLoss > currentLoss + 1e-4·rate·φ'(0)` so that only the slope condition (`1e-15 > (2·1e-4 − 1)·(−1e-16) ≈ 9.998e-17`) rejects it.
    - (d) A loss beyond the allowance returns `false` although the slope condition holds: `(1, −1e-16, 1, 1 + 2e-10, −1e-16)`.
    - (e) The allowance scales with `abs(f₀)`: `(1e6, −1e-20, 1, 1e6 + 5e-5, 0)` is `true` and `(1e6, −1e-20, 1, 1e6 + 2e-4, 0)` is `false`; the exact test fails for both.
    - (f) A `NaN` candidate loss returns `false`: `(1, −1e-16, 1, NaN, −1e-16)`. A `NaN` candidate slope with the loss inside the allowance and the exact test failing returns `false`: `(1, −1e-16, 1, 1 + Number.EPSILON, NaN)`.
  - [x] Reproducer, using the existing `fit` helper and fixture in `multinomial logistic worker fits`: for `multiClass` `'ovr'` and `'multinomial'`, `{ solver: 'lbfgs', penalty: 'none', tol: 1e-12, maxIter: 1000 }` resolves (it rejected with `numerical-failure` before). `history.length ≤ 200` (probe: 42 and 47). Coefficients and intercepts agree with the `tol: 1e-8` fit of the same options within `1e-6` (probe: `≤ 6.7e-8`). `{ …, tol: 1e-9 }` also resolves.
  - [x] Reproducer (L2): with `gaussianClassFixture(31337, 300, [[2, 0], [−1, 1.7], [−1, −1.7]], 2.0)`, `{ solver: 'lbfgs', penalty: 'l2', C: 1, tol: 1e-9, maxIter: 1000 }` resolves for `'ovr'` and `'multinomial'` with `history.length ≤ 200` (probe: 59 and 21; both rejected before).
  - [x] Reproducer (binary): `fit({ solver: 'lbfgs', penalty: 'l2', C: 1, tol: 1e-12, maxIter: 1000 }, gaussianClassFixture(777, 400, [[1, 0], [−1, 0.5]], 2.5), { classLabels: ['a', 'b'] })` resolves with `history.length ≤ 200` (probe: 13; rejected before).
  - [x] All existing L-BFGS tests pass unchanged, including the multinomial `L-BFGS, coordinate descent and Adam agree on an L2 fit` test (L-BFGS at `tol: 1e-9`, agreement within `1e-5`; unaffected in the probes) and the OvR leak tests at L859–899.
- **Verification:** `bun run build:zig-wasm`, `bun test src/training/worker-compute.test.ts`, `bun test src/training/training-engine.test.ts`, `bun test src/models/linear/logistic-regression.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-12-03T12:36:11Z)

### T2 — Honour `fitIntercept: false` in every LogisticRegression Adam fit

- **Depends on:** T1
- **Risk:** routine
- **Likely files:** `src/training/training-engine.ts`, `src/training/training-engine.test.ts`
- **Must not touch:** `src/training/worker-protocol.ts`, `src/training/worker-compute.ts` — `adam-update` and its worker handler are unchanged; `src/models/linear/logistic-regression.ts` — the page-side path already honours the option; `src/models/linear/logistic_regression.zig`, `src/models/linear/logistic-regression-wasm.ts`
- **Implementation:** Runs after T1 because both tasks edit `src/training/training-engine.test.ts`. At `training-engine.ts` L4781 change `if (multinomial && !fitIntercept)` to `if (!fitIntercept)`. Nothing else in `trainLogistic` changes. Write the reproducers first and confirm they fail on the unmodified code.
- **Acceptance criteria:**
  - [x] Reproducer (OvR multiclass), using the existing `fit` helper and fixture, placed next to the multinomial `fitIntercept` test: `fit({ multiClass: 'ovr', solver: 'adam', penalty: 'none', fitIntercept: false, maxIter: 200, tol: 0 })` returns `intercepts` equal to `[0, 0, 0]` (before: about `[−0.188, −0.185, −0.189]`) with at least one non-zero coefficient. The same options with `penalty: 'l2', C: 1` also give `[0, 0, 0]`.
  - [x] Reproducer (binary and multi-label), in a new describe `one-vs-rest Adam fitIntercept`. A local helper `fitFive(targetCount, targets, options)` builds a `TrainingData` in the same shape as `dataOf`: `{ sampleCount: 5, featureCount: 1, targetCount, batches }`, where `batches` yields one batch `{ rowCount: 5, features: new Float64Array([−2, −1, 0.5, 1, 2]), targets: new Float64Array(targets) }`. It calls `createTrainingEngine().train({ algorithm: 'logistic-regression', classLabels: [0, 1], data, options } as never)` and awaits `run.result`. Base options are `{ solver: 'adam', penalty: 'l2', C: 2, fitIntercept: false, maxIter: 20, tol: 1e-5 }`.
    - Binary (`targetCount: 1`, class-index targets `[0, 0, 0, 1, 1]`, base options): `result.intercept` is exactly `0` (before: about `−0.0199`), and `result.coefficients.data[0]` is non-zero.
    - Multi-label (`targetCount: 2`, row-major `0`/`1` indicator targets `[0, 1, 0, 1, 0, 0, 1, 1, 1, 1]`, base options plus `multiLabel: true` inside `options`; `classLabels: [0, 1]` has length 2, equal to `targetCount` as validation requires): `Array.from(result.intercepts!.data)` is exactly `[0, 0]` (before: about `[−0.0199, 0.0200]`).
  - [x] With `fitIntercept: true` the binary case above returns a non-zero `result.intercept`. This guards against zeroing unconditionally.
  - [x] Existing tests pass unchanged, including `fitIntercept false keeps multinomial intercepts at zero for every solver` and the OvR Adam history-loss tests.
- **Verification:** `bun run build:zig-wasm`, `bun test src/training/training-engine.test.ts`, `bun test src/training/training-client.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-12-03T12:40:45Z)

### T3 — Specification and user-guide updates, full verification

- **Depends on:** T1, T2
- **Risk:** routine
- **Likely files:** `specification/internals/numerical-computing-core.md`, `specification/public-api/hyperparameters.md`, `user-guide/models/logistic-regression.md`, `specification/internals/testing/unit-tests.md`
- **Must not touch:** `specification/public-api/model-specifications/` — no option, default or constraint change; `specification/public-api/current-limitations.md` — its line-search sentence stays accurate; `src/` — documentation-only task
- **Implementation:** Make every edit listed under _Specification changes_, with the present-tense wording given there, and tick each item.
- **Acceptance criteria:**
  - [x] Each _Specification changes_ item is reflected and ticked. No document still says that only multinomial Adam keeps intercepts at zero.
  - [x] `bun run verify` passes with no new failures relative to the baseline (environment-only failures, such as local port binding in `scripts/evaluation/browser-benchmark.test.ts` under a sandbox, are recorded as such).
- **Verification:** `bun run verify`
- **Progress:** [x] Completed (2026-12-03T12:50:28Z)

## Verification and definition of done

- [x] All task acceptance criteria met.
- [x] Relevant verification commands from `AGENTS.md` pass with no new failures.
- [x] Type-check, lint, and build checks pass; the staged-file hook and landing gate enforce formatting.
- [x] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable. Accessibility is N/A (no UI). Contract compatibility: no public type or protocol change, and the result changes are those stated under Constraints and invariants.
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:**
  - (1) Users who relied on `fitIntercept: false` being ignored by Adam will see different models. This is the intended fix. Mitigation: the Constraints section and the specification text state it. Owner: implementer, via the plan's closure report.
  - (2) The rounding allowance assumes the Float64 loss accumulation error stays below `1e-10·max(1, abs(f₀))`. For datasets far beyond about 450,000 rows with adversarial rounding, the exact test may still fail at every rate near the optimum and the existing `numerical-failure` is raised, which is no worse than today. Mitigation: documented allowance. Owner: maintainer.
  - (3) The scikit-learn differential cases `multinomial-none-lbfgs` and `multinomial-l2-lbfgs` (`tol: 1e-10`) may change by up to about `1e-11`, far inside their `1e-8`-scale tolerances. `bun run benchmark:sklearn` is not a listed verification command, so rerunning it is optional evidence. Owner: implementer.
  - (4) The curvature-pair threshold `ys > 1e-12` is absolute, so near the optimum new pairs are skipped and stale pairs are reused. This is not needed for the fix (probes converge) and is left for a separate evidence-driven change if slow tight-`tol` convergence is reported. Owner: maintainer.

## Escalations

None.

## Review fixes

None.
