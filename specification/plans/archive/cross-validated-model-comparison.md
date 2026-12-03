# Bayesian correlated and corrected resampled t-tests for cross-validated model comparison

**Status:** archived | **Updated:** 2026-11-21T11:57:06Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-11-21T08:42:43Z
**Verified by:** Claude Code (claude-opus-5-5) | **Verified:** 2026-11-21T10:33:18Z | **Verification:** approved
**Verified hash:** sha256:06f92329018a247065918243cdaed23fbb836d9decc460f0372f6661f640fb93
**Implementation verified by:** Claude Code (claude-opus-5-5) | **Implementation verified:** 2026-11-21T11:57:06Z

## Goal

**Current behaviour:** The package root exports metric functions (`src/metrics/index.ts`) and the pure partition check `checkStratifiedPartition` (`src/training/partition-feasibility.ts#L452-471`), but no statistical comparison of two models. `crossValidate` (`src/training/cross-validate.ts`) returns per-partition scores in ascending `foldIndex` order: its only fold loop (`#L457-642`, `for (let foldIndex = 0; foldIndex < folds; foldIndex++)`, sequential) pushes one result per fold (`#L628-635`) and returns them unsorted as `folds: results` (`#L705`) (`CrossValidationResult.folds`, `#L122-134`; each `CrossValidationFoldResult` has `score` and `validationSampleCount`, `#L102-110`). Comparing two models' `meanScore` values ignores the variance across partitions and the correlation between partitions that share training rows. The repository has no Student-t distribution or other statistical special function (scout searched `src/`, `test/` and `scripts/`); `numpy-ts` is a development dependency only and must not appear in published output.

**Target behaviour:** Two pure, synchronous functions are exported from the package root:

- `bayesianCorrelatedTTest(scoresA, scoresB, options)` returns the posterior probabilities that the expected score of A is lower than B by more than a region of practical equivalence, within it, or higher than B by more than it. It implements the Bayesian correlated t-test of Corani & Benavoli (2015).
- `correctedResampledTTest(scoresA, scoresB, options)` returns the Nadeau–Bengio corrected resampled t statistic and its p-value for a two-sided or one-sided alternative.

Both take two equal-length sequences of paired per-partition scores, in any orientation (accuracy, loss or other), and the test-set share of each partition. They need no worker, training client, lock, WebAssembly module or browser API, so they run on the page or in any module worker. Invalid input throws `TrainingError` with code `invalid-request`.

**Why:** Comparing mean cross-validation scores without a test overstates differences, and the ordinary paired t-test is overconfident because partitions share training rows (Nadeau & Bengio 2003). The correlated posterior corrects for that overlap. Its region of practical equivalence answers whether two models or two hyperparameter settings differ enough to matter. The corrected frequentist test serves callers who need a p-value. Both pair with the library's deterministic partitions: equal `folds` and `randomState` give equal partitions across algorithms.

## Scope

**In scope**

- `bayesianCorrelatedTTest` and `correctedResampledTTest`, their option and result types, and the `TTestAlternative` type, exported from the package root through `src/metrics/index.ts`.
- An internal Student-t cumulative distribution function for positive integer degrees of freedom, with a directly evaluated lower tail, not exported.
- Unit tests with fixed reference values, symmetry, monotonicity, degenerate and failure cases, and an import-graph check that the functions are usable without workers.
- Public specification, user guide, README, package-verification and test-inventory updates.

**Out of scope**

- The hierarchical Bayesian comparison across several datasets (Benavoli et al. 2017), the Bayesian signed-rank and sign tests, Friedman/Nemenyi or other multiple-model comparisons, and multiple-comparison correction.
- Sampling from or plotting the posterior; quantile functions; a public Student-t or other distribution API.
- A repeated cross-validation option on `crossValidate`. Callers repeat a run with different `randomState` values and concatenate the partition scores.
- Any change to training, tuning, nested cross-validation, workers or WebAssembly.
- A score-orientation flag. The result is stated in terms of the difference `A − B`; callers interpret "higher" as better for scores and as worse for losses (see Technical decisions).

**Constraints and invariants**

- Pure and synchronous: no worker, `globalThis` access, lock, timer, randomness, WebAssembly or `numpy-ts`. The only runtime imports are `../training/errors` (for `TrainingError`) and the internal Student-t module.
- Inputs are never mutated. Results are new plain objects holding finite numbers (except a documented infinite `statistic` in the degenerate case) and are structured-cloneable.
- Deterministic arithmetic order: sums run left to right in index order, so results are reproducible bit for bit on one engine.
- No `any`, `@ts-ignore` or plain `number[]` for matrix maths; public inputs are `ArrayLike<number>`, matching `regressionDiagnostics` (`src/metrics/diagnostics.ts#L175-178`).
- Public functions carry TSDoc with the governing equations, `@param`, `@returns`, `@throws` and an executable `@example`.
- No consumer vocabulary in names, defaults or messages: there is no default `rope` and no default `testFraction`.

## Required reading

- `specification/requests/2026-11-21-bayesian-correlated-t-test.md` — the originating request and its acceptance suggestions.
- `specification/public-api/stratified-partitions.md` §Types and §Standalone example — precedent for a pure, root-exported function, its `TrainingError` policy and its document layout.
- `specification/public-api/metrics.md` §Exported metric functions and §Cross-validation (fixed hyperparameters) — where the new functions are cross-referenced.
- `src/training/errors.ts#L4-24` and `src/training/types.ts#L841-851` — `TrainingError` and `TrainingErrorCode`.
- `src/training/partition-feasibility.test.ts#L346-365` — the import-graph and no-`Worker` test pattern to copy.
- `src/training/cross-validate.ts#L102-134` — the per-partition result fields used in documentation examples.
- `scripts/verify-public-package.ts#L49-173`, `scripts/verify-public-package.test.ts#L82-110` and `scripts/public-guide-examples.ts` (`REGISTERED_GUIDE_EXAMPLES`) — package and guide-example verification to extend.
- This plan's §Interfaces and behaviour and §Reference values.

## Codebase context

Facts verified by `codebase-scout`, so downstream agents need not re-sweep the tree.

- **Relevant specifications:** `specification/public-api/metrics.md` (exported functions table L11-28; cross-validation L71-96), `specification/public-api/stratified-partitions.md` (pure-function document precedent), `specification/public-api/current-limitations.md` §Tuning and evaluation limits (L324), `specification/internals/roadmap.md` §Model evaluation and selection, `specification/internals/testing/unit-tests.md` §Inputs, metrics, and reusable datasets (L237).
- **Relevant implementation:** `index.ts#L5` re-exports `./src/metrics`; `src/metrics/index.ts#L1` re-exports metric modules with `export *`. `src/training/errors.ts#L4-24` defines `export class TrainingError extends Error { readonly code: TrainingErrorCode; constructor(code: TrainingErrorCode, message: string) }`; it is the library's only typed error, and the pure `checkStratifiedPartition` throws it with `invalid-request`. Metric functions throw plain `Error`/`RangeError`. `crossValidate` has no repeats option and stores no training-set size; for one run, `N = Σ validationSampleCount` and the training size of partition `f` is `N − validationSampleCount_f`. Its scorers are `accuracy`, `f1`, `r2` (higher is better) and `mean-squared-error` (lower is better) (`cross-validate.ts#L60-61`).
- **Tests and commands:** colocated `*.test.ts` files use `bun:test` with preload `test/setup.ts`. `src/training/partition-feasibility.test.ts#L346-365` sets `globalThis.Worker` to `undefined`, calls the function, and asserts the module's runtime imports by reading its source text. `scripts/verify-public-package.test.ts#L82-110` asserts selected root exports are functions and internal names are absent; `scripts/verify-public-package.ts` requires declaration substrings and forbids internal names in `dist/**/*.d.ts`. Python reference generation exists only offline (`scripts/sklearn-reference/`); no committed JSON reference fixtures exist. Commands: `bun test <path>`, `bun test`, `bun run typecheck`, `bun run build`, `bun run format`, `bun run plans:check`.
- **Web guidance:** None — no UI.
- **Visual reference:** None.
- **Domain skills:** None — no `.zig`, LIBSVM bridge, `*-wasm.ts` or WASM build change.
- **Assumptions requiring verification:** None. The reference values below were computed for this plan in IEEE double precision by two independent methods (closed-form Student-t CDF, and composite Simpson integration of the density with 200 000 panels); they agree to within 2e-14. The first plan review reproduced them to within 1.4e-16 with an independent incomplete-beta computation. The CDF in §Interfaces and behaviour (third revision: `log1p`-based logarithms and an asymptotic `1/B` for `ν ≥ 64`) was prototyped in Bun outside the repository: it reproduces every E, N and CDF-identity value to within 3.4e-16, has no monotonicity violation on the T1 grids or on 100 001-point grids over `[−50, 50]` for `ν ∈ {1, 2, 3, 4, 5, 9, 14, 30, 63, 64, 65, 101, 1000, 10001, 1e5, 1e6}`, agrees with stable closed forms and an independent infinite tail series to a relative 2.4e-14 or better down to 1e-301, and needs at most 85 continued-fraction iterations for every `ν` from 1 to 2000 and `ν ∈ {5e3, 1e4, 1e5, 1e6, 1e7}` at `|t|` from 1e-6 to 1e6 (at most 0.43 of the iteration cap). Its accuracy was measured against 866 lower-tail references (943 grid points less those whose value underflows double precision) computed with Python `decimal` at 70 + (expected exponent) significant digits from the A&S 26.7.3–26.7.4 sums, which are exact in that precision (25 `ν` from 1 to 1 000 001 plus `ν = 10^7`, `|t|` from 1e-6 to 1e6, and a dense probe either side of the continued-fraction branch switch); §Accuracy gives the figures. The references agree with the second review's independent 90-digit values to every printed digit. The `baycomp` correspondence was checked against `baycomp/single.py` on the upstream `master` branch on 2026-11-21 (`diff = y - x`; variance multiplied by `1 / n + 1 / (nfolds - 1)`; `p_left = t.cdf(-rope)`, `p_right = 1 - t.cdf(rope)`).

## Technical decisions

| Decision                                                  | Chosen approach and rationale                                                                                                                                                                                                                                                                                                                                                                                                                              | Rejected alternative / trade-off                                                                                                                                                                                                                                                   |
| --------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Score orientation (request open question 1)               | No flag. Results are defined on `δ = A − B` with orientation-neutral names: `probabilityLower`, `probabilityEquivalent`, `probabilityHigher` (A's expected score lower than, equivalent to, or higher than B's). For scores where higher is better, `probabilityHigher` is "A is better"; for losses it is "A is worse". One parameterless contract, and callers who prefer can negate or swap arguments.                                                  | A `higherIsBetter` flag duplicates swapping the arguments and makes every field's meaning conditional. The request's `pLeft`/`pRight` names were also rejected: `baycomp` uses the same names with the opposite sign convention (`diff = y − x`), which invites silent inversions. |
| Repeated cross-validation input (request open question 2) | Flat, paired arrays plus a required `testFraction`. The correlation `ρ` depends only on the test share of each partition, not on the run/fold layout, and the computation needs only `n`. Repeated k-fold scores are concatenated in any consistent order; the test is invariant to the order of pairs. Documentation shows `testFraction = 1 / k` for equal folds and `mean(validationSampleCount) / N` from a `crossValidate` result.                    | Explicit `runs` and `folds` (as `baycomp`'s `runs`) would only re-derive `ρ = 1 / folds` and reject `n` not divisible by `runs`; it cannot describe uneven or holdout partitions and adds a second way to state the same correlation.                                              |
| Defaults                                                  | `rope` and `testFraction` are both required; there are no defaults.                                                                                                                                                                                                                                                                                                                                                                                        | A default `rope` (for example 0.01) presumes a score scale; a default `testFraction` presumes a fold count.                                                                                                                                                                        |
| Corrected resampled t-test (request's optional companion) | Accepted as `correctedResampledTTest`. It shares validation and the corrected variance with the Bayesian test (the Nadeau–Bengio factor `1/n + n_test/n_train` equals `1/n + ρ/(1 − ρ)`), costs one CDF evaluation, and is a standard frequentist companion. It supports `alternative: 'two-sided'                                                                                                                                                         | 'less'                                                                                                                                                                                                                                                                             | 'greater'`(default`'two-sided'`), because callers otherwise have no public CDF to derive one-sided values.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                           | Declining it would leave callers needing a p-value with no supported route. Two-sided only would force callers to halve p-values, which is wrong when the sign disagrees.                                                                                                                                                                                                                                                                                                                                                                   |
| Student-t CDF                                             | Internal `studentTCdf(t, degreesOfFreedom)` for positive integer `ν`. It uses symmetry: the lower tail `q = F(−                                                                                                                                                                                                                                                                                                                                            | t                                                                                                                                                                                                                                                                                  | ) = ½ · I_x(ν/2, ½)`with`x = ν/(ν + t²)`is evaluated directly by the regularised incomplete beta function (modified Lentz continued fraction), and`F(t) = q`for`t < 0`, `1 − q`for`t > 0`. No value is formed as `½ + (something near −½)`, so small probabilities keep relative accuracy down to the underflow range, within the `ν`-banded bounds of §Accuracy, and `F`is non-decreasing on the tested grids. For`u ≤ √ν`the logarithms come from`log1p(u²/ν)`, because `ln x`of a rounded`x`near 1, multiplied by`ν/2`, cost up to 1.2e-9 relative at `ν = 10^7`. `1/B(ν/2, ½)`comes from an exact-ratio recurrence for`ν < 64`(at most 31 steps) and from an eight-term asymptotic series for`ν ≥ 64`, so no log-gamma function is needed and the cost is O(1) in `ν`. Cost is at most 31 multiplications for `1/B`plus at most`64 + ⌈8·√(ν/2)⌉` continued-fraction iterations (at most 85 observed); the fixed reference values are unchanged (within 3.4e-16). | The closed forms of Abramowitz & Stegun 26.7.3–26.7.4 (rejected after the first review) compute `½ + (s/2)·S_even` or `½ + (θ + s·cos θ·S_odd)/π`, which cancel catastrophically in the lower tail. That gives rounding noise of 1e-16 instead of tiny probabilities and breaks monotonicity: 34 violations at ν = 30 on a 200-point grid. Their tail-complement infinite series converges slowly near `t² ≈ ν` for large `ν`. A documented monotonicity tolerance would leave public p-values non-monotone and small p-values meaningless. |
| Error type                                                | `TrainingError('invalid-request', message)` for invalid input, and `TrainingError('numerical-failure', message)` when the corrected variance overflows or a CDF evaluation returns `NaN` (continued-fraction non-convergence, a defensive path never observed). This matches the pure `checkStratifiedPartition` and gives callers a stable `code`. Messages name the offending parameter.                                                                 | A new error class would add a second typed error to the public surface for two functions; plain `RangeError` (as some metrics use) has no stable code.                                                                                                                             |
| Module placement                                          | `src/metrics/model-comparison.ts` (public) and `src/metrics/student-t.ts` (internal), re-exported by adding `export * from './model-comparison';` to `src/metrics/index.ts`. `ARCHITECTURE.md` already assigns shared evaluation code to `src/metrics/`, so no source-organisation document changes.                                                                                                                                                       | A new `src/statistics/` directory would need `index.ts`, `ARCHITECTURE.md` and `CONTRIBUTING.md` changes for two functions.                                                                                                                                                        |
| Zero variance                                             | When every difference is identical (`d[i] === d[0]` for all `i`), or the computed scale is exactly 0, the posterior is a point mass at `meanDifference`: the region that contains it gets probability 1, with the closed interval `[−rope, rope]` as the equivalence region (so `rope = 0` and `meanDifference = 0` gives `probabilityEquivalent = 1`). `scale` is 0. The identical-values test avoids a spurious tiny variance from rounding in the mean. | Returning `NaN`, or splitting mass at a boundary, is not a probability statement callers can act on.                                                                                                                                                                               |
| `rope = 0`                                                | `probabilityEquivalent` is exactly 0 (except in the zero-variance case above); `probabilityLower` and `probabilityHigher` are each computed from the CDF.                                                                                                                                                                                                                                                                                                  | Computing `1 − (pL + pH)` would give rounding residue such as 1e-16.                                                                                                                                                                                                               |
| `probabilityEquivalent` formula                           | `max(0, 1 − (probabilityLower + probabilityHigher))`, with the two tails added first. IEEE addition is commutative, and swapping A and B exactly exchanges the two tails, so the result is bit-identical under the swap. A Bun prototype found no swap mismatch on E1–E5 or 5 000 seeded random pairs.                                                                                                                                                     | `max(0, 1 − pL − pH)` evaluates `(1 − pL) − pH`, which is not symmetric: the prototype found it differs after the swap on E5 and on 2 250 of the same 5 000 pairs (by up to 1.1e-16).                                                                                              |

### Interfaces and behaviour

Public declarations (in `src/metrics/model-comparison.ts`, each with TSDoc):

```ts
export interface BayesianCorrelatedTTestOptions {
	/** Half-width of the region of practical equivalence, in score units. Finite and >= 0. */
	readonly rope: number;
	/** Test-set share of each partition, n_test / (n_train + n_test). Finite, in (0, 1). */
	readonly testFraction: number;
}

export interface BayesianCorrelatedTTestResult {
	/** P(δ < −rope): A's expected score is lower than B's by more than rope. */
	readonly probabilityLower: number;
	/** P(−rope ≤ δ ≤ rope). Exactly 0 when rope is 0 and the scale is positive. */
	readonly probabilityEquivalent: number;
	/** P(δ > rope): A's expected score is higher than B's by more than rope. */
	readonly probabilityHigher: number;
	/** Posterior location: the mean of the paired differences A[i] − B[i]. */
	readonly meanDifference: number;
	/** Posterior scale; 0 for a point-mass posterior. */
	readonly scale: number;
	/** n − 1. */
	readonly degreesOfFreedom: number;
}

export type TTestAlternative = 'two-sided' | 'less' | 'greater';

export interface CorrectedResampledTTestOptions {
	/** Test-set share of each partition, n_test / (n_train + n_test). Finite, in (0, 1). */
	readonly testFraction: number;
	/** Alternative hypothesis about mean(A − B) relative to 0. Defaults to 'two-sided'. */
	readonly alternative?: TTestAlternative;
}

export interface CorrectedResampledTTestResult {
	/** meanDifference / standardError; ±Infinity or 0 in the zero-variance case. */
	readonly statistic: number;
	readonly pValue: number;
	readonly degreesOfFreedom: number;
	readonly meanDifference: number;
	/** sqrt((1/n + testFraction/(1 − testFraction)) · s²); 0 in the zero-variance case. */
	readonly standardError: number;
	readonly alternative: TTestAlternative;
}

export function bayesianCorrelatedTTest(
	scoresA: ArrayLike<number>,
	scoresB: ArrayLike<number>,
	options: BayesianCorrelatedTTestOptions
): BayesianCorrelatedTTestResult;

export function correctedResampledTTest(
	scoresA: ArrayLike<number>,
	scoresB: ArrayLike<number>,
	options: CorrectedResampledTTestOptions
): CorrectedResampledTTestResult;
```

Validation, in this order; the first failure throws `TrainingError('invalid-request', message)` and the message names the parameter (`scoresA`, `scoresB`, `rope`, `testFraction`, `alternative` or `options`):

1. `options` is not a non-null object.
2. `scoresA` or `scoresB` is not a non-null object with a `length` that is a non-negative safe integer (strings and other primitives are rejected).
3. The lengths differ.
4. `n < 2`.
5. (Bayesian only) `rope` is not a finite number `>= 0`.
6. `testFraction` is not a finite number with `0 < testFraction < 1`.
7. (Corrected only) `alternative` is present and not one of the three strings.
8. For `i = 0 … n − 1`, `scoresA[i]` then `scoresB[i]`, a value that is not a finite `number`.
9. Any difference `scoresA[i] − scoresB[i]` that is not finite (overflow).

Shared computation, with `ρ = testFraction`:

1. `d[i] = scoresA[i] − scoresB[i]`.
2. `meanDifference = (d[0] + d[1] + … + d[n−1]) / n`, summed left to right.
3. If every `d[i] === d[0]`, the result is degenerate with `meanDifference = d[0]` and `scale = standardError = 0`.
4. Otherwise `s² = Σ (d[i] − meanDifference)² / (n − 1)`, summed left to right, and `scale = sqrt((1/n + ρ/(1 − ρ)) · s²)`. If `scale` is not finite, throw `TrainingError('numerical-failure', …)`. If `scale === 0` (underflow), use the degenerate rule.
5. `degreesOfFreedom = n − 1`. Let `F` be the Student-t CDF with `n − 1` degrees of freedom (`studentTCdf` below); `F(−∞) = 0` and `F(+∞) = 1`.
6. If any `F` evaluation used for a result returns `NaN`, throw `TrainingError('numerical-failure', …)` naming the Student-t evaluation. The arguments are never `NaN` at that point (the scale is finite and positive, and `±Infinity` arguments are handled), so `NaN` can only mean continued-fraction non-convergence.

Bayesian probabilities (non-degenerate): `probabilityLower = F((−rope − meanDifference) / scale)`, `probabilityHigher = F((meanDifference − rope) / scale)`, `probabilityEquivalent = rope === 0 ? 0 : Math.max(0, 1 - (probabilityLower + probabilityHigher))`. The parentheses are normative: the two tails are added first so that the value is bit-identical when A and B are swapped (see Technical decisions); `1 - probabilityLower - probabilityHigher` is not acceptable. Degenerate: `meanDifference < −rope` gives lower 1; `meanDifference > rope` gives higher 1; otherwise equivalent 1; the other two are 0.

Corrected test: `standardError = scale`. Non-degenerate `statistic = meanDifference / standardError`. Degenerate `statistic` is `0` when `meanDifference === 0`, `+Infinity` when positive and `−Infinity` when negative. `pValue` is `min(1, 2 · F(−|statistic|))` for `'two-sided'`, `F(statistic)` for `'less'` and `F(−statistic)` for `'greater'`.

`studentTCdf(t, ν)` (internal, `src/metrics/student-t.ts`, exported from that module only). The caller guarantees `ν` is a positive safe integer, and the function does not validate it beyond that contract.

1. `t` is `NaN`: return `NaN`. `t === +Infinity`: return 1. `t === −Infinity`: return 0. `t === 0` (including `−0`): return exactly 0.5.
2. Otherwise let `q = lowerTail(|t|, ν)` and return `t < 0 ? q : 1 − q`. All small probabilities are therefore direct lower-tail values, and `1 − q` is non-decreasing in `t` whenever `q` is non-increasing in `|t|`, because rounding is monotone.

`lowerTail(u, ν)` (module-private, `u > 0` finite) returns `q = ½ · I_x(a, b)` with `a = ν/2`, `b = ½`, `x = ν/(ν + u²)` and `y = 1 − x = u²/(ν + u²)`, formed so that neither `u²` overflow nor `1 − x` cancellation occurs:

- If `u ≤ √ν`: `w = (u·u)/ν`, `L = log1p(w)`, `x = 1/(1 + w)`, `y = w/(1 + w)`, `lnX = −L`, `lnY = ln w − L`. Using `log1p` keeps `a·lnX` accurate when `x` is near 1 and `a` is large; `ln x` of the rounded `x` would carry an absolute error of about 1e-16 that `a = ν/2` multiplies. If `u·u` underflows so that `w = 0`, then `lnY = −∞`, `front = 0` and the second branch below returns `q = ½`, the correctly rounded value.
- Otherwise `r = √ν / u`, `r2 = r·r`, `L = log1p(r2)`, `x = r2/(1 + r2)`, `y = 1/(1 + r2)`, `lnX = 2·ln r − L`, `lnY = −L`. This keeps `lnX` finite even when `r2` underflows, so `F(−1e300; 1)` is about `1/(π·1e300)`, not 0.
- `invB = 1/B(a, ½) = Γ(a + ½) / (Γ(a)·√π)`:
    - For `ν < 64`, by the exact-ratio recurrence: start at `a₀ = ½`, `invB = 1/π` for odd `ν`, or `a₀ = 1`, `invB = ½` for even `ν`; while `a₀ < a`, set `invB = invB · (a₀ + ½) / a₀` and `a₀ = a₀ + 1` (at most 31 steps).
    - For `ν ≥ 64`, by the asymptotic expansion of `Γ(a + ½)/Γ(a)` (DLMF 5.11.13 with exponents ½ and 0): `z = 1/a`, `S = c₇`, then for `k = 6, 5, …, 0` set `S = S·z + c_k`, and `invB = Math.sqrt(a / Math.PI) · S`, with `c₀ … c₇ = 1, −1/8, 1/128, 5/1024, −21/32768, −399/262144, 869/4194304, 39325/33554432` written as these literal fractions. Against an 80-digit evaluation of the recurrence, the truncation error is at most 1.9e-16 relative at `ν = 64` and falls as `a⁻⁸`; the double-precision series agrees with the recurrence to 4e-16 at `ν ∈ {64, 128, 1000}`. Replacing the recurrence above `ν = 64` removes its step-by-step rounding (7.5e-14 relative at `ν = 10^5` against 8.3e-15 for the series, at `t = −1.5`) and its O(ν) cost.
- `front = exp(a·lnX + b·lnY) · invB`.
- If `x < (a + 1)/(a + b + 2)`: `I = front · cf(a, b, x) / a`. Otherwise `I = 1 − front · cf(b, a, y) / b`. In the second branch the result is a moderate value (`q ≳ 0.04`; the switch lies between about `|t| = 1` for `ν = 1` and `|t| ≈ 1.75` for large `ν`), so the subtraction loses only absolute accuracy of about 1e-16.
- Return `q = ½ · I` clamped to `[0, ½]`; propagate `NaN` from `cf` unchanged.

`cf(p, r, z)` is the modified Lentz evaluation of the incomplete-beta continued fraction (Press et al., _Numerical Recipes_, 3rd ed., §6.4, `betacf`). Use `TINY = 1e-300`. As in _Numerical Recipes_, `TINY` guards the denominators before inversion: each denominator (the initial `1 − (p + r)·z/(p + 1)` and every `1 + α·d`) whose magnitude is below `TINY` is replaced by `TINY`, and only then is `d` set to its reciprocal; likewise each new `c` whose magnitude is below `TINY` is replaced by `TINY` before it is used. Start with `c = 1`, `D₀ = 1 − (p + r)·z/(p + 1)` (guarded), `d = 1/D₀` and `h = d`. For `m = 1, 2, …, maxIterations`:

- Apply the even step `α = m(r − m)z / ((p − 1 + 2m)(p + 2m))`, then `D = 1 + α·d` (guarded), `d = 1/D`, `c = 1 + α/c` (guarded), `h = h·d·c`.
- Apply the odd step `α = −(p + m)(p + r + m)z / ((p + 2m)(p + 1 + 2m))`, then `D = 1 + α·d` (guarded), `d = 1/D`, `c = 1 + α/c` (guarded), `Δ = d·c`, `h = h·Δ`.
- Stop and return `h` when `|Δ − 1| ≤ 1e-16`.

`maxIterations = 64 + ⌈8·√(ν/2)⌉`. Return `NaN` if the loop ends without converging.

#### Accuracy

Measured against the high-precision references described in §Codebase context; the public specification states the bounds column. Absolute error applies to `F` for either sign of `t` (for `t > 0`, `1 − q` adds at most one rounding of 1.1e-16). Relative error applies to the lower tail `q = F(−|t|)` while `q` is at least the smallest normal double (about 2.2e-308); in the subnormal range relative accuracy degrades as `exp` underflows.

| Degrees of freedom | Stated absolute bound | Measured absolute    | Stated relative bound (lower tail) | Measured relative    |
| ------------------ | --------------------- | -------------------- | ---------------------------------- | -------------------- |
| `ν ≤ 1000`         | 1e-14                 | 5.3e-15              | 3e-13                              | 1.3e-13              |
| `1000 < ν ≤ 10^4`  | 1e-13                 | 3.5e-14              | 2e-12                              | 8.7e-13              |
| `10^4 < ν ≤ 10^6`  | 1e-11                 | 2.4e-12              | 2e-10                              | 5.9e-11              |
| `ν > 10^6`         | none stated           | 8.6e-12 (`ν = 10^7`) | none stated                        | 3.8e-10 (`ν = 10^7`) |

The worst cases in every band lie just beyond the continued-fraction branch switch (`|t|` between about 1.6 and 2), and the residual error is attributed to cancellation in the leading continued-fraction denominators, which worsens as `ν` grows. It grows roughly in proportion to `ν`; for `ν > 10^6` the public specification says accuracy degrades with `ν` and gives the measured values at `ν = 10^7` as an indication only. Because `ν = n − 1` is the number of paired partition scores less one, the first band covers, for example, 100 repetitions of 10-fold cross-validation.

Monotonicity: `F` is non-decreasing on every tested grid (the T1 grids and 100 001-point grids over `[−50, 50]` listed in §Codebase context). It is not monotone at the resolution of single-ulp steps in `t`: rounding can make `F` step backwards by at most 2.0e-15 (measured over 8 002 consecutive steps of relative size 2.3e-16, one or two ulps, across the branch switch on both sides of zero for `ν ∈ {1, 2, 5, 9, 30, 101, 1000, 10001, 10^6}`), which is within the stated absolute bound. The public specification states monotonicity in these terms, not unconditionally.

Cost of `studentTCdf`: at most 31 multiplications for `invB` (none beyond the series for `ν ≥ 64`), and at most 85 continued-fraction iterations observed; about 0.4 µs per call at `ν = 10^6` in the prototype.

Cost of each public function: O(n) time and O(1) extra memory beyond the difference pass (the implementation may compute differences on the fly or in one `Float64Array`).

Correspondence with `baycomp` (documented in the public specification): `baycomp.CorrelatedTTest.probs(x = A, y = B, rope, runs)`, where `n / runs = 1 / testFraction`, returns `(p_left, p_rope, p_right) = (probabilityHigher, probabilityEquivalent, probabilityLower)` because `baycomp` forms `y − x`; with `rope = 0` it returns `(probabilityHigher, probabilityLower)`.

### Reference values

Inputs (decimal literals as written; `A1`/`B1` length 10, `A3`/`B3` length 15):

- `A1 = [0.82, 0.79, 0.85, 0.81, 0.84, 0.80, 0.83, 0.86, 0.78, 0.82]`
- `B1 = [0.80, 0.78, 0.81, 0.80, 0.82, 0.79, 0.80, 0.83, 0.79, 0.80]`
- `A3 = [0.71, 0.74, 0.69, 0.72, 0.70, 0.73, 0.68, 0.71, 0.75, 0.70, 0.72, 0.69, 0.74, 0.71, 0.70]`
- `B3 = [0.72, 0.73, 0.71, 0.73, 0.70, 0.74, 0.70, 0.72, 0.74, 0.72, 0.71, 0.71, 0.75, 0.72, 0.71]`
- `A4 = [0.9, 0.7]`, `B4 = [0.8, 0.75]`

Bayesian correlated t-test (assert probabilities, `meanDifference` and `scale` within 1e-12 absolute; `degreesOfFreedom` exactly):

| Case | Inputs | rope  | testFraction | probabilityLower      | probabilityEquivalent | probabilityHigher    | meanDifference       | scale                | dof |
| ---- | ------ | ----- | ------------ | --------------------- | --------------------- | -------------------- | -------------------- | -------------------- | --- |
| E1   | A1, B1 | 0.01  | 0.1          | 0.0009146600970000307 | 0.12135637999283277   | 0.8777289599101672   | 0.01799999999999997  | 0.006425258797689306 | 9   |
| E2   | A1, B1 | 0     | 0.1          | 0.010331922958398077  | 0 (exact)             | 0.989668077041602    | 0.01799999999999997  | 0.006425258797689306 | 9   |
| E3   | A3, B3 | 0.005 | 0.2          | 0.6850220557308223    | 0.2894922322808796    | 0.025485711988298076 | -0.008               | 0.00609058602231658  | 14  |
| E4   | A4, B4 | 0     | 0.5          | 0.4394811408381617    | 0 (exact)             | 0.5605188591618383   | 0.024999999999999967 | 0.1299038105676658   | 1   |
| E5   | A1, B1 | 0.01  | 0.3          | 0.011164281191310466  | 0.21462563443005556   | 0.774210084378634    | 0.01799999999999997  | 0.01016686182482476  | 9   |

Corrected resampled t-test (assert within 1e-12 absolute; `degreesOfFreedom` exactly; `standardError` equals the table's `scale`):

| Case | Inputs | testFraction | statistic           | two-sided            | less                | greater              |
| ---- | ------ | ------------ | ------------------- | -------------------- | ------------------- | -------------------- |
| N1   | A1, B1 | 0.1          | 2.801443578657602   | 0.020663845916796153 | 0.989668077041602   | 0.010331922958398077 |
| N3   | A3, B3 | 0.2          | -1.3135025054546665 | 0.21013337706845914  | 0.10506668853422957 | 0.8949333114657705   |
| N4   | A4, B4 | 0.5          | 0.19245008972987498 | 0.8789622816763234   | 0.5605188591618383  | 0.4394811408381617   |

Student-t CDF identities (assert within the stated absolute tolerance): `F(1; 1) = 0.75` (1e-15); `F(2; 2) = 0.5 + 1/√6` (1e-15); `F(−3; 4) = 0.5 + t(t² + 6) / (2 (t² + 4)^{3/2})` at `t = −3`, about `0.01997098403586` (1e-15); `F(1.5; 7) = 0.9113507565050151` (1e-12); `F(12.706204736174707; 1) = 0.975` (1e-12); `F(2.0422724563012373; 30) = 0.975` (1e-12); `F(0; ν) = 0.5` exactly for `ν ∈ {1, 2, 3, 10, 101}`; `F(−t; ν) + F(t; ν) = 1` within 1e-15 for `t ∈ {0.3, 2.1, 7.3, 40}` and `ν ∈ {1, 2, 5, 14, 30, 101}`.

## Specification changes

- [x] `specification/public-api/model-comparison.md` (new) — States the two functions, the types above, the validation order and error codes, the method and equations with citations (Corani & Benavoli 2015; Nadeau & Bengio 2003; Bouckaert & Frank 2004 for the k-fold use of the correction), orientation semantics, the zero-variance and `rope = 0` rules, the Student-t evaluation and accuracy (a §Numerical accuracy subsection: the CDF evaluates the lower tail directly through the regularised incomplete beta function and uses symmetry for the upper half. It states the stated-bound columns of this plan's §Accuracy table by degrees of freedom `n − 1`: for `n − 1 ≤ 1000`, every probability and p-value is accurate to 1e-14 absolute, and `probabilityLower`, a small `probabilityHigher` and every p-value below ½ are lower-tail values with relative accuracy of 3e-13 while they are normal doubles; the weaker bounds for `n − 1 ≤ 10^4` and `n − 1 ≤ 10^6`; and, beyond `10^6`, that accuracy degrades with `n − 1`, with the `10^7` measurements as an indication only. `probabilityEquivalent = max(0, 1 − (probabilityLower + probabilityHigher))` is accurate in absolute terms only and is exactly symmetric under swapping the two score sequences. `probabilityLower` and `probabilityHigher` are non-decreasing or non-increasing in `meanDifference`, and p-values in the statistic, on the tested grids; at single-ulp resolution rounding may reverse them by no more than the absolute bound `numerical-failure` is reserved for variance overflow and the defensive non-convergence path) and O(n) cost, how to derive `testFraction` and concatenate repeated runs from `crossValidate` results, the `baycomp` correspondence, and a registered `## Standalone example`.
- [x] `specification/README.md` §Public API — Adds the new document to the index.
- [x] `specification/public-api/metrics.md` — Adds a `## Comparing cross-validated models` section after §Cross-validation (fixed hyperparameters) that summarises both functions and links to the new document.
- [x] `specification/public-api/current-limitations.md` §Tuning and evaluation limits — States that comparison covers two models on one dataset only (no hierarchical multi-dataset model, signed-rank, sign or multiple-model tests), that `testFraction` is a single average share for uneven partitions, and that `crossValidate` has no built-in repetition.
- [x] `specification/internals/roadmap.md` §Model evaluation and selection — Records the two comparison tests as implemented.
- [x] `specification/internals/testing/unit-tests.md` §Inputs, metrics, and reusable datasets — Adds the model-comparison and Student-t test files and what they assert.

## Implementation tasks

### T1 — Internal Student-t CDF

- **Depends on:** None
- **Risk:** needs care — the lower tail must be evaluated directly (never as `½ + negative`), and the continued fraction with its `TINY` guards, the `log1p`-based and overflow-safe `x`/`y` formation, and the two-regime `1/B` must match §Interfaces and behaviour exactly.
- **Likely files:** `src/metrics/student-t.ts`, `src/metrics/student-t.test.ts`
- **Must not touch:** `src/metrics/index.ts` — the CDF stays internal; `index.ts`
- **Implementation:** Add `export function studentTCdf(t: number, degreesOfFreedom: number): number` exactly as §Interfaces and behaviour specifies: special values, symmetry with a directly evaluated lower tail `½·I_x(ν/2, ½)`, the two-branch `x`/`y` formation (with `log1p` in the `u ≤ √ν` branch), `1/B(ν/2, ½)` by the recurrence for `ν < 64` and the eight-term series for `ν ≥ 64`, the modified Lentz continued fraction with its `TINY` guards, constants and iteration cap, clamping, and `NaN` on non-convergence. The helpers stay module-private. The module has no runtime imports. TSDoc states the method, the positive-integer precondition and the `ν`-banded accuracy of §Accuracy, cites _Numerical Recipes_ §6.4 and DLMF 5.11.13, and carries the `@internal` tag so `tsconfig.build.json` (`stripInternal: true`) removes it from published declarations.
- **Acceptance criteria:**
    - [x] Every identity in §Reference values "Student-t CDF identities" holds at its tolerance.
    - [x] `F(+Infinity; ν) = 1`, `F(−Infinity; ν) = 0` and `F(NaN; ν)` is `NaN` for `ν ∈ {1, 2, 9}`; `F(−0; ν) === 0.5`.
    - [x] `F` is non-decreasing (each value `>=` its predecessor, no tolerance) and within `[0, 1]` over 200 evenly spaced sorted points in `[−50, 50]` (endpoints included) for `ν ∈ {1, 2, 3, 30, 101, 1000}`, and over 20 001 evenly spaced points in `[−50, 50]` for `ν ∈ {2, 30, 101}`.
    - [x] Lower-tail relative accuracy, `|F − ref| / ref ≤ 1e-12`, against stable closed forms: for `ν = 1`, `ref = Math.atan(1 / u) / Math.PI`; for `ν = 2`, `ref = 1 / (w · (w + u))` with `w = Math.sqrt(u·u + 2)`. Both use `t = −u` for `u ∈ {10, 1e3, 1e6}`. Also `F(−1e300; 1)` against `1 / (Math.PI · 1e300)` within relative 1e-12, so it must not be 0.
    - [x] Lower-tail fixed values within relative 1e-12: `F(−40; 30) = 6.86302259720321e-28`, `F(−10; 101) = 4.48683262010972e-17` and `F(−20; 14) = 5.37670027161562e-12`. These were computed from the independent tail series `F(−u; ν) = ½·|sin θ|·Σ_{k≥ν/2} b_k c^{2k}` (even `ν`) or `|sin θ|·cos θ·Σ_{k≥(ν−1)/2} a_k c^{2k} / π` (odd `ν`), and the prototype agrees to within 2.4e-14.
    - [x] Large-`ν` fixed values (from the 70-plus-digit references; prototype error in brackets): `F(−1.5; 100000) = 6.68087797614153e-2` within relative 3e-14 (8.3e-15); `F(−5; 1000) = 3.383628182324315e-7` within relative 3e-13 (5.2e-15); `F(−0.5; 1000000) = 3.085375937361857e-1` within absolute 1e-14 (1.1e-16); `F(−1.75; 10000) = 4.007449134371308e-2` within relative 2e-12 (2.1e-13); `F(−2; 1000000) = 2.27502669256596e-2` within relative 2e-10 (1.1e-11). The first and third fail with `ln x` in place of `log1p` (1.3e-11 relative and 2.8e-12 absolute), and the first fails with the recurrence in place of the series for `ν ≥ 64` (7.5e-14).
    - [x] For `ν ∈ {1, 2, 3, 10, 100, 1000, 100000}` and `t = −10^k`, `k = −6, −5.5, …, 6`, the result is finite, in `[0, 0.5]` and not `NaN`, so the continued fraction converges within its cap.
    - [x] The module source has no `import` statements (checked by reading its text, as in `partition-feasibility.test.ts#L346-365`).
- **Verification:** `bun test src/metrics/student-t.test.ts`; `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T11:49:07Z)

### T2 — Public comparison functions and their tests

- **Depends on:** T1
- **Risk:** needs care — validation order, degenerate rules and exact symmetry are contract details.
- **Likely files:** `src/metrics/model-comparison.ts`, `src/metrics/model-comparison.test.ts`, `src/metrics/index.ts`
- **Must not touch:** `src/training/`, `src/models/`, `index.ts` — `index.ts` already re-exports `./src/metrics`; training code and errors are imported, not changed.
- **Implementation:** Implement the declarations, validation order, shared computation, Bayesian probabilities and corrected test exactly as §Interfaces and behaviour specifies, importing `TrainingError` from `../training/errors` and `studentTCdf` from `./student-t`. Add `export * from './model-comparison';` to `src/metrics/index.ts`. TSDoc on both functions gives the equations, the orientation note, `@param`, `@returns`, `@throws {TrainingError}` (both codes) and an `@example` using `A1`/`B1`-style values.
- **Acceptance criteria:**
    - [x] Cases E1–E5 and N1, N3, N4 (all three alternatives) match §Reference values within 1e-12; `probabilityEquivalent` is exactly 0 in E2 and E4.
    - [x] For E1–E5 and 50 seeded random pairs (inline xorshift32, seed fixed in the test, `n` from 2 to 40, `rope` from 0 to 0.05, `testFraction` from 0.05 to 0.5) the three probabilities sum to 1 within 1e-12 and each lies in `[0, 1]`.
    - [x] Swap symmetry, compared with `===` (so `0` and `−0` are equal), on these inputs: E1–E5 with their `rope` and `testFraction`; N1, N3 and N4 with their `testFraction` and all three alternatives; the four zero-variance inputs below with their `rope`; and the 50 seeded random pairs of the previous criterion. Swapping A and B exactly swaps `probabilityLower` and `probabilityHigher`, exactly negates `meanDifference`, leaves `probabilityEquivalent`, `scale` and `degreesOfFreedom` exactly equal, exactly negates `statistic`, leaves the two-sided `pValue` exactly equal and exchanges the `'less'` and `'greater'` p-values exactly. (Prototype: no mismatch on E1–E5 or on 5 000 seeded random pairs with `probabilityEquivalent = max(0, 1 − (pL + pH))`; with `(1 − pL) − pH` it fails on E5 and on 2 250 of those pairs.)
    - [x] With the fixture `A1`, `B1` from §Reference values and `rope = 0.01`, `scale` strictly increases as `testFraction` goes 0.1 → 0.3 → 0.6. With `A1`, `B1` and `testFraction = 0.1`, `probabilityEquivalent` does not decrease as `rope` goes 0 → 0.005 → 0.01 → 0.05 (prototype: 0, 0.0339, 0.1214, 0.9996).
    - [x] Public monotonicity, no tolerance: for `A = A1.map((v) => v + k / 100)`, `k = −5 … 5` in increasing order, against `B1` with `rope = 0.01` and `testFraction = 0.1`, `probabilityLower` never increases and `probabilityHigher` never decreases. With the same inputs, the corrected test's `'greater'` `pValue` never increases and its `'less'` `pValue` never decreases. The smallest values, about 3.5e-7 for `probabilityLower` and 1.1e-6 for `'greater'` at `k = 5`, are strictly positive.
    - [x] Permuting the pairs (same permutation applied to A and B) changes no output by more than 1e-12.
    - [x] Zero variance with `A = [0.8, 0.8, 0.8]` and `testFraction = 0.2` (the corrected test takes no `rope`). Every row has `scale === 0`, `standardError === 0` and `degreesOfFreedom === 2`; every Bayesian value is finite; each listed value is asserted exactly (`===`):

        | Row | `B`                              | Bayesian `rope` | `meanDifference` sign                        | Lower / equivalent / higher | `statistic` | two-sided | `'less'` | `'greater'` |
        | --- | -------------------------------- | --------------- | -------------------------------------------- | --------------------------- | ----------- | --------- | -------- | ----------- |
        | Z1  | `[0.7, 0.7, 0.7]`                | 0.05            | positive (`0.8 − 0.7` = 0.10000000000000009) | 0 / 0 / 1                   | `+Infinity` | 0         | 1        | 0           |
        | Z2  | `[0.9, 0.9, 0.9]`                | 0.05            | negative (−0.09999999999999998)              | 1 / 0 / 0                   | `−Infinity` | 0         | 0        | 1           |
        | Z3  | `[0.78, 0.78, 0.78]`             | 0.05            | positive (0.020000000000000018)              | 0 / 1 / 0                   | `+Infinity` | 0         | 1        | 0           |
        | Z4  | `[0.8, 0.8, 0.8]` (equal to `A`) | 0               | zero                                         | 0 / 1 / 0                   | `0`         | 1         | 0.5      | 0.5         |

        Z3 shows that the Bayesian test applies the `rope` while the corrected test does not: the same positive difference is "equivalent" in one and an infinite statistic in the other.

    - [x] Each validation rule 1–9 throws `TrainingError` with code `invalid-request` and a message naming the parameter, including: `null` options; a string as scores; lengths 3 and 4; `n = 1` and `n = 0`; `rope` of `−0.01`, `NaN` and `Infinity`; `testFraction` of `0`, `1`, `−0.1`, `NaN`; `alternative: 'both'`; scores containing `NaN`, `Infinity` and a non-number value; and differences that overflow (`A = [1.7e308, −1.7e308]`, `B = [−1.7e308, 1.7e308]`). When several rules fail, the earliest in the order is reported (for example lengths 1 and 2 report the length mismatch).
    - [x] Finite differences whose variance overflows (`A = [1e308, −1e308]`, `B = [0, 0]`) throw `TrainingError` with code `numerical-failure`.
    - [x] Plain arrays, `Float64Array`, `Float32Array` and `{ length, 0: …, 1: … }` array-likes give the same result for the same values; inputs are unchanged afterwards; results survive `structuredClone`.
    - [x] With `globalThis.Worker` set to `undefined` (restored afterwards), both functions return results, and the runtime imports of `model-comparison.ts` read from its source text are exactly `['../training/errors', './student-t']` (type-only imports excluded).
- **Verification:** `bun test src/metrics/model-comparison.test.ts`; `bun test src/metrics/student-t.test.ts`; `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T11:50:56Z)

### T3 — Package surface verification

- **Depends on:** T2
- **Risk:** routine
- **Likely files:** `scripts/verify-public-package.ts`, `scripts/verify-public-package.test.ts`
- **Must not touch:** `src/` — verification only.
- **Implementation:** In `scripts/verify-public-package.ts`, add `"export * from './model-comparison'"` to `requiredDeclarations['src/metrics/index.d.ts']`, add a new `'src/metrics/model-comparison.d.ts'` entry requiring `bayesianCorrelatedTTest`, `correctedResampledTTest`, `BayesianCorrelatedTTestOptions`, `BayesianCorrelatedTTestResult`, `CorrectedResampledTTestOptions`, `CorrectedResampledTTestResult` and `TTestAlternative`, and add `studentTCdf` to `internalDeclarations` (the `@internal` tag from T1 keeps it out of `dist/src/metrics/student-t.d.ts`). In `scripts/verify-public-package.test.ts`, assert both functions are exported functions from the source entry point and `'studentTCdf' in publicApi` is `false`.
- **Acceptance criteria:**
    - [x] `bun run build` passes with the new required and forbidden names.
    - [x] The package test fails if either function is removed from the root export or if `studentTCdf` is exported (confirmed by reasoning about the assertions; do not commit a deliberately broken state).
- **Verification:** `bun run build`; `bun test scripts/verify-public-package.test.ts`
- **Progress:** [x] Completed (2026-11-21T11:51:20Z)

### T4 — Specification, guide and README

- **Depends on:** T2
- **Risk:** routine
- **Likely files:** `specification/public-api/model-comparison.md`, `specification/README.md`, `specification/public-api/metrics.md`, `specification/public-api/current-limitations.md`, `specification/internals/roadmap.md`, `specification/internals/testing/unit-tests.md`, `user-guide/evaluation.md`, `README.md`, `scripts/public-guide-examples.ts`
- **Must not touch:** `src/`, `specification/public-api/model-specifications/` — no model ID, option or metric in the catalogue changes.
- **Implementation:** Make every change listed under §Specification changes. In `user-guide/evaluation.md`, add a `## Comparing two cross-validated models` section after §Fixed options and shared diagnostics: run `crossValidate` twice with the same `folds`, `randomState` and `classLabels`, read `result.folds.map((fold) => fold.score)`, derive `testFraction` from `validationSampleCount`, call `bayesianCorrelatedTTest`, and explain orientation (for `mean-squared-error`, `probabilityLower` means A has lower error) and how to concatenate repeated runs with different `randomState` values in the same order for both models. In `README.md`, add a short `## Comparing models` section after §Fixed-option cross-validation with a standalone example on literal score arrays. Register the README section and the new specification's `## Standalone example` in `REGISTERED_GUIDE_EXAMPLES`; each registered fence must be a standalone module importing from `'web-ml'`. Both examples use the `A1`/`B1` fixture with `rope = 0.01` and `testFraction = 0.1` (case E1). Any result shown in a comment must be E1's value rounded to at most four significant figures, so the T2 E1 assertion checks the documented numbers at runtime. Write in British English.
- **Acceptance criteria:**
    - [x] Every §Specification changes item is ticked and agrees with the implemented declarations and behaviour.
    - [x] Registered examples type-check under the existing guide-example test. `scripts/verify-public-package.test.ts#L156-159` calls `compileGuideExamples` (`scripts/public-guide-examples.ts#L160-233`, `noEmit`), which compiles but does not execute them, and `bun run build` repeats the check against the package declarations. Their runtime behaviour is covered by T2's E1 case on the same inputs, and every result quoted in an example matches E1.
    - [x] Documentation names no consumer application and introduces no default `rope` or `testFraction`.
- **Verification:** `bun test`; `bun run typecheck`; `bun run format`; `bun run build`
- **Progress:** [x] Completed (2026-11-21T11:53:17Z)

## Verification and definition of done

- [x] All task acceptance criteria met.
- [x] Relevant verification commands from `AGENTS.md` pass with no new failures (`bun test`, `bun run typecheck`, `bun run build`).
- [x] Type-check, lint, formatting, and build checks pass.
- [x] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable (no UI; additive exports only).
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** The reference values are computed from the published formula in double precision by two independent methods, not by running `baycomp` (Python is not in the Verification Commands and `baycomp` is not installed). The `baycomp` correspondence was read from its source. A maintainer may cross-check E1–E5 offline with `baycomp`; a mismatch above 1e-9 would be an escalation, not an implementer fix. Owner: implementer records the outcome if run.
- **Non-blocking:** The correlation correction assumes partitions of roughly equal test share. For uneven partitions `testFraction` is a single average, which the specification documents as an approximation. Owner: T4.
- **Non-blocking:** The CDF's continued fraction needed at most 85 iterations, and `1/B` is O(1) in `ν` for `ν ≥ 64`. The `NaN` non-convergence path is defensive: it was never reached in the prototype scan, and the caller maps it to `numerical-failure`. Owner: T1/T2.
- **Non-blocking:** Accuracy for very large `ν` (more than 10^6 paired scores) is measured but not bounded; the residual error comes from cancellation in the leading continued-fraction denominators near the branch switch and grows roughly in proportion to `ν`. Removing it would need a different method for large parameters (for example a uniform asymptotic expansion), which is out of proportion to the use case: `ν = n − 1` counts paired partition scores. The public specification states the banded bounds instead. Owner: T1/T4.
- **Non-blocking:** `probabilityEquivalent` is `max(0, 1 − (probabilityLower + probabilityHigher))`, so a very small equivalence probability has absolute rather than relative accuracy. The specification states this. Computing it as a CDF difference would not remove the cancellation when both tails are near 1. Owner: T4.
- **Non-blocking:** The open `classifier-evaluation-outputs-baselines-and-curves` plan also edits `scripts/verify-public-package.ts`, `scripts/public-guide-examples.ts`, `specification/public-api/metrics.md`, `specification/public-api/current-limitations.md`, `specification/internals/roadmap.md`, `specification/internals/testing/unit-tests.md` and `user-guide/evaluation.md`. Edits are additive in separate sections; whichever lands second rebases. Owner: implementer.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC)           | Task | Agent (model)                   | Outcome / commands / evidence                                                                                                                                                                                                                                 |
| -------------------- | ---- | ------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| —                    | —    | —                               | Not started                                                                                                                                                                                                                                                   |
| 2026-11-21T11:49:07Z | T1   | Claude Code (claude-sonnet-5-5) | bun test src/metrics/student-t.test.ts 11 pass 0 fail; bun run typecheck clean; added src/metrics/student-t.ts and student-t.test.ts                                                                                                                          |
| 2026-11-21T11:50:56Z | T2   | Claude Code (claude-sonnet-5-5) | bun test src/metrics/model-comparison.test.ts 32 pass 0 fail; student-t 11 pass; bun run typecheck clean; added model-comparison.ts and test, export in src/metrics/index.ts                                                                                  |
| 2026-11-21T11:51:20Z | T3   | Claude Code (claude-sonnet-5-5) | bun run build passed with new required/forbidden names; bun test scripts/verify-public-package.test.ts 13 pass 0 fail; changed scripts/verify-public-package.ts and .test.ts                                                                                  |
| 2026-11-21T11:53:17Z | T4   | Claude Code (claude-sonnet-5-5) | bun test 604 pass 0 fail; bun run typecheck clean; bun run build passed (guide examples compile); prettier on touched docs; added model-comparison.md and updated README, metrics, limitations, roadmap, unit-tests, evaluation guide, guide-example registry |
| 2026-11-21T11:53:49Z | Implement | Claude Code (claude-sonnet-5-5) | Marked implemented |
| 2026-11-21T11:56:52Z | Review | Claude Code (claude-opus-5-5) | Closure audit direct fix (documentation only, no API, state or behaviour change): model-comparison.md §Method said `rope = 0` gives `probabilityEquivalent` exactly 0 without qualification, contradicting §Zero variance and the approved Technical decisions row; qualified it as "with a positive scale" and linked §Zero variance. Reran bun test scripts/verify-public-package.test.ts and bunx prettier --check on the edited document. Independent run before the fix: bun test 604 pass 0 fail; bun run typecheck clean; bun run build passed (guide examples compile, studentTCdf absent from declarations) |
| 2026-11-21T11:57:06Z | Review | Claude Code (claude-opus-5-5) | Closed: Independent closure audit: every T1-T4 criterion matched line by line against src/metrics/student-t.ts, model-comparison.ts and tests; bun test 604 pass 0 fail; bun run typecheck clean; bun run build passed (guide examples compile, studentTCdf absent from declarations and root exports); fingerprint matches; one doc-only review fix to model-comparison.md |

## Plan review history

| Reviewed (UTC)       | Agent (model)                 | Decision          | Findings                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    |
| -------------------- | ----------------------------- | ----------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-21T09:57:28Z | Claude Code (claude-opus-5-5) | changes-requested | MAJOR: T1 monotonicity criterion (non-decreasing over 200 points in [-50,50] for nu in {1,2,3,30}) cannot pass with the specified A&S 26.7.3-26.7.4 evaluation: 0.5 + (s/2)*S_even cancels in the lower tail, giving 0/5.55e-17/1.1e-16 noise (34 violations at nu=30 on a 200-point grid, 2 at nu=101; verified in Bun); specify a tail-accurate evaluation or a tolerance/range for the criterion and document lower-tail noise in public probabilities. MINOR: crossValidate fold order cited at cross-validate.ts#L224-227 (function signature) but comes from the sequential loop L457/L628/L705; T4 says registered examples compile and run but the guide test only type-checks (verify-public-package.test.ts#L156-159); T2 monotonicity criteria say with the same differences without naming the fixture. Verified: E1-E5, N1/N3/N4 and CDF identities reproduced to <=1.4e-16 by an independent incomplete-beta computation; baycomp correspondence, TrainingError codes, stripInternal, package checks and headings scout-verified; no runtime cycle via training/errors.                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       |
| 2026-11-21T10:14:37Z | Claude Code (claude-opus-5-5) | changes-requested | MAJOR: T2 swap criterion requires probabilityEquivalent exactly equal after swapping A and B, but the specified max(0, 1 - probabilityLower - probabilityHigher) evaluates (1 - pL) - pH, which is not commutative: a Bun prototype of the plan fails exact equality for E5 (2.2e-16) and 2128 of 5000 seeded random pairs; specify 1 - (probabilityLower + probabilityHigher) (exactly symmetric) or relax the criterion, and name the swap inputs. MINOR: public accuracy claims (about 1e-14 absolute, about 1e-13 relative lower tail) are unbounded in nu but fail for large nu against 90-digit decimal references (rel 1.3e-11 and abs 8.6e-13 at nu=1e5 t=-1.5; rel 2.2e-11 at nu=1e6 t=-5; abs 2.8e-12 at nu=1e6 t=-0.5) from ln(x) rounding times a=nu/2 and the O(nu) 1/B recurrence; bound the stated figures by nu or improve lnX (log1p) and invB. MINOR: public monotonicity statement is unconditional but F is non-monotone at ulp-scale steps (jumps up to 5e-14 near the CF branch switch at nu=1000; violations on 1e-16-relative grids for all nu); qualify as non-decreasing on the tested grids. MINOR: T2 zero-variance corrected-test criterion lists 3 statistics for 4 inputs (B=0.78 case also gives +Infinity). SUGGESTION: state that TINY replaces the denominator 1 + alpha*d before inversion (Numerical Recipes). Verified: T1 criteria, E1-E5, N1/N3/N4, CDF identities (<=3.3e-16), public monotonicity k=-5..5 (3.49e-7, 1.11e-6), zero-variance and overflow paths all reproduced with an independent Bun implementation; max CF iterations 58; scout-verified cross-validate.ts L457/L628-635/L705, TrainingErrorCode includes numerical-failure, stripInternal, verify-public-package checks, guide-example compile-only, headings. |
| 2026-11-21T10:33:18Z | Claude Code (claude-opus-5-5) | approved          | Approved revision 3. Independent Bun implementation of the specified CDF and functions passes every T1/T2 criterion: E1-E5, N1/N3/N4 within 2.2e-16, identities 3.3e-16, closed forms 2.4e-14 to 1e-300, all eight fixed tail values (worst 1.06e-11 at nu=1e6 against 2e-10), max 22 CF iterations, 0 swap mismatches on E/Z inputs and 5000 seeded pairs, Z1-Z4 and public monotonicity exact. Python decimal references reproduce the five large-nu values to every printed digit; eight-term DLMF 5.11.13 series truncation 1.9e-16 at nu=64; an even-nu sweep near the branch switch stays within the banded bounds (1.2e-13 rel nu<=1000, 7.0e-13 rel nu<=1e4). Scout-verified index.ts#L5, metrics/index.ts, TrainingError and both codes, type-only errors.ts imports (no cycle), partition-feasibility import test regex, cross-validate L102-134/L457/L628-635/L705, stripInternal, verify-public-package substring checks, compile-only guide examples, all cited headings. MINOR (non-blocking): unescaped pipes in the Technical decisions rows for the corrected test and Student-t CDF split the Markdown table (normative text is restated in Interfaces and behaviour); a missing close/semicolon before numerical-failure in the model-comparison.md Specification changes item. SUGGESTION: crossValidate scorers are a conditional type at cross-validate.ts#L60-61 (classifier vs regressor), not one union.                                                                                                                                                                                                                                                                                                                                           |

## Change log

| When (UTC)           | Change                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                       | Reason                                                            |
| -------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | ----------------------------------------------------------------- |
| 2026-11-21T08:42:43Z | Initial draft                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                | `specification/requests/2026-11-21-bayesian-correlated-t-test.md` |
| 2026-11-21T10:06:00Z | Review response. MAJOR: replaced the A&S 26.7.3–4 Student-t evaluation with symmetry around a directly evaluated lower tail ½·I_x(ν/2, ½) (modified Lentz continued fraction, overflow-safe x/y, exact 1/B recurrence); a Bun prototype outside the repository found no monotonicity violation on 200- and 100 001-point grids in [−50, 50] for 11 ν up to 10 001, lower-tail relative accuracy ≤ 3.1e-14 down to 1e-301, and every E/N/identity reference value within 2.3e-16 (unchanged); T1 gains monotonicity up to ν = 1000 and lower-tail accuracy criteria, T2 gains public monotonicity of probabilities and p-values, and the public specification gains §Numerical accuracy. MINOR: fold order now cites the single fold loop cross-validate.ts#L457-642 (push L628-635, `folds: results` L705); T4 states guide examples are type-checked only (verify-public-package.test.ts#L156-159) and ties them to the E1 runtime assertion; T2 monotonicity criteria name the A1/B1 fixture.                                                                                                                                                                                                                                                                                                                                                              | `changes-requested` review of 2026-11-21T09:57:28Z                |
| 2026-11-21T10:23:58Z | Second review response. MAJOR: `probabilityEquivalent = max(0, 1 − (probabilityLower + probabilityHigher))` with normative parentheses (new Technical decisions row); a Bun prototype found no swap mismatch on E1–E5 or 5 000 seeded random pairs, against 2 250 mismatches with `(1 − pL) − pH`; the T2 swap criterion now names its inputs and compares with `===`. MINOR (accuracy): the `u ≤ √ν` branch forms `lnX`/`lnY` from `log1p(u²/ν)`, and `1/B` uses an eight-term asymptotic series (DLMF 5.11.13) for `ν ≥ 64`, so its cost is O(1); against 866 high-precision references the measured worst errors are 5.3e-15 absolute / 1.3e-13 relative for `ν ≤ 1000`, 3.5e-14 / 8.7e-13 for `ν ≤ 10^4` and 2.4e-12 / 5.9e-11 for `ν ≤ 10^6` (previously 2.4e-14 / 4.8e-13, 1.2e-13 / 2.1e-12 and 1.8e-11 / 3.9e-10); new §Accuracy table states banded bounds, with none stated beyond `ν = 10^6`; T1 gains five large-`ν` fixed values. MINOR (monotonicity): stated as non-decreasing on the tested grids, with single-ulp reversals measured at no more than 2.0e-15 (previously 5.1e-14 at ν = 1000). MINOR (zero variance): T2 gives an explicit Z1–Z4 table of inputs and every expected output. SUGGESTION adopted: `TINY` replaces a small denominator before inversion, and a small `c`. E, N and identity values unchanged (within 3.4e-16). | `changes-requested` review of 2026-11-21T10:14:37Z                |
