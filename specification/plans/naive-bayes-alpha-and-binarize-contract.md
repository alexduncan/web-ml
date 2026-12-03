# Naive Bayes `forceAlpha` documentation and the BernoulliNB `binarize: null` contract

**Status:** ready-for-review | **Updated:** 2026-11-25T02:42:28Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-11-25T02:32:29Z
**Verified by:** — | **Verified:** — | **Verification:** pending
**Verified hash:** —
**Implementation verified by:** — | **Implementation verified:** —

## Goal

**Current behaviour:** Two Naive Bayes option contracts disagree with the code (all lines scout-verified on `main` at `96e2098`).

1. **`forceAlpha` TSDoc is wrong; the code is right.** `MultinomialNBOptions.forceAlpha` (`src/models/bayesian/types.ts` L41–45) and `BernoulliNBOptions.forceAlpha` (L83–87) say "If false and alpha is very close to zero, alpha will be set to 1e-10." Every fit site instead floors: `const effectiveAlpha = Math.max(this.alpha, this.forceAlpha ? 0 : 1e-10);` (`multinomial-nb.ts` L174, `bernoulli-nb.ts` L185), the engine fit `Math.max(bayesOptions.alpha ?? 1, bayesOptions.forceAlpha === false ? 1e-10 : 0)` (`src/training/training-engine.ts` L3481–3484) and the live-metric scorer (`src/models/bayesian/sufficient-statistics.ts` L106). So `alpha: 1e-5, forceAlpha: false` keeps `1e-5`, and only values below `1e-10` become `1e-10`. That is exactly scikit-learn's rule (`_BaseDiscreteNB._check_alpha`: when `force_alpha=False` and `alpha < 1e-10`, `alpha = np.maximum(alpha, 1e-10)`, with a warning; its documentation: "If False and alpha is less than 1e-10, it will set alpha to 1e-10"). web-ml emits no warning. `specification/public-api/hyperparameters.md` L378 and L397 already state the floor correctly; the user guides copy the wrong TSDoc (`user-guide/models/multinomial-nb.md` L95, `user-guide/models/bernoulli-nb.md` L96). No test pins the floor value (`sufficient-statistics.test.ts` L85–87 asserts only finiteness).
2. **`binarize: null` is documented as "no thresholding" but behaves as `binarize: 0`.** `BernoulliNBOptions.binarize` (`types.ts` L89–94) says "If null, input is presumed to already consist of binary vectors"; `hyperparameters.md` L398 says "null expects already-binary input"; `user-guide/models/bernoulli-nb.md` L97 repeats the TSDoc. The constructor discards `null`: `this.binarize = options.binarize ?? 0.0;` (`bernoulli-nb.ts` L77), so the field (L56, `number | null`) is never `null`, `getParams()` (L321) reports `0`, and `fromJSON` (L347–349, via the constructor) turns a stored `null` into `0`. The `null` branches in fit (L214, `this.binarize !== null ? val > this.binarize : val > 0`) and `featureTerm` (L448–451, same expression; used by `predict` L247, `predictProba` L276, `predictJointLogProba` L385 and `additiveScoreTerms` L409/L426) are unreachable. The training path keeps `null` (`training-engine.ts` L3288–3293 passes `request.options.binarize` through, `undefined` becoming `0`) but every consumer thresholds it at zero: worker accumulation `task.binarize === null ? value > 0 : value > task.binarize` (`src/training/worker-compute.ts` L976) and the live scorer (`sufficient-statistics.ts` L178, documented at L156 as "the existing positive rule"). The engine stores the raw options as the model's params (`training-engine.ts` L3539), so an engine-trained save can hold `null`, which restores as `0`. `specification/public-api/model-inspection.md` L90–91 documents the coercion ("The constructor maps `binarize: null` to `0`"), and the archived plan `archive/classifier-model-internals-and-explanations.md` L386 left the conflict for a separate fix. Non-binary input with `null` is therefore silently thresholded at zero instead of being treated as already binary.
3. **Constructor validation is weaker than the training API's.** The constructors check only `alpha < 0` (`'alpha must be non-negative.'`, `multinomial-nb.ts` L79–80, `bernoulli-nb.ts` L81–83), so `NaN` and `Infinity` alpha and a `NaN`/`±Infinity` `binarize` are accepted; the engine rejects them with `invalid-request` (`nonNegative` L6391–6394, `` `${name} must be a non-negative finite number.` ``; `'binarize must be finite or null.'` L6232–6234).

**Target behaviour:**

- `forceAlpha` is documented as the implemented, scikit-learn-matching floor: with `forceAlpha: false`, an `alpha` below `1e-10` is replaced by `1e-10` and any other value is used unchanged; with `true`, `alpha` is used exactly (including `0`). No code change; regression tests pin the floor on the direct and training paths of both models.
- `binarize: null` means "no thresholding: every feature value must already be `0` or `1`". The value `null` is kept on the model (`binarize`, `getParams()`, `toJSON`/`fromJSON`). Fitting, prediction and contributions with `null` map `1` to present and `0` (or `-0`) to absent, and reject any other value (`0.5`, `2`, `-1`, `NaN`, `±Infinity`) with one message on every path. A numeric threshold keeps today's rule (`value > binarize`), and the default stays `0`.
- Both constructors validate `alpha` as a finite non-negative number and BernoulliNB validates `binarize` as finite or `null`, with the engine's messages.

**Why:** The library's own contract in four places (TSDoc, hyperparameter reference, catalogue type, user guide) and scikit-learn both say `binarize=None` performs no thresholding. Silently thresholding at zero hides a data error (for example standardised or count features fed to a model declared to take indicators), whereas binary inputs need no threshold. Rejecting values that are not `0`/`1` is the only defined behaviour that keeps a Bernoulli likelihood valid: using raw values as counts (scikit-learn's undefined behaviour) can make a feature count exceed its class count and produce `NaN` log probabilities.

## Scope

**In scope**

- A shared internal indicator rule (`src/models/bayesian/bernoulli-indicator.ts`) used by BernoulliNB fit and `featureTerm`, worker accumulation and the live-metric scorer.
- Preserving `binarize: null` in the BernoulliNB constructor, field, `getParams`, `toJSON` and `fromJSON`.
- An engine-side check in the preprocessing path (`encodeTrainingRows`), beside the existing MultinomialNB non-negative check, so encoded non-binary values fail with `invalid-request` before any worker runs.
- Constructor validation of `alpha` (both models) and `binarize` (BernoulliNB), aligned with the training-API messages.
- `forceAlpha` and `binarize` TSDoc, specification, catalogue description and user-guide text; regression tests.

**Out of scope**

- Changing the `forceAlpha` arithmetic, default or adding a warning (the code already matches scikit-learn; a console warning would be a new runtime side effect for a documented option).
- The training-API error code for data errors found inside a compute worker. Such errors become `numerical-failure` through `normalizeError` (`training-engine.ts` L7217–7221), as the existing MultinomialNB negative-count check in the worker does (`worker-compute.ts` L971–973). Unifying worker data-validation codes is a separate cross-model change.
- Non-finite feature handling with a numeric threshold (`NaN > t` is `false`, so `NaN` counts as absent, as today). The non-preprocessing training path already rejects non-finite features in `ingest` (`validateFinite`).
- Per-feature thresholds, a tuning domain containing `null` (the tuning types already exclude it: `HyperparameterDomain<NonNullable<…>>`, `src/training/types.ts` L350–356), and scikit-learn differential cases (the reference harness runs only through `benchmark:sklearn` with Python, which is not a repository Verification Command; hand-computed unit values cover the rules).
- Everything owned by [`naive-bayes-probability-edge-cases`](archive/naive-bayes-probability-edge-cases.md): priors, the `1e-15` floor, log-space posteriors, JSON `-Infinity` decoding, `classPrior` rows and the `alpha: 0` persistence limitation.

**Constraints and invariants**

- **Binary data unchanged.** For inputs whose values are all `0` or `1`, a `binarize: null` model's statistics, `featureLogProb_`, `classLogPrior_`, `predict`, `predictProba`, `predictJointLogProba` and `additiveScoreTerms` are bit-for-bit equal to a `binarize: 0` model's, on the direct and the training path.
- **Numeric thresholds unchanged.** `binarize: t` (finite) keeps `value > t` everywhere; the default remains `0`.
- **Saved models.** States written by a direct fit before this change always hold a number (`0` for a requested `null`) and restore unchanged. Engine-trained states that hold `binarize: null` now restore as `null`, so prediction on non-binary rows throws instead of thresholding at zero; on binary rows results are identical. No state version is needed: `null` and numbers both already round-trip through JSON text.
- **One message.** Every rejection of a non-binary value under `null` uses the exported constant `BERNOULLI_BINARY_FEATURES_MESSAGE` (_Interfaces and behaviour_).
- **Browser-first strict TypeScript.** No `any`, no `@ts-ignore`; the new module is pure, page- and worker-safe, imports nothing, and is not re-exported from `src/models/bayesian/index.ts` (an `export *` barrel of the three models and `types.ts`).
- **Library vocabulary.** No consumer workflow shapes the option or its messages.
- **Sibling ordering.** This plan is implemented only after `naive-bayes-probability-edge-cases` has been implemented and landed; see _Risks and open questions_.

## Required reading

- `src/models/bayesian/types.ts` L34–94 — `alpha`, `forceAlpha` and `binarize` declarations and TSDoc.
- `src/models/bayesian/bernoulli-nb.ts` L56, L69–84 (constructor), L185, L210–219 (feature loop), L316–349 (`getParams`, `toJSON`, `fromJSON`), L433–451 (`validatedInput`, `featureTerm`).
- `src/models/bayesian/multinomial-nb.ts` L68–80 (constructor), L174, L206–209 (negative-count precedent).
- `src/training/worker-compute.ts` L941–992 (`naiveBayesStatistics`; Bernoulli branch L975–977).
- `src/models/bayesian/sufficient-statistics.ts` L150–185 (`scoreNaiveBayesRow`).
- `src/training/training-engine.ts` L3594–3636 (`encodeTrainingRows`, MultinomialNB check L3619–3622).
- `specification/public-api/hyperparameters.md` §MultinomialNB, §BernoulliNB (L370–405).

## Codebase context

Facts verified by `codebase-scout`, so downstream agents need not re-sweep the tree. Line numbers are on `main` at `96e2098`, before `naive-bayes-probability-edge-cases` lands; locate edits by the quoted code.

- **Relevant specifications:** `specification/public-api/hyperparameters.md` (L376–378 MultinomialNB `alpha`/`forceAlpha`, L396–398 BernoulliNB `alpha`/`forceAlpha`/`binarize`); `specification/public-api/model-inspection.md` L90–91 (BernoulliNB joint log-likelihood and the `null` → `0` sentence); `specification/public-api/current-limitations.md` L227–228 ("BernoulliNB consumes thresholded binary features"); `specification/public-api/model-specifications/models/bernoulli-nb.json` (`forceAlpha` L28–36, description L35 already correct; `binarize` L38–46, type `["number","null"]`, default `0`, description L45); `multinomial-nb.json` `forceAlpha` L28–36 (correct); `specification/internals/testing/unit-tests.md` L133–134 (MultinomialNB/BernoulliNB assertion inventory) and L370 (lists `forceAlpha` among options needing targeted coverage).
- **Relevant implementation:**
  - `src/models/bayesian/bernoulli-nb.ts` — field `readonly binarize: number | null;` L56; constructor L74–84 (`alpha ?? 1.0` L75, `forceAlpha ?? true` L76, `binarize ?? 0.0` L77, `if (this.alpha < 0) throw new Error('alpha must be non-negative.');` L81–83); `fitInternal` L152–239 (validation messages L166, L171, L178, L180–183; effective alpha L185; feature loop L210–219 with indicator at L214); `validatedInput` L433–446 (fitted state and column count only); `featureTerm` L448–451; `computeLogPosteriors` L453–461; `getParams` L316–322 (`binarize` L321); `toJSON` L330–342 stores `params: this.getParams()`; `fromJSON` L347–349 calls `new BernoulliNB(params)`.
  - `src/models/bayesian/multinomial-nb.ts` — constructor (`alpha ?? 1.0` L74, `forceAlpha ?? true` L75, alpha check L79–80); effective alpha L174; negative-count `Error('MultinomialNB requires non-negative feature values (counts).')` at fit L206–209 and in `featureTerm` L440.
  - `src/training/worker-compute.ts` — imports `scoreNaiveBayesRow` from `'../models/bayesian/sufficient-statistics'` (L2), so worker code already imports from `src/models/bayesian/`; `naiveBayesStatistics` L941–992 calls the scorer at L949–957 and accumulates Bernoulli counts at L975–977 (`const one = task.binarize === null ? value > 0 : value > task.binarize;`).
  - `src/models/bayesian/sufficient-statistics.ts` — `scoreNaiveBayesRow(scoring, features, row, columns, trueClass, binarize: number | null)` L165–172; Bernoulli branch L174–183, rule at L178; JSDoc L150–164 (L156 "or null for the existing positive rule").
  - `src/training/training-engine.ts` — task `binarize` L3288–3293 (passed at L3328); final model `params: options` L3539; `encodeTrainingRows` L3594 (`const options = request.preprocessing!;` L3596; MultinomialNB loop `if (request.algorithm === 'multinomial-nb') for (…) if (features[index]! < 0) throw invalid('MultinomialNB requires non-negative feature values (counts).');` L3619–3622; no `pca-pipeline` branch); validation L6223–6237; `nonNegative` L6391–6394; `invalid` L7211–7213 (`invalid-request`); `normalizeError` L7217–7221 (`numerical-failure` unless the message matches out-of-memory).
  - Worker error propagation (no change): worker runtime posts `{ type: 'error', message }` (`training-worker-runtime.ts` L181) → `WorkerComputationError` (`training-engine.ts` L5669) → no retry (L5418–5419) → `finishFailed(run, normalizeError(error))` (L314–316) → client rebuilds `TrainingError(code, message)` (`training-client.ts` L840–843). So a worker `Error` reaches the caller as `TrainingError('numerical-failure', <same message>)`.
  - Other `binarize` readers: `src/training/worker-protocol.ts` L81 (`readonly binarize: number | null;`), option allowlist `training-engine.ts` L6363; outside `src/`: `scripts/evaluation/catalogue.ts` L193–195 and `scripts/sklearn-reference/classifier-cases.ts` L95–96 (numeric values; unchanged), `demo/models.ts` L30, `user-guide/models/bernoulli-nb.md` L34 (`binarize: 0.0`). No hydration, Tuner, registry or explanation code reads it (`src/inspection/feature-contributions.ts` L94 delegates to `additiveScoreTerms`).
  - `scripts/verify-public-package.ts` — `internalDeclarations` (L202–242) has no Naive Bayes entries; the per-file map L76–81 lists `src/models/bayesian/bernoulli-nb.d.ts` members. Neither needs a change.
- **Tests and commands:**
  - `src/models/bayesian/bernoulli-nb.test.ts` — worker-client training L8–27 (`createTrainingClient().train`, `options: { alpha: 1, binarize: 2.5 }`); continuous threshold L53–69 (`binarize: 0.5`); unsmoothed events L96–116 (`{ alpha: 0, forceAlpha: true }` L103); bounds L118–120 (`alpha: -1`, bare `toThrow()`); prior length L122–125; predict before fit L127–139; JSON round trip L141–158; joint log-likelihood describe L160–239; `featureLogProb_`/`classLogPrior_` L241–278. File ends L279.
  - `src/models/bayesian/multinomial-nb.test.ts` — negatives L91, L94–104 (`toThrow('non-negative')`); alpha bounds L107–109 (bare `toThrow()`); `alpha: 0` L74–92.
  - `src/models/bayesian/sufficient-statistics.test.ts` — `forceAlpha` false asserts finiteness only (L73–88).
  - `src/training/worker-compute.test.ts` — imports `executeWorkerTask` (L4–10); `naive-bayes-stats` MultinomialNB task L212–222, `expect(Array.from(stats)).toEqual([1, 1, 1, 2, 0, 3]);` L223. No Bernoulli or negative-value case.
  - `src/training/tabular-training.test.ts` L385–399 — preprocessing path, MultinomialNB negative transformed value, `expect(codeOf(nb)).toBe('invalid-request');` L399.
  - No test asserts the alpha constructor message, a `binarize: null` model, the `1e-10` value or a `NaN`/`Infinity` option on a constructor.
  - Commands: `bun test <path>`, `bun run typecheck`, `bun test`, `bun run validate:model-specifications`, `bun test scripts/validate-model-specifications.test.ts`, `bun run format`, `bun run build` (root `AGENTS.md` Verification Commands). `bun run typecheck` excludes `*.test.ts`; test files are verified by `bun test`.
- **Web guidance:** None — no UI.
- **Visual reference:** None.
- **Domain skills:** None — no `.zig`, LIBSVM bridge, `*-wasm.ts` or WASM build change.
- **Assumptions requiring verification:** None.

## Technical decisions

| Decision                        | Chosen approach and rationale                                                                                                                                                                                                                                                                                                                               | Rejected alternative / trade-off                                                                                                                                                                                            |
| ------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `forceAlpha` docs vs code       | Fix the documentation. The four code sites use `max(alpha, 1e-10)`, which is scikit-learn's `force_alpha=False` rule; `hyperparameters.md` and the catalogue already say so. Only the TSDoc and the two user-guide rows are wrong.                                                                                                                          | Make the code replace any "small" alpha by `1e-10`: no defined threshold, diverges from scikit-learn and from the hyperparameter reference.                                                                                 |
| `forceAlpha` warning            | None. web-ml has no runtime warning channel for model options, and the documented, deterministic floor is the contract.                                                                                                                                                                                                                                     | `console.warn` as in scikit-learn: a new page-visible side effect, untestable through the public types.                                                                                                                     |
| Meaning of `binarize: null`     | No thresholding; values must be exactly `0` or `1` (`-0` counts as `0`); any other value throws. Matches the documented contract and scikit-learn's `binarize=None`, and is the only definition that keeps the Bernoulli likelihood valid for every input.                                                                                                  | (a) Keep `null` as an alias for `0` and correct the docs: discards a documented, scikit-learn-compatible option and silently hides data errors. (b) Use raw values as counts like scikit-learn: undefined, can yield `NaN`. |
| Where the rule lives            | New internal module `src/models/bayesian/bernoulli-indicator.ts` exporting `bernoulliIndicator` and `BERNOULLI_BINARY_FEATURES_MESSAGE`, called from the four sites. One rule, one message; each sibling-owned file changes by a one-line replacement plus an import.                                                                                       | Inline the rule at four sites (drift risk), or add it to `sufficient-statistics.ts` (a file the sibling plan edits more heavily).                                                                                           |
| Prediction with non-binary rows | `featureTerm` uses the same rule, so `predict`, `predictProba`, `predictJointLogProba`, `additiveScoreTerms` and `featureContributions` throw the message under `null`. Follows the MultinomialNB precedent (negative counts throw in its `featureTerm`, L440).                                                                                             | Extrapolate linearly as scikit-learn does at prediction: a score with no probabilistic meaning, inconsistent with fit.                                                                                                      |
| Training-API error code         | Preprocessing path: `invalid-request` from `encodeTrainingRows`, beside the MultinomialNB check. Raw path: the worker throws the message and the caller receives `numerical-failure`, exactly as for MultinomialNB negative counts today.                                                                                                                   | A new engine-wide pre-dispatch scan for raw rows: needs per-entry-point algorithm keying (train, tuning, pipelines) and duplicates the worker check; unifying worker data-error codes is a separate cross-model change.     |
| Constructor validation          | Both constructors: `if (!Number.isFinite(this.alpha) \|\| this.alpha < 0) throw new Error('alpha must be a non-negative finite number.');`. BernoulliNB: `if (this.binarize !== null && !Number.isFinite(this.binarize)) throw new Error('binarize must be finite or null.');`. Same text as the engine (L6393, L6233); no test asserts the old alpha text. | Keep the old alpha message: two messages for one rule.                                                                                                                                                                      |
| Persistence                     | Constructor stores `options.binarize === undefined ? 0 : options.binarize`; `getParams`, `toJSON` and `fromJSON` then carry `null` unchanged. Missing `binarize` in a saved state still restores `0`. No state version.                                                                                                                                     | A state version or migration: unnecessary, since both encodings already round-trip and old direct-fit saves hold numbers.                                                                                                   |
| Live-metric scorer              | `scoreNaiveBayesRow` uses `bernoulliIndicator`, so validation rows scored under `null` follow the same rule (a non-binary value fails the run as in accumulation) instead of a silent `> 0`.                                                                                                                                                                | Leave `> 0` in the scorer: a second, contradictory reading of `null` inside one run.                                                                                                                                        |

### Interfaces and behaviour

**New internal module `src/models/bayesian/bernoulli-indicator.ts`** (not re-exported; TSDoc on both exports):

```ts
/** Message for a feature value that is not 0 or 1 when `binarize` is `null`. */
export const BERNOULLI_BINARY_FEATURES_MESSAGE =
	'BernoulliNB with binarize: null requires every feature value to be 0 or 1.';

/**
 * Maps one feature value to Bernoulli presence.
 * A finite threshold returns `value > binarize`; `null` returns `true` for 1, `false` for 0 or -0.
 * @throws {Error} BERNOULLI_BINARY_FEATURES_MESSAGE when `binarize` is `null` and `value` is any other number (including NaN and ±Infinity).
 */
export function bernoulliIndicator(value: number, binarize: number | null): boolean;
```

Truth table: `binarize = 0.5`: `0.5 → false`, `0.51 → true`, `NaN → false`. `binarize = null`: `1 → true`, `0 → false`, `-0 → false`, `0.5`, `2`, `-1`, `NaN`, `Infinity` → throw.

**Call sites (each replaces the existing ternary):**

| Site                                                    | Today                                                        | After                                                                                                                                                                     |
| ------------------------------------------------------- | ------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `bernoulli-nb.ts` fit loop (L214)                       | `this.binarize !== null ? val > this.binarize : val > 0`     | `bernoulliIndicator(val, this.binarize)`                                                                                                                                  |
| `bernoulli-nb.ts` `featureTerm` (L448–451)              | `this.binarize !== null ? x > this.binarize : x > 0`         | `bernoulliIndicator(x, this.binarize)`                                                                                                                                    |
| `worker-compute.ts` Bernoulli accumulation (L976)       | `task.binarize === null ? value > 0 : value > task.binarize` | `bernoulliIndicator(value, task.binarize)`                                                                                                                                |
| `sufficient-statistics.ts` `scoreNaiveBayesRow` (L178)  | `binarize === null ? value > 0 : value > binarize`           | `bernoulliIndicator(value, binarize)`                                                                                                                                     |
| `training-engine.ts` `encodeTrainingRows` (after L3622) | — (no Bernoulli check)                                       | `invalid(BERNOULLI_BINARY_FEATURES_MESSAGE)` on any encoded value other than `0`/`1` when `request.algorithm === 'bernoulli-nb'` and `request.options?.binarize === null` |

**Caller-visible changes:**

| Surface                                                                                   | Before                                 | After                                                                                                |
| ----------------------------------------------------------------------------------------- | -------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `new BernoulliNB({ binarize: null }).binarize`, `getParams().binarize`, `toJSON().params` | `0`                                    | `null`                                                                                               |
| Direct fit / prediction / contributions with `null` and a value not `0`/`1`               | Thresholded at `> 0`                   | `Error(BERNOULLI_BINARY_FEATURES_MESSAGE)`                                                           |
| Training API with `null`, raw rows, a value not `0`/`1`                                   | Thresholded at `> 0`                   | `TrainingError('numerical-failure', BERNOULLI_BINARY_FEATURES_MESSAGE)`                              |
| Training API with `null`, `preprocessing`, an encoded value not `0`/`1`                   | Thresholded at `> 0`                   | `TrainingError('invalid-request', BERNOULLI_BINARY_FEATURES_MESSAGE)` before any worker              |
| Engine-trained save with `binarize: null`, restored with `fromJSON`                       | Restored as `0`                        | Restored as `null` (binary rows: same predictions; other rows: throw)                                |
| Constructor with `alpha` `NaN`/`±Infinity`, or `binarize` `NaN`/`±Infinity`               | Accepted                               | `Error('alpha must be a non-negative finite number.')` / `Error('binarize must be finite or null.')` |
| Constructor with negative `alpha`                                                         | `Error('alpha must be non-negative.')` | `Error('alpha must be a non-negative finite number.')`                                               |
| Any input of only `0`/`1` with `null`; any numeric `binarize`; `forceAlpha` arithmetic    | —                                      | Unchanged                                                                                            |

**`forceAlpha` wording (TSDoc, both option interfaces):** "When `false`, an `alpha` below `1e-10` is replaced by `1e-10` and any other value is used unchanged (scikit-learn's `force_alpha=False` rule, without its warning). When `true`, `alpha` is used exactly, so `0` gives unsmoothed estimates. Default: `true`."

**`binarize` wording (TSDoc):** "Threshold for mapping feature values to presence: a value strictly greater than `binarize` is present. `null` applies no threshold: every value must already be `0` or `1`, and any other value (including `NaN` and `±Infinity`) throws in fit, prediction and contributions. Must be finite or `null`. Default: `0`."

**Hand-computed fixtures** (rows `[[0], [1]]` for BernoulliNB, `[[1, 0], [0, 1]]` for MultinomialNB, labels `['a', 'b']`): class `a`'s log probability for the feature it never shows (BernoulliNB `featureLogProb_[0][0]`, MultinomialNB `featureLogProb_[0][1]`) is `log(α_eff / (1 + 2 α_eff))` for both models.

| `alpha` | `forceAlpha` | `α_eff` | expected value (`Math.log(α_eff / (1 + 2 * α_eff))`) |
| ------- | ------------ | ------- | ---------------------------------------------------- |
| `0`     | `false`      | `1e-10` | ≈ `-23.0258509`                                      |
| `1e-12` | `false`      | `1e-10` | ≈ `-23.0258509`                                      |
| `1e-12` | `true`       | `1e-12` | ≈ `-27.6310211`                                      |
| `1e-5`  | `false`      | `1e-5`  | ≈ `-11.5129455`                                      |

Assertions compute the expected value with the formula and compare with absolute tolerance `1e-9`.

## Specification changes

- [ ] `specification/public-api/hyperparameters.md` §BernoulliNB `binarize` row (L398) — Range "Any finite number or `null`"; Notes: "A number maps strictly greater values to one. `null` applies no threshold: values must be `0` or `1`; any other value fails (direct fit and prediction: `Error`; training API: `invalid-request` when encoded by `preprocessing`, otherwise `numerical-failure`)." The `forceAlpha` rows (L378, L397) are already correct and unchanged.
- [ ] `specification/public-api/model-inspection.md` BernoulliNB bullet (L90–91) — the indicator is "`x_j` present (`x_j > binarize`, or `x_j = 1` when `binarize` is `null`)", and the sentence "The constructor maps `binarize: null` to `0`, and contributions follow that implemented behaviour." becomes "With `binarize: null`, a value other than 0 or 1 throws."
- [ ] `specification/public-api/current-limitations.md` §Naive Bayes feature semantics (L227–228) — "BernoulliNB consumes thresholded binary features" becomes "BernoulliNB thresholds features at `binarize`, or with `binarize: null` requires values of 0 or 1".
- [ ] `specification/public-api/model-specifications/models/bernoulli-nb.json` `binarize` description (L45) — "Threshold above which a feature value counts as present; null applies no threshold and requires values of 0 or 1." No schema, type or default change.
- [ ] `specification/internals/testing/unit-tests.md` — MultinomialNB row (L133) adds "`forceAlpha` floor values and constructor finiteness"; BernoulliNB row (L134) adds "`binarize: null` preservation, binary-only rejection on direct, worker, scorer and preprocessing paths, `forceAlpha` floor values"; L370 drops `forceAlpha` from the options still needing targeted coverage.
- [ ] `user-guide/models/bernoulli-nb.md` (L96–97) and `user-guide/models/multinomial-nb.md` (L95) — `forceAlpha` and `binarize` rows use the TSDoc wording above.

## Implementation tasks

### T1 — Shared indicator rule, preserved `null`, constructor validation and TSDoc on the direct models

- **Depends on:** None
- **Risk:** needs care — caller-visible behaviour change for `binarize: null` with non-binary data; the files are also edited by the sibling plan.
- **Likely files:** `src/models/bayesian/bernoulli-indicator.ts`, `src/models/bayesian/bernoulli-indicator.test.ts`, `src/models/bayesian/bernoulli-nb.ts`, `src/models/bayesian/multinomial-nb.ts`, `src/models/bayesian/types.ts`, `src/models/bayesian/bernoulli-nb.test.ts`, `src/models/bayesian/multinomial-nb.test.ts`
- **Must not touch:** `src/models/bayesian/index.ts` — the new module stays internal, `src/models/bayesian/gaussian-nb.ts`, `src/training/` — engine and worker changes are T2, `specification/plans/naive-bayes-probability-edge-cases.md`
- **Implementation:**
  - Precondition: `naive-bayes-probability-edge-cases` is implemented and landed (sibling-ordering rule under _Risks and open questions_); locate every edit by the quoted code.
  - Create `bernoulli-indicator.ts` exactly as in _Interfaces and behaviour_ (no imports; `if` statements, not a ternary). Check `value === 1` → `true`, `value === 0` → `false` (`-0 === 0`), otherwise throw, when `binarize === null`; otherwise return `value > binarize`.
  - `bernoulli-nb.ts`: constructor stores `options.binarize === undefined ? 0 : options.binarize` (`0`, not `0.0`, is fine); add the two validation statements from _Technical decisions_ (alpha replaces the existing `alpha < 0` check; binarize after it). Replace the fit-loop ternary (L214) and the `featureTerm` ternary (L448–451) with `bernoulliIndicator(…)`. Add the field TSDoc on `binarize` (L56) using the `binarize` wording; add `@throws {Error}` for the binary rule to the TSDoc of `fitInternal`, `predict`, `predictProba`, `predictJointLogProba` and `additiveScoreTerms` (and any other public method that calls `featureTerm` after the sibling plan, such as `predictLogProba` and `unsupportedRows`). Do not change any other statement in these methods.
  - `multinomial-nb.ts`: replace the constructor's `alpha < 0` check with the finite non-negative check; nothing else.
  - `types.ts`: replace only the `forceAlpha` TSDoc blocks of `MultinomialNBOptions` and `BernoulliNBOptions` and the `binarize` TSDoc block with the wordings above. Declarations are unchanged.
  - Tests (append new `test` blocks; edit an existing test only where named):
    - `bernoulli-indicator.test.ts`: the full truth table, and that the thrown message equals `BERNOULLI_BINARY_FEATURES_MESSAGE`.
    - `bernoulli-nb.test.ts`: (a) `new BernoulliNB({ binarize: null })` has `binarize === null` and `getParams().binarize === null`; `new BernoulliNB()` and `new BernoulliNB({})` have `0`. (b) On X `[[0, 1], [1, 0], [1, 1], [0, 0], [1, 1]]`, y `['a', 'b', 'a', 'b', 'a']`, a `null` model and a `binarize: 0` model have `toEqual` `featureLogProb_`, `classLogPrior_`, `predictProba(X)`, `predictJointLogProba(X)` and `predict(X)`. (c) `fromJSON(JSON.parse(JSON.stringify(nullModel)))` keeps `binarize === null` and the same `predictProba(X)`; a state whose `params` omit `binarize` restores `0`. (d) Fitting `null` on X containing each of `0.5`, `2`, `-1`, `NaN` throws `BERNOULLI_BINARY_FEATURES_MESSAGE`; a fitted `null` model throws it from `predict`, `predictProba`, `predictJointLogProba` and `additiveScoreTerms` on `[[0.5, 0]]`. (e) The constructor throws `'binarize must be finite or null.'` for `NaN`, `Infinity`, `-Infinity`, and `'alpha must be a non-negative finite number.'` for `-1`, `NaN`, `Infinity`. (f) The four `forceAlpha` fixture rows on BernoulliNB `featureLogProb_[0][0]` (read through the same accessor as the test at L241–278).
    - `multinomial-nb.test.ts`: the four `forceAlpha` fixture rows on `featureLogProb_[0][1]`; the alpha constructor message for `-1`, `NaN`, `Infinity`.
- **Acceptance criteria:**
  - [ ] `bernoulliIndicator` follows the truth table, and every rejection carries `BERNOULLI_BINARY_FEATURES_MESSAGE`.
  - [ ] A `binarize: null` BernoulliNB keeps `null` through the field, `getParams`, `toJSON` and `fromJSON` (JSON text), and on 0/1 data equals a `binarize: 0` model exactly (fixture (b)).
  - [ ] With `null`, fit and every listed prediction method throw the message for `0.5`, `2`, `-1` and `NaN`; the existing numeric-threshold tests (L8–27, L53–69) pass unchanged.
  - [ ] Both constructors reject non-finite and negative `alpha`, and BernoulliNB rejects non-finite `binarize`, with the engine's messages.
  - [ ] Both models produce the four `forceAlpha` fixture values within `1e-9`.
  - [ ] The `forceAlpha` and `binarize` TSDoc in `types.ts` match the wording above; `src/models/bayesian/index.ts` is unchanged.
- **Verification:** `bun test src/models/bayesian/bernoulli-indicator.test.ts`; `bun test src/models/bayesian/bernoulli-nb.test.ts`; `bun test src/models/bayesian/multinomial-nb.test.ts`; `bun run typecheck`.
- **Progress:** [ ] Not started

### T2 — Training path: worker accumulation, live scorer and preprocessing check

- **Depends on:** T1
- **Risk:** needs care — worker and engine files shared with the sibling plan; error codes differ by path by design.
- **Likely files:** `src/training/worker-compute.ts`, `src/models/bayesian/sufficient-statistics.ts`, `src/training/training-engine.ts`, `src/training/worker-compute.test.ts`, `src/models/bayesian/sufficient-statistics.test.ts`, `src/training/tabular-training.test.ts`, `src/models/bayesian/bernoulli-nb.test.ts`, `src/models/bayesian/multinomial-nb.test.ts`
- **Must not touch:** `src/training/worker-protocol.ts` — `binarize: number | null` already carries `null`, `src/training/training-engine.test.ts` — the sibling plan owns its Naive Bayes cases, `src/models/bayesian/index.ts`, `src/models/bayesian/bernoulli-indicator.ts` — settled in T1
- **Implementation:**
  - `worker-compute.ts`: import `bernoulliIndicator` from `'../models/bayesian/bernoulli-indicator'` and replace the Bernoulli ternary (L976) with it.
  - `sufficient-statistics.ts`: import it and replace the ternary in `scoreNaiveBayesRow` (L178); update the JSDoc phrase "or null for the existing positive rule" (L156) to "or null for already-binary values (any other value throws)". No other change in this file.
  - `training-engine.ts` `encodeTrainingRows`: import `BERNOULLI_BINARY_FEATURES_MESSAGE`; directly after the MultinomialNB loop (L3619–3622) add `if (request.algorithm === 'bernoulli-nb' && request.options?.binarize === null)` with a loop over the encoded `features` that throws `invalid(BERNOULLI_BINARY_FEATURES_MESSAGE)` for any value that is neither `0` nor `1`. Task construction (L3288–3293), final model build and validation are unchanged.
  - Tests:
    - `worker-compute.test.ts`: two `naive-bayes-stats` tasks built like the MultinomialNB task at L212–222 but with `algorithm: 'bernoulli-nb'` — with `binarize: null` and features of only 0/1, the statistics equal those of the same task with `binarize: 0`; with a feature value `2` and `binarize: null`, the call fails with `BERNOULLI_BINARY_FEATURES_MESSAGE` (asserted the same way the L212–223 call obtains its result: synchronous `toThrow` or `rejects.toThrow`).
    - `sufficient-statistics.test.ts`: for a Bernoulli scoring built as in L73–112, `scoreNaiveBayesRow(…, null)` on a row containing `0.5` throws the message, and on a 0/1 row equals the result with `binarize` `0`.
    - `tabular-training.test.ts`: beside L385–399, the same preprocessing request with `algorithm: 'bernoulli-nb'` and `options: { binarize: null }` fails with code `invalid-request` and the message; with `options` omitted it trains.
    - `bernoulli-nb.test.ts` (training client, as at L8–27): with `binarize: null`, 0/1 training rows yield a model whose `binarize` is `null` and whose `predictProba` equals a direct `null` fit within `1e-12`; rows containing `2` reject with `TrainingError` code `numerical-failure` and the message. For both `bernoulli-nb.test.ts` and `multinomial-nb.test.ts`, the `alpha: 0, forceAlpha: false` fixture trained through the client gives the `1e-10` row value within `1e-9` (engine floor at `training-engine.ts` L3481–3484).
- **Acceptance criteria:**
  - [ ] On 0/1 data, worker statistics, scorer results and client-trained predictions with `binarize: null` equal those with `binarize: 0`.
  - [ ] A non-binary value under `null` fails: worker task and scorer with the message, training client with `numerical-failure` and the message, preprocessing request with `invalid-request` and the message.
  - [ ] Client-trained `binarize: null` models keep `binarize === null`.
  - [ ] Client-trained MultinomialNB and BernoulliNB apply the `1e-10` floor for `alpha: 0, forceAlpha: false`.
  - [ ] No inline indicator ternary remains: manual check `grep -rnE "binarize (===|!==) null \?" src` prints nothing (the helper uses `if` statements).
- **Verification:** `bun test src/training/worker-compute.test.ts`; `bun test src/models/bayesian/sufficient-statistics.test.ts`; `bun test src/training/tabular-training.test.ts`; `bun test src/models/bayesian/bernoulli-nb.test.ts`; `bun test src/models/bayesian/multinomial-nb.test.ts`; `bun run typecheck`.
- **Progress:** [ ] Not started

### T3 — Specification, catalogue, user guide and full verification

- **Depends on:** T2
- **Risk:** routine
- **Likely files:** `specification/public-api/hyperparameters.md`, `specification/public-api/model-inspection.md`, `specification/public-api/current-limitations.md`, `specification/public-api/model-specifications/models/bernoulli-nb.json`, `specification/internals/testing/unit-tests.md`, `user-guide/models/bernoulli-nb.md`, `user-guide/models/multinomial-nb.md`
- **Must not touch:** `src/`, `specification/public-api/model-specifications/index.json` — no model ID, option or default changes, `specification/plans/naive-bayes-probability-edge-cases.md`
- **Implementation:** Apply every item under _Specification changes_, editing only the named rows and sentences (other cells of the same tables belong to the sibling plan). Keep table alignment with `bun run format`.
- **Acceptance criteria:**
  - [ ] Every _Specification changes_ item is ticked, and the TSDoc, hyperparameter row, catalogue description, model-inspection bullet, limitation sentence and both user-guide rows state the same `binarize` and `forceAlpha` rules.
  - [ ] No document still says that `binarize: null` maps to `0` or that `forceAlpha: false` sets any "very close to zero" alpha to `1e-10`.
  - [ ] Model-specification validation, formatting, the full test suite and the build pass.
- **Verification:** `bun run validate:model-specifications`; `bun test scripts/validate-model-specifications.test.ts`; `bun run format`; `bun run typecheck`; `bun test`; `bun run build`.
- **Progress:** [ ] Not started

## Verification and definition of done

- [ ] All task acceptance criteria met.
- [ ] Relevant verification commands from `AGENTS.md` pass with no new failures.
- [ ] Type-check, lint, formatting, and build checks pass.
- [ ] Accessibility (WCAG 2.2 AA), privacy/security, and contract-compatibility checks completed where applicable.
- [ ] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [ ] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** (1) **Sibling ordering and merge rule.** [`naive-bayes-probability-edge-cases`](archive/naive-bayes-probability-edge-cases.md) (`ready`) edits `bernoulli-nb.ts`, `multinomial-nb.ts`, `types.ts`, `sufficient-statistics.ts`, `training-engine.ts`, the BernoulliNB/MultinomialNB tests, `hyperparameters.md` L355–408, `model-inspection.md`, `current-limitations.md`, `unit-tests.md` L132–134, both user guides and the model-specification JSON. Rule: implement this plan only after that plan is `implemented` and landed, and re-locate every edit here by the quoted code or named row, not by line number. This plan touches only: the `forceAlpha`/`binarize` TSDoc blocks and the `binarize` field TSDoc; the constructor `binarize` assignment and `alpha` check; the two indicator ternaries; the `@throws` lines of methods that call `featureTerm`; one line each in `worker-compute.ts` and `sufficient-statistics.ts` (plus its L156 phrase); one new block in `encodeTrainingRows`; the named documentation rows/sentences; and appended tests. If the sibling has moved `featureTerm` or the fit loop, apply the rule in the function that maps a raw feature value to Bernoulli presence. If the sibling is abandoned, this plan can run first unchanged, since its edits are line-disjoint from the sibling's approved tasks. (2) **Behaviour change for `binarize: null` with non-binary data** (direct fits, training API and restored engine-trained saves now fail instead of thresholding at zero). Mitigation: the documented contract already promised binary input; migration is to pass `binarize: 0` to keep the old behaviour; release notes. Owner: maintainer. (3) **Different training-API codes by path** (`invalid-request` with `preprocessing`, `numerical-failure` from the worker on raw rows), mirroring MultinomialNB negative counts; documented in `hyperparameters.md`. Owner: a future cross-model worker-error plan. (4) The constructor's negative-alpha message text changes; no test or document quotes the old text.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| ---------- | ---- | ------------- | ----------------------------- |
| —          | —    | —             | Not started                   |

## Plan review history

| Reviewed (UTC) | Agent (model) | Decision | Findings |
| -------------- | ------------- | -------- | -------- |

## Change log

| When (UTC)           | Change        | Reason                                                                                                                      |
| -------------------- | ------------- | --------------------------------------------------------------------------------------------------------------------------- |
| 2026-11-25T02:32:29Z | Initial draft | Pre-existing defect found by independent reviewers: `forceAlpha` TSDoc contradicts the floor, `binarize: null` coerced to 0 |
