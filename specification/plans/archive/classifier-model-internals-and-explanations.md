# Classifier model internals, additive contributions and permutation importance

**Status:** archived | **Updated:** 2026-11-21T12:30:24Z
**Authors:** Claude Code (claude-opus-5-5) | **Created:** 2026-11-21T08:47:24Z
**Verified by:** Claude Code (claude-opus-5-5) | **Verified:** 2026-11-21T10:18:11Z | **Verification:** approved
**Verified hash:** sha256:654a2cc6513afff083aaaddeaa3e1ca3150504e265abe57e11d92d949b722187
**Implementation verified by:** Claude Code (claude-opus-5-5) | **Implementation verified:** 2026-11-21T12:30:24Z

## Goal

**Current behaviour:** Fitted classifiers expose only part of what they learned. `DecisionTreeClassifier` keeps its tree as private nested `TreeNode` objects that hold normalised leaf probabilities but no node sample counts, class counts or impurity. It exposes `maxDepth_` (the realised depth, root at 0), `nodeCount_` (all nodes), `nFeaturesIn_` and `classes_`, and has no leaf or path query. `BernoulliNB` keeps `featureLogProb` private, and neither `BernoulliNB` nor `MultinomialNB` exposes its class log prior. No Naive Bayes model returns its joint log-likelihood. `LogisticRegression` returns probabilities but not its linear score; its WASM prediction kernel applies the sigmoid internally. The MLP estimators record only the training objective, so callers cannot monitor held-out loss. The library has no additive per-feature explanation and no model-agnostic permutation importance.

**Target behaviour:** Callers can read a fitted decision tree's full structure with per-node statistics, find the leaf and root-to-leaf path for any row, and read mean-decrease-in-impurity importances. Naive Bayes models expose their class log priors, Bernoulli presence log probabilities and joint log-likelihood. Logistic regression exposes its linear decision function. `featureContributions` decomposes Naive Bayes joint log-likelihoods and logistic-regression linear scores exactly into a base term plus one term per input column. The MLP estimators accept an opt-in `validationFraction` and report a per-epoch validation loss and its best epoch. `permutationImportance` measures, for any fitted classifier or regressor, how much a cross-validation score falls when each input column is shuffled.

**Why:** Inspecting a fitted model is basic to debugging, teaching and auditing. These are standard estimator inspection capabilities with exact, model-faithful definitions. Without them callers re-implement each model's likelihood or traversal and drift from the library's own arithmetic.

## Scope

**In scope**

- `DecisionTreeClassifier`: per-node sample counts, class counts and impurity recorded at fit time in both fit paths and carried in portable state; public `tree_`, `nLeaves_`, `featureImportances_`, `apply(X)` and `decisionPath(X)`; documentation that `maxDepth_` is the realised depth.
- `MultinomialNB` and `BernoulliNB`: public `classLogPrior_`. `BernoulliNB`: public `featureLogProb_`. All three Naive Bayes models: `predictJointLogProba(X)`.
- `LogisticRegression`: `decisionFunction(X)`.
- New standalone `featureContributions(model, X)` for `GaussianNB`, `MultinomialNB`, `BernoulliNB` and `LogisticRegression`.
- `MLPClassifier` and `MLPRegressor`: opt-in `validationFraction`, public `validationLossCurve_` and `bestEpoch_`, in the worker path, the direct model fit path and portable state.
- New standalone asynchronous `permutationImportance(model, data, options)` for fitted classifiers and regressors with the fixed cross-validation scorers.
- Root exports, package declaration checks, model JSON for the tree and MLP estimators, specifications and user guide.

**Out of scope**

- MLP `earlyStopping`, `nIterNoChange`, best-weight restoration and L2 `alpha`. The fitted MLP keeps its final weights; `tol` keeps monitoring the training objective only. These remain listed limitations.
- `LogisticRegression.predictLogProba`. Callers can take the logarithm of `predictProba`, and OvR multiclass probabilities are independent sigmoids rather than a normalised distribution.
- `DecisionTreeRegressor` structure and contributions for SVC, KNN, MLP or trees. Multiclass SVC `decisionFunction` stays pairwise one-vs-one.
- Fitted-model delivery from cross-validation, holdout or nested runs. The separately requested fitted-model hook (`specification/requests/2026-11-21-nested-tuning-trials-fitted-model-hook-and-robust-trial-reports.md` §3) and the `holdoutValidate` entry point in [`classifier-evaluation-outputs-baselines-and-curves.md`](classifier-evaluation-outputs-baselines-and-curves.md) supply fitted models; this plan only defines what callers can read from one and does not change those entry points.
- Mapping one-hot encoded columns back to source columns. Contributions and importances are per model input column; callers use `featureNamesOut` from tabular preprocessing where present.
- Validation-loss progress events, changes to `TrainingLossItem`, worker task kinds or the worker protocol.
- Fixing the `BernoulliNB` `binarize: null` documentation/code conflict (see Risks).
- Any UI, chart or rendering. WCAG 2.2 AA is inapplicable to this data API.

**Constraints and invariants**

- Prediction, inspection and `featureContributions` stay synchronous. `permutationImportance` runs on the calling thread using synchronous `predict`, yields to the event loop between evaluations and never starts a training worker.
- Existing predictions, probabilities, public attributes, option defaults, portable-state readers and training results must not change numerically when the new options are absent. With `validationFraction` absent or `null` the MLP fit is byte-for-byte the current fit. Both tree split searches (direct `findBestSplit`/`computeImpurity` and worker `treeSplitCandidates`/`classImpurityFromStats`) stay unchanged. The only change to an existing method's observable behaviour is that `LogisticRegression.predict` and `predictProba` given a matrix with the wrong column count throw the explicit column-count `Error` of § Logistic regression instead of a backend error; valid inputs are unaffected.
- New result arrays are freshly allocated ordinary typed arrays owned by the caller; getters return copies on every access. Inputs are never mutated or retained. Native WASM pointers and borrowed views stay private.
- Public declarations use web-ml structural types (`MatrixLike`, `VectorLike`, `NumericTensor`, `ClassificationLabel`, typed arrays). No `any`, `@ts-ignore` or plain `number[]` for matrix math in new internals beyond the existing row-array `MatrixLike` form.
- Every new public function, method and getter has TSDoc with `@param`, `@returns`, `@throws` and an executable `@example`; preserve existing TSDoc and equations.
- All new APIs are stable public API. No part is marked experimental: layouts follow established estimator-inspection conventions and are fully specified below.

## Required reading

- `specification/VISION.md` and `specification/ARCHITECTURE.md` § Source organization, Component responsibilities and Architectural invariants.
- `specification/public-api/hyperparameters.md` § MLPClassifier, MLPRegressor, DecisionTreeClassifier, GaussianNB, MultinomialNB, BernoulliNB and LogisticRegression.
- `specification/public-api/current-limitations.md` lines 201–226 (logistic regression, MLP and tree limitations) and lines 307–317 (persistence).
- `specification/public-api/model-specifications/README.md` (update policy) and `schema.json` `metric` definition.
- `specification/public-api/metrics.md` § Cross-validation (fixed scorer semantics) and `specification/public-api/stratified-partitions.md` § Holdout.
- `specification/internals/worker-training.md` § Algorithm integration checklist and § Compute workers and backend boundary.
- `specification/internals/testing/unit-tests.md` § Estimators and dimensionality reduction.

## Codebase context

Facts verified by `codebase-scout`, so downstream agents need not re-sweep the tree.

- **Relevant specifications:** `specification/public-api/current-limitations.md` L209–215 records the MLP's lack of validation monitoring; L216–226 the tree limits; L307–317 that model persistence interfaces are uneven and several `fromJSON()` implementations cast without schema validation. No public specification documents tree `toJSON`/`fromJSON` as a persistence contract. `hyperparameters.md` L214–284 hold the MLP and tree tables; L258 wrongly lists "convergence tolerance" as unsupported for `MLPRegressor` although `tol` is documented at L253. `model-specifications/models/mlp-classifier.json` L118 says the loss is recorded "after each optimizer update", but both fit paths record the loss before the update.
- **Tree split algorithms (re-verified for revision 2):** Both fit paths implement the same split search. Direct `findBestSplit` (`decision-tree-classifier.ts` L433–517) sorts each feature, takes midpoints `value/2 + next/2` (L502) between distinct neighbours (L477), checks `minSamplesLeaf` in the scan (L478), computes gain `parent − (L/n)·Lᵢ − (R/n)·Rᵢ` (L494–497) and keeps the first maximum with strict `>` (L498), so the lower feature, then lower threshold, wins ties; stops are pure node (L397), `maxDepth` (L398), `minSamplesSplit` (L399) and `minImpurityDecrease` (L411); no feature subsampling or RNG. Worker `buildNode` (`training-engine.ts` L2731–2878) scans each feature wholly in one `treeSplitCandidates` task (`worker-compute.ts` L853–1038; midpoint L970, gain L1026, strict `>` L1027; L2749–2750), reduces with the same lower-feature-then-lower-threshold tie order (L2809–2821) and stops at L2799, L2822 and post-hoc `minSamplesLeaf` L2831. Only floating-point evaluation differs: direct parent entropy uses numpy-ts `np.log2` (L519–541), the worker `Math.log2` (`classImpurity` L1040–1065, `classImpurityFromStats` L1071–1087, neither exported), and gain grouping differs. No test compares the two paths. DecisionTreeClassifier has no public `fit`; `fitInternal` (L148–189) is `@internal` (L145–147) and tests train through `createTrainingClient().train` (`decision-tree-classifier.test.ts` L28–45). Every model's existing column check throws plain `Error('X has N features, but <Model> is expecting M features.')`: tree L207–209 and L264–266.
- **PCA pipeline:** `src/models/dimensionality-reduction/pca-pipeline.ts` `PCAPipeline.fromJSON` (L139) rebuilds its estimator through each model's `fromJSON`, including `DecisionTreeClassifier.fromJSON(state)` (L175–176) and the MLP models (L171–174); the pipeline exposes `classes_` (L107) but no estimator getter. No `pca-pipeline.test.ts` exists; tree-in-pipeline coverage is `src/training/training-client.test.ts` L457–478 (asserts `metrics.task` only) and `src/training/model-evaluation.test.ts` L320–340.
- **Decision tree:** `src/models/trees/decision-tree-classifier.ts` — `TreeNode` L19–27 (`isLeaf`, `prediction?`, `probabilities?: number[]`, `featureIndex?`, `threshold?`, `left?`, `right?`, children nested, not indexed); fields L70–74 (`root`, `classes`, `nFeatures`, `depth`, `nodes` as a count); `classes_` L112–113 returns `readonly ClassificationLabel[]` sorted (numbers numerically, otherwise `String(a).localeCompare(String(b))`); `maxDepth_` L119–121 returns realised `depth` (root 0); `nodeCount_` L126–128 counts every node; `nFeaturesIn_` L133. Routing is `x <= threshold` → left (L242), so `NaN` goes right. Prediction is mask-based numpy-ts traversal (`predictMaskedIndex` L227–248, `predictMaskedProba` L279–302); there is no per-row leaf traversal. `toJSON` L345–355 returns `{ params, classes, nFeatures, depth, nodes, root, ...decisionThresholdState(this) }`; `fromJSON` L360–374 casts `state.root as TreeNode`. Direct fit: `buildTree` L380–430 (pre-order, left before right; leaf probabilities from `np.bincount` / `nSamples` L390–391); `computeImpurity` L519–541 uses `np.log2` for `entropy`/`log_loss`. Options in `src/models/trees/types.ts` L8–23.
- **Tree worker path:** `src/training/training-engine.ts` `trainDecisionTree` L2680–2903; `buildNode` L2737–2877 increments `nodeCount` on entry (L2737), tracks `achievedDepth` (L2738), has `rows = nodeTargets.length` (L2739) and node `classCounts = stats.subarray(0, classCount)` (L2757–2759); leaf returns at L2800–2802, L2823–2825, L2832–2834, internal return L2860–2877; `modelState` L2881–2889; result `iterations: nodeCount` L2900. Node impurity is not computed for the node itself. `src/training/worker-compute.ts` `classImpurity` L1040–1065 (gini `1 - Σp²`; any other criterion `-Σ p·log2 p`) and `classImpurityFromStats` L1071–1087. Hydration: `src/training/hydrate.ts` L117–118 `DecisionTreeClassifier.fromJSON(result.modelState)`. Backend is TypeScript only (`specification/internals/model-backends.md` L32–33).
- **Naive Bayes:** `src/models/bayesian/`. Storage is private row-major `number[][]` (K×p) plus `number[]`; getters wrap numpy-ts `array()` as `NumericTensor`. `gaussian-nb.ts`: `priors` L52, `varSmoothing` L53, getters `theta_` L86, `var_` L93, `classPrior_` L100; JLL in `computeLogPosteriors` L353–370 is `log(classPriors[c] + 1e-15)` plus Σⱼ `-0.5*Math.log(2*Math.PI*v) - (x-mu)*(x-mu)/(2*v)` (L356, L364); priors are used unnormalised (L177). `multinomial-nb.ts`: `alpha` L55, `fitPrior` L57, `classPrior` L58; getters `classCount_` L94, `featureCount_` L101, `featureLogProb_` L108; prior L174–179 is `classPrior ?? (fitPrior ? n_c/n : 1/K)` stored as `log(prior + 1e-15)`; JLL L366–377 `classLogPrior[c] + Σ x·featureLogProb[c][j]`, negative `x` throws. `bernoulli-nb.ts`: `binarize` L56 (constructor `options.binarize ?? 0.0` L77), private `featureLogProb` and `negFeatureLogProb` L63, getters `classCount_` L96, `featureCount_` L103; presence is `x > binarize` (L180, L366); `featureLogProb = log((N_cj + α)/(N_c + 2α))`, `negFeatureLogProb = log(1 - p)` (L195–197); JLL L359–367. No shared JLL helper exists. Each model already checks the column count in `predict` and `predictProba` with plain `Error('X has N features, but <Model> is expecting M features.')`: GaussianNB L222–230 and L259–267, MultinomialNB L230–238 and L267–275, BernoulliNB L218–226 and L255–263. No shared column-check helper exists in `src/core/`; each model inlines its own.
- **Logistic regression:** `src/models/linear/logistic-regression.ts` — `multiClass?: 'ovr'` only; `multiLabel?: boolean` (L60–61, field L123); `coef_` L212–214 (`[p]` binary, `[K, p]` otherwise), `intercept_` L219–220 (`[1]` or `[K]`); `predictProba` L393–403; `predictProbabilities` L416–439 uses `outputs = multiLabel || K > 2 ? K : 1` and the WASM kernel (sigmoid applied inside) or TS `sigmoid(matvec/matmul + bias)`; `predict` L448–481 throws for `multiLabel`, uses `thresholdedPrediction` when a decision threshold is set, argmax with strict `>` for K > 2, and `p >= this.threshold` for binary. `predictProbabilities` has **no** column-count check: the WASM path only asserts `assertLength(weights.length, outputs*columns, 'weights')` (`logistic-regression-wasm.ts` L131), which throws `Error('LogisticRegression weights buffer does not match its dimensions.')` (L264–266), and the TypeScript fallback (L436–438) relies on numpy-ts shape errors. Unfitted models throw plain `Error('Model has not been trained yet. Train with createTrainingClient().train(...) first.')` (L657–663). SVC's `decisionFunction(X: MatrixLike): NumericTensor` (`support-vector-classifier.ts` L220) returns a 2-D tensor, `[n, 1]` for binary.
- **MLP:** `src/models/neural-networks/_base.ts` options L32–57 (no validation option), fields L75–86 (`lossCurve_: number[]`, `nIter_`, `coefs_`, `intercepts_`), `fitMatrix` L133–167 (pre-update loss pushed at L154–155, `nIter_` L161, stop `tol > 0 && |prev - curr| <= tol` L162), `toJSON` L200–208; `mlp-classifier.ts` `fitInternal` L96–113, `fromJSON` L177–197; `mlp-regressor.ts` `fitInternal` L64–68, `fromJSON` L102–118. Worker `trainMlp` in `training-engine.ts` L4266–4394 dispatches `mlp-gradient` tasks over contiguous shards (`featureShard`/`targetShard` L6466–6472 return `subarray` ranges; shard `{start, rows}` L168–171) with `totalRows`, reduces with divisor `sampleCount` (classifier) or `sampleCount*targetCount` (regressor) (L4332–4335), takes `loss = reduced[count]` (L4365), pushes history (L4372), stops at L4382. `worker-compute.ts` `mlpGradient` L1212–1308 returns the unnormalised loss sum as the last element (binary/multiclass cross-entropy, squared error without ½). Options are validated on the orchestrator in `validateAlgorithmOptions` (`training-engine.ts` L5438, MLP L5551–5575, allowed keys L5736–5750). `hydrate.ts` L185–206 and `mlpState` L338–350 hydrate MLP state. Re-verified for revision 2: the constructor (`_base.ts` L90–123) throws plain `Error` for invalid options; `learningRate` must be > 0 (L99); `tol: 0` is allowed and disables the stop (L110, L162); `maxIter` exists (L52, L113); there is no `shuffle` option and `fitMatrix` is full-batch. Direct losses: binary `−Σ[y·log p + (1−y)·log(1−p)]/N` with clip `1e-15` (`mlp-classifier.ts` L217–245), multiclass `logLoss` (`src/metrics/probability.ts` L128, divided by rows), regressor `meanSquaredError` (`mlp-regressor.ts` L120–122); direct optimizers `updateParameters` (SGD, `_base.ts` L311–343) and `updateAdamParameters` (L345–416). Worker initialisation `initializeMlp` (`worker-compute.ts` L1196–1210) uses the same seeded LCG as `_base.ts` L423–427; worker Adam is `adamUpdate` (`worker-compute.ts` L1402); partial gradients are summed in shard order (L1438–1443). The worker shard count is `workerCount` (`training-engine.ts` L6457–6464) = `min(4, hardwareConcurrency − 1, ceil(n/1024))`, so the worker summation order, and hence `lossCurve_`, can differ between runtimes with different `hardwareConcurrency`. The two paths have separate optimizers and reductions, and no test compares them or asserts that two seeded fits are identical (MLP tests only assert a decreasing loss, `mlp-classifier.test.ts` L65–67). `MLPClassifier.predictProba` (L121–131) reuses the training `forwardPass` (`_base.ts` L241–271), binary returning `[1−p, p]`. `MLPRegressor.predict` (L77–79) returns `[n, T]`, wrapping a 1-D target as `[n, 1]` (L142–150), so multi-output regression yields `[n, T]` predictions.
- **Partitions and errors:** `src/training/partitions.ts` — `createRandom(seed): () => number` L20–28 (xorshift32), `shuffle(values: number[], random)` L43–48 (in-place Fisher–Yates), `stratifiedTrainTestSplit(targets: Float64Array, { testRatio, randomState? })` L51–104 returning ascending `trainIndices`/`testIndices: Uint32Array` and throwing `TrainingError` for single-row classes; all `@internal`. Models already import training helpers (`linear-regression-wasm.ts` L1–2, SVM `adapter.ts` L4); no model imports `partitions`. `createAbortError()` `src/training/errors.ts` L51–53 returns a `DOMException` named `AbortError`.
- **Scorers and types:** Fixed CV scoring `CrossValidationScoring` (`src/training/cross-validate.ts` L60–61) is `'accuracy' | 'f1'` for classifiers and `'r2' | 'mean-squared-error'` for regressors; `'f1'` is binary F1 with `positiveLabel: labels[1]` (L538–541), where `labels` (L389–397) comes from `resolveClassLabels` (`src/training/cross-validation.ts` L767–793): the configured `classLabels`, otherwise the integer codes `0…max(targets)`, not the model's `classes_`; MSE is a positive error (L601). Fixed CV rejects a prediction count different from the row count for classification (L528–529) and regression (L580–581) with `invalid('Invalid prediction count.')`, a `TrainingError('invalid-request', …)` (L289–291), so multi-output regressors are rejected there. `src/types.ts`: `MatrixLike` L58, `VectorLike` L64–65, `ClassificationLabel = string | number | boolean` L71, `Regressor.predict(X): NumericTensor` L109–127, `Classifier` L133–171 (`classes_`, `predict(X): ClassificationLabel[]`, `predictProba?`). `src/core/array-inputs.ts` `to2DArray(input: MatrixLike)` L23–29.
- **Exports and packaging:** root `index.ts` L1–12 (`export *`), `src/training/index.ts`, `src/metrics/index.ts` L1–17, `src/models/bayesian/index.ts`; `scripts/verify-public-package.ts` `requiredDeclarations` L49–118 and `internalDeclarations` L127–163 (must not appear in `dist/**/*.d.ts`; includes `selectSingleLabelScore`).
- **Model JSON:** `decision-tree-classifier.json` metrics `node-count` → `nodeCount_`, `tree-depth` → `maxDepth_`; `mlp-classifier.json` metrics `training-loss` → `lossCurve_` (`training-history`), `iterations` → `nIter_`; NB and LR JSON have `"metrics": []`. `schema.json` `metric` requires `id, name, kind, surface, accessor, valueType, description`; `valueType` includes `number`, `number-array`, `numeric-tensor`.
- **Tests and commands:** `src/models/trees/decision-tree-classifier.test.ts`, `src/models/bayesian/*-nb.test.ts`, `src/models/linear/logistic-regression.test.ts`, `src/models/neural-networks/mlp-{classifier,regressor}.test.ts` (use `createTrainingClient` with `test/setup.ts` harness), `src/training/worker-compute.test.ts`, `src/training/partitions.test.ts`; fixtures in `test/datasets/` (`training-data.ts`, `iris.ts`, `split.ts`). Focused runs use `bun test <path>`. No product test baseline was run during planning.
- **Web guidance:** None. Conventions follow scikit-learn's `tree_`, `apply`, `decision_path`, `feature_importances_`, `class_log_prior_`, `feature_log_prob_`, `predict_joint_log_proba`, `decision_function`, `validation_fraction` and `sklearn.inspection.permutation_importance`; the exact rules below govern.
- **Visual reference:** None.
- **Domain skills:** `zig-wasm-memory-audit` applied to the logistic-regression change. No `.zig` kernel, LIBSVM bridge, `*-wasm.ts` wrapper, ABI version or WASM build script changes. The new column check runs in `logistic-regression.ts` before dispatch to either backend, so a mismatched matrix is rejected before any linear-memory allocation or copy; the wrapper's weights-length assertion stays as a second guard. `decisionFunction` and `additiveScoreTerms` read the model's own TypeScript-owned weights and never touch WASM memory, so no pointer or borrowed view crosses a boundary.
- **Assumptions requiring verification:** None.

## Technical decisions

| Decision | Chosen approach and rationale | Rejected alternative / trade-off |
| --- | --- | --- |
| Plan shape | One plan with independent tasks per model family. The capabilities share exports, documentation and the inspection module, and each task is separately verifiable. | Separate plans would duplicate the export, packaging and documentation tasks and serialise reviews of one request. |
| Tree node statistics | Record `samples`, `classCounts` (on the sorted `classes_` axis) and `impurity` on every `TreeNode` at fit time in both fit paths. Counts cannot be recovered from stored normalised probabilities. | Deriving statistics after hydration from training data would need the data and is impossible for hydrated models. |
| Tree node order | Public node index is pre-order depth-first, left child before right, root 0. It matches the existing build order and common tree-inspection conventions. A private flat index is built once on fit or `fromJSON`. | Breadth-first order would differ from build order and require renumbering. |
| Tree layout | `tree_` returns parallel typed arrays (one entry per node, class counts row-major). Typed arrays pre-size and transfer cheaply. | An array of frozen node records allocates per node and is harder to transfer. |
| Legacy tree state | `fromJSON` accepts a state without node statistics. Prediction, `apply`, `decisionPath` and `nLeaves_` work. `tree_` and `featureImportances_` throw a documented `Error` asking for a refit. | Rejecting legacy states would break existing callers' stored states for no prediction benefit. |
| Impurity units | Gini, or entropy in bits (`log2`) for `entropy` and `log_loss`, the units both split searches use. | Natural-log entropy would disagree with the split-gain arithmetic the tree used. |
| Recorded node impurity | One new pure `@internal` kernel `nodeImpurity` in `src/models/trees/node-impurity.ts` computes the stored `impurity` from a node's integer class counts, and both fit paths call it. Equal counts therefore give bit-identical stored impurity in either path. The split searches are not touched, so existing trees and predictions cannot change. | Rewriting both split searches onto one kernel would make the paths agree on gains too, but could flip near-tied splits and change existing trees. Reusing each path's own impurity routine would leave the stored values agreeing only within rounding. |
| Tree cross-path equivalence | Required only where it is provable: on a fixture with no tied or near-tied splits, worker and direct fits give identical structure, thresholds, counts and (by the shared kernel) impurity. Ties are broken identically by both paths, but gains are computed with different floating-point grouping, so equality on near-ties is not promised and is documented. | Promising identical trees on every input is false today: rounding differences in gains can pick different splits on near-ties. |
| MLP cross-path behaviour | Require repeatability within one path and runtime, and prove each path's validation value is that path's own training objective evaluated on the validation rows (§ MLP validation loss). Do not require worker and direct curves to agree: they use separate optimizers and reductions, and the worker summation order depends on its shard count. | Establishing worker/direct MLP parity would mean rewriting one optimizer and reduction onto the other's arithmetic, an unrequested change to an existing fit path. |
| LR column check | Add an explicit check with the message format every other classifier already uses, applied in `predictProbabilities` (so `predict` and `predictProba`), `decisionFunction` and `additiveScoreTerms` before any backend call. | Checking only in the new methods would leave `predictProba` throwing a misleading WASM weights-buffer error or numpy-ts shape error for the same input. |
| Multi-output regressors in permutation importance | Reject with `RangeError` when `predict` returns other than one value per row, after one baseline `predict` call. Fixed CV, whose scorer definitions this API adopts, rejects the same case. | Averaging per-output scores is well defined for MSE but needs a per-output averaging choice for `r2` (uniform or variance-weighted) that fixed CV does not make; it can be requested separately. |
| Additive score terms | Each of the four models gains one `@internal` method `additiveScoreTerms(X): Float64Array` in the contribution layout, and its private score routine evaluates every term with the same expression, accumulating from the base term in ascending column order. `predict`, `predictProba`, `predictJointLogProba`, `decisionFunction` and `featureContributions` therefore agree bit for bit, while prediction never allocates the term array. `stripInternal` keeps the method out of published declarations. | Separate summations would only agree within tolerance; reading private state from `src/inspection/` would break encapsulation. |
| LR linear score | Compute `intercept_k + Σⱼ coef_kj·x_j` in TypeScript Float64 loops in ascending `j`, which `featureContributions` mirrors exactly. Shape `[n, 1]` binary, `[n, K]` otherwise, as with SVC. | Changing the WASM kernel to return pre-sigmoid scores would touch the native ABI for a cheap O(npK) computation. |
| Contributions API | One standalone `featureContributions` with a flat `rows × columns × (1 + p)` Float64 layout and explicit column labels. | Per-model methods would scatter one explanation contract over four classes. |
| MLP validation split | Classifiers use `stratifiedTrainTestSplit`; regressors use a seeded Fisher–Yates shuffle. Both are seeded from `randomState ?? 0`, so the split is reproducible even when weight initialisation is not. | An unseeded split would make `validationLossCurve_` irreproducible under a fixed seed. |
| MLP validation loss | Gather training and validation rows into contiguous buffers; at each epoch dispatch the existing `mlp-gradient` task on validation shards with the same pre-update parameters and discard gradients. | A new forward-only task kind would change the worker protocol; validation rows are a fraction of the data, so the extra backward cost is bounded. |
| MLP fitted weights | Keep the final weights and the existing training-loss `tol` stop. `bestEpoch_` is informational. | Best-weight restoration needs `earlyStopping`/patience semantics (deferred). |
| Permutation importance scorers | The fixed cross-validation scorers with the same definitions (`'accuracy'`, binary `'f1'` on axis entry 1, `'r2'`, `'mean-squared-error'`). Importance is the score degradation in the scorer's improving direction. | All 27 tuning scorers would need probability and ranking capability rules irrelevant to the request. |
| Permutation RNG | One xorshift32 stream per column, seeded `((randomState ?? 0) \| 0) ^ Math.imul(j + 1, 0x9e3779b9)`, matching the evaluation plan's per-partition derivation. Results are independent of evaluation order. | One shared stream would make a column's draws depend on preceding columns. |
| Module placement | New `src/inspection/` for model-agnostic inspection functions, exported from the root. | `src/metrics/` holds metric kernels; contributions are not metrics. |

### Interfaces and behaviour

#### Decision tree

```ts
interface DecisionTreeStructure {
  readonly nodeCount: number;
  readonly classes: readonly ClassificationLabel[]; // copy of classes_
  readonly childrenLeft: Int32Array;   // -1 for a leaf
  readonly childrenRight: Int32Array;  // -1 for a leaf
  readonly feature: Int32Array;        // -1 for a leaf
  readonly threshold: Float64Array;    // NaN for a leaf
  readonly impurity: Float64Array;
  readonly nodeSamples: Uint32Array;
  readonly depth: Uint32Array;         // root 0
  readonly classCounts: Uint32Array;   // nodeCount × classes.length, row-major
}

class DecisionTreeClassifier {
  get tree_(): DecisionTreeStructure;
  get nLeaves_(): number;
  get featureImportances_(): Float64Array; // length nFeaturesIn_
  apply(X: MatrixLike): Uint32Array;        // leaf node index per row
  decisionPath(X: MatrixLike): DecisionTreePath;
}

interface DecisionTreePath {
  readonly indptr: Uint32Array;  // length rows + 1, indptr[0] = 0
  readonly indices: Uint32Array; // node indices, root to leaf, per row
}
```

- Node `i` is the `i`-th node visited by a pre-order traversal from the root that visits the left child before the right. `nodeCount === nodeCount_`. Every array has `nodeCount` entries except `classCounts`. Row `i` of `classCounts` gives the training rows reaching node `i` per class in `classes_` order; it sums to `nodeSamples[i]`. A row goes left when `X[row, feature[i]] <= threshold[i]` and right otherwise, including `NaN`, exactly as prediction routes it.
- `impurity[i]` is the criterion value of node `i`'s training rows: Gini `1 - Σ p²`, or `-Σ p·log2 p` for `entropy` and `log_loss`, with `p = classCounts / nodeSamples` and `0·log 0 = 0`.
- `nLeaves_` counts nodes with `feature === -1`. `maxDepth_` remains the realised depth (root 0), not the configured limit; documentation states this.
- `featureImportances_` is mean decrease in impurity: for each internal node `t` with children `l`, `r`, add `n_t·imp_t − n_l·imp_l − n_r·imp_r` to `feature[t]`, divide every total by `nodeSamples[0]`, then normalise to sum 1. If the total is 0 (a single-leaf tree or no impurity decrease), return all zeros.
- `apply` and `decisionPath` validate `X` as prediction does (a 2-D matrix with `nFeaturesIn_` columns, model fitted) and throw the same errors. Each row's indices in `decisionPath` start at 0 and end at `apply(X)[row]`, are strictly increasing and have length `depth[leaf] + 1`. Allocation is `rows + 1` plus the sum of path lengths, at most `rows × (maxDepth_ + 1)`.
- Getters build fresh arrays on every access. A state from before this change (nodes without `samples`, `classCounts` or `impurity`) hydrates and predicts; `tree_` and `featureImportances_` then throw `Error` whose message says the state lacks node statistics and the model must be refitted.
- Portable state: each `TreeNode` gains `samples: number`, `classCounts: number[]` (length K) and `impurity: number`, in both `buildTree` and worker `buildNode`. Both paths set `impurity = nodeImpurity(classCounts, samples, criterion)`, where `nodeImpurity` (new, `@internal`, no imports, in `src/models/trees/node-impurity.ts`) is a Float64 loop over class indices in ascending order: Gini accumulates `s = Σ (count/samples)²` and returns `1 − s`; `entropy` and `log_loss` accumulate `Σ (count/samples)·Math.log2(count/samples)` over non-zero counts and return its negation, or `0` when every count but one is zero. `samples` is always ≥ 1 for a fitted node. `toJSON` carries the fields unchanged. `iterations`, `nodes`, `depth`, `probabilities`, `prediction`, thresholds and split choices are unchanged.
- Cross-path equivalence: both paths implement the same split search and tie order (§ Codebase context), but evaluate gains with different floating-point grouping. On data where, at every internal node, the best split's gain exceeds every other candidate's by a margin far above rounding, worker-fitted and direct-fitted trees have identical `tree_` arrays. On near-tied splits the two paths may choose different splits; `model-inspection.md` states this.

#### Naive Bayes

- `MultinomialNB.classLogPrior_` and `BernoulliNB.classLogPrior_`: `NumericTensor` of shape `[K]` in `classes_` order, exactly the stored `log(prior + 1e-15)` term used by prediction, where `prior` follows `classPrior`, otherwise `fitPrior` (empirical) or uniform. For empirical and uniform priors `Σ exp(classLogPrior_) = 1` within `1e-12`.
- `BernoulliNB.featureLogProb_`: `NumericTensor` `[K, p]`, `log((N_cj + α)/(N_c + 2α))`, the log probability that binarised feature `j` is present in class `c`.
- `predictJointLogProba(X): NumericTensor` `[n, K]` on all three Naive Bayes models: the unnormalised joint log-likelihood. For GaussianNB, `log(classPrior_[c] + 1e-15) + Σⱼ (-0.5·log(2π·var_cj) − (x_j − theta_cj)²/(2·var_cj))`; for MultinomialNB, `classLogPrior_[c] + Σⱼ x_j·featureLogProb_[c][j]`; for BernoulliNB, `classLogPrior_[c] + Σⱼ (x_j > binarize ? featureLogProb_[c][j] : log(1 − exp(featureLogProb_[c][j])))` using the stored negative term. Input validation and errors equal `predictProba`'s: unfitted-model error, the existing column-count `Error('X has N features, but <Model> is expecting M features.')` (factor each model's inline check into one private method shared by `predict`, `predictProba`, `predictJointLogProba` and `additiveScoreTerms`, keeping the message byte-identical) and MultinomialNB's negative-value rejection.
- `predict` and `predictProba` keep their outputs, now computed from the shared JLL routine.

#### Logistic regression

- `decisionFunction(X: MatrixLike): NumericTensor` returns `intercept_k + Σⱼ coef_kj·x_j`, summed from the intercept in ascending `j` in Float64. Binary: shape `[n, 1]`, the score for `classes_[1]`. Multiclass OvR or `multiLabel`: `[n, K]` in `classes_` order. It does not apply the configured or tuned decision threshold.
- Input checks, shared by `predictProbabilities` (hence `predict` and `predictProba`), `decisionFunction` and `additiveScoreTerms` through one private method, in this order: unfitted model → the existing unfitted `Error` (L657–663); then, after converting `X` with the existing input conversion, a column count `q` different from the coefficient column count `p` (the last dimension of `coef_`) → plain `Error('X has <q> features, but LogisticRegression is expecting <p> features.')` with `q` and `p` substituted as decimal integers, the format the Naive Bayes and tree models use. The check runs before any WASM or numpy-ts call. Outputs for valid inputs are unchanged.
- `sigmoid(decisionFunction)` equals the matching `predictProba` column (binary column 1; OvR and multi-label raw sigmoid columns before any normalisation) within `1e-7` absolute; for non-multi-label multiclass, row argmax of `decisionFunction` equals `predict`.

#### Feature contributions

```ts
type ContributionModel = GaussianNB | MultinomialNB | BernoulliNB | LogisticRegression;

interface FeatureContributions {
  readonly score: 'joint-log-likelihood' | 'decision-function';
  readonly rowCount: number;
  readonly featureCount: number;
  readonly columnLabels: readonly ClassificationLabel[];
  readonly values: Float64Array;
}

function featureContributions(model: ContributionModel, X: MatrixLike): FeatureContributions;
```

- `columnLabels` has one label per score column: `classes_` for Naive Bayes and for multiclass or multi-label LR, `[classes_[1]]` for binary LR. Let `C = columnLabels.length` and `T = featureCount + 1`. `values[(row·C + c)·T]` is the base term and `values[(row·C + c)·T + 1 + j]` the term for input column `j`.
- Base and feature terms are exactly the summands of `predictJointLogProba` (Naive Bayes, `score: 'joint-log-likelihood'`) or `decisionFunction` (LR, `score: 'decision-function'`), in the same order, so their left-to-right sum reproduces those outputs bit for bit. BernoulliNB's term for an absent feature is its stored negative log probability.
- `featureContributions` wraps the model's `@internal` `additiveScoreTerms(X)` and adds the metadata. Dispatch uses `instanceof` on the four classes; any other model throws `TypeError` naming the supported models. Unfitted models and invalid `X` throw the model's own prediction errors. Before allocating, check that `rowCount·C·T` is a safe integer no larger than `2 ** 31 - 1` elements, otherwise throw `RangeError` naming the layout.

#### MLP validation loss

- New shared option `validationFraction?: number | null` (default `null`) on both MLP estimators. A number must be finite and strictly between 0 and 1, otherwise `invalid-request` on the worker path and a plain `Error` in the model constructor, matching the constructor's existing option checks (`_base.ts` L90–123). Add it to the allowed option keys and `validateAlgorithmOptions`.
- When set, split the fit's rows before training. Classifiers: `stratifiedTrainTestSplit(targetCodes, { testRatio: validationFraction, randomState: randomState ?? 0 })`, propagating its `TrainingError`s. Regressors: `nVal = Math.ceil(validationFraction · n)`; require `1 <= nVal <= n − 1` else `invalid-request` (a plain `Error` on the direct path); shuffle `0…n−1` with `shuffle(indices, createRandom(((randomState ?? 0) | 0)))`, take the first `nVal` as validation, and sort both sets ascending. Place the split in one pure `@internal` helper, `splitMlpValidationRows`, in `src/models/neural-networks/validation-split.ts`, returning ascending `trainIndices` and `validationIndices` (`Uint32Array`) and used by both fit paths.
- Train exactly as today on the training rows only (they define `classes_` encoding, divisors and shards). At each epoch, before the optimizer update, compute the training loss as today and the validation loss with the same parameters: the mean objective over validation rows, using the same per-row objective and divisor rule (`nVal` for classifiers, `nVal × targetCount` for regressors). Each path evaluates validation loss with its own training-loss arithmetic, so the value is that path's training objective on the validation rows:
  - Worker path: split the gathered validation buffer into contiguous shards with the existing shard helpers and the `workerCount` rule applied to `nVal`, dispatch `mlp-gradient` on each with `totalRows = nVal`, discard the gradients, sum the returned loss partials in shard order and divide by `nVal` (classifier) or `nVal × targetCount` (regressor), exactly as the training loss is reduced.
  - Direct path: call the same private loss routine the direct fit uses for its training loss (binary clipped cross-entropy, multiclass `logLoss`, regressor `meanSquaredError`) on the validation rows' forward pass with the pre-update parameters.
- Determinism and cross-path behaviour: two fits with equal inputs, options and `randomState` on the same path and runtime (hence the same worker count) give bit-identical `lossCurve_` and `validationLossCurve_`. Worker and direct curves are not required to agree, and worker curves can differ between runtimes whose `workerCount` differs, as `lossCurve_` already can; `model-inspection.md` states both.
- `validationLossCurve_: number[] | null` has the same length as `lossCurve_`, entry `i` aligned with `lossCurve_[i]`. `bestEpoch_: number | null` is the first index of the minimum finite entry, or `null` when none is finite. Both are `null` without `validationFraction`. The stop rule, `nIter_`, `TrainingLossItem` history and returned weights are unchanged.
- Portable MLP state gains `validationLossCurve: number[] | null`; `fromJSON` treats a missing field as `null`; `bestEpoch_` is derived from it.

#### Permutation importance

```ts
type PermutationImportanceScoring = CrossValidationScoring;

interface PermutationImportanceData {
  readonly features: MatrixLike;
  readonly targets: readonly ClassificationLabel[] | VectorLike;
}

interface PermutationImportanceOptions {
  readonly scoring: PermutationImportanceScoring;
  readonly nRepeats?: number;      // integer ≥ 1, default 5
  readonly randomState?: number;   // finite, default 0
  readonly classLabels?: readonly ClassificationLabel[];
  readonly signal?: AbortSignal;
}

interface PermutationImportanceResult {
  readonly scoring: PermutationImportanceScoring;
  readonly baselineScore: number;
  readonly featureCount: number;
  readonly nRepeats: number;
  readonly importancesMean: Float64Array;  // length featureCount
  readonly importancesStd: Float64Array;   // population standard deviation
  readonly importances: Float64Array;      // featureCount × nRepeats, [j·nRepeats + r]
}

function permutationImportance(
  model: Classifier | Regressor,
  data: PermutationImportanceData,
  options: PermutationImportanceOptions,
): Promise<PermutationImportanceResult>;
```

- `features` are in the model's input space. Copy them once into mutable row arrays (`number[][]`, an accepted `MatrixLike`) and pass that matrix to `model.predict`. Require at least one row, finite values and a target length equal to the row count; otherwise reject with `RangeError`. Inputs are never mutated.
- `'accuracy'` and `'f1'` require a classifier (`'classes_' in model`) and label targets compared to `predict` output by `===`. The class axis is `classLabels` if supplied (distinct labels), otherwise `model.classes_`. `'f1'` requires an axis of exactly two labels and uses axis entry 1 as the positive label, the same positional rule as fixed CV; otherwise reject with `RangeError`. The default axis deliberately differs from fixed CV, whose default is the integer codes `0…max(targets)` (`resolveClassLabels`): permutation importance scores an already fitted model whose label set is known, so `model.classes_` is the natural default. `'r2'` and `'mean-squared-error'` require numeric targets and use the predicted tensor's values. Use the existing exported metric functions with the fixed-CV definitions.
- Prediction shape: a classifier's `predict` must return exactly `rowCount` labels. A regressor's `predict` must return exactly `rowCount` values, that is shape `[n]` or `[n, 1]` (single-target `MLPRegressor` returns `[n, 1]` and is accepted, read in row order). Any other shape, including a multi-output regressor's `[n, T]` with `T > 1`, rejects with `RangeError` stating that permutation importance supports single-output predictions only. The check runs on the baseline prediction, so a rejected model is called exactly once. Multi-output support is out of scope.
- Baseline is the score on unpermuted features. For column `j`, create its stream from the RNG decision; for each repeat start from the identity permutation and apply `shuffle`, set column `j` to the original column values in that order, score, and restore the column afterwards. The importance is `baseline − permuted` for `'accuracy'`, `'f1'` and `'r2'`, and `permuted − baseline` for `'mean-squared-error'`. Equal inputs and `randomState` give identical results. A column with no effect on predictions has all importances exactly 0.
- Check `signal` before the baseline, before each permuted evaluation and before resolving; yield with `setTimeout(…, 0)` after each evaluation. An aborted signal rejects with `createAbortError()` (a `DOMException` named `AbortError`) and calls `predict` no further; a pre-aborted signal never calls `predict`. Errors thrown by `predict` reject unchanged. The cost is `1 + featureCount × nRepeats` prediction calls plus one feature copy.

## Specification changes

- [x] `specification/public-api/model-inspection.md` (new) — Documents the tree structure, paths, leaves and importances; Naive Bayes priors, Bernoulli presence log probabilities and joint log-likelihood; LR `decisionFunction` and its column-count error; `featureContributions`; MLP validation loss; and `permutationImportance` (including its single-output rule), with layouts, formulas, errors, determinism and memory. States that worker- and direct-fitted trees agree exactly only when no split is near-tied, and that MLP curves are repeatable within one path and worker count but not across paths or worker counts; status none → current.
- [x] `specification/public-api/hyperparameters.md` § MLPClassifier, MLPRegressor — Adds `validationFraction`; removes validation-split monitoring from the unsupported lists while still listing `earlyStopping`/patience and `alpha`; removes the stale "convergence tolerance" entry for MLPRegressor. § DecisionTreeClassifier states that `maxDepth_` is the realised depth.
- [x] `specification/public-api/current-limitations.md` § MLP and Decision trees — The MLP can report held-out loss but has no early stopping or best-weight restoration; tree states from before node statistics cannot provide `tree_` or importances.
- [x] `specification/public-api/model-specifications/models/mlp-classifier.json`, `mlp-regressor.json`, `decision-tree-classifier.json` — Adds the `validationFraction` hyperparameter, `validation-loss` (`validationLossCurve_`, `number-array`) and `best-epoch` (`bestEpoch_`, `number`) metrics, tree `leaf-count` (`nLeaves_`) and `feature-importances` (`featureImportances_`, `number-array`) metrics; corrects the training-loss description to "before each optimizer update"; bumps `lastUpdated`. `index.json` holds only `id`, `name`, `taskType` and `file` per model, so it does not change.
- [x] `specification/ARCHITECTURE.md` § Source organization and Public API and page-side client — Adds `src/inspection/` for model-agnostic inspection of fitted models on the calling thread: synchronous `featureContributions`, and asynchronous `permutationImportance`, which calls synchronous `predict`, yields between evaluations and never starts a worker.
- [x] `specification/internals/worker-training.md` § Algorithm integration checklist — Records tree node statistics in portable state and the MLP validation split, shard gathering and per-epoch validation loss through `mlp-gradient`.
- [x] `specification/internals/testing/unit-tests.md` § Estimators and dimensionality reduction — Records the new coverage.
- [x] `specification/README.md` — Indexes the new public-api document.
- [x] `user-guide/model-inspection.md` (new) and `user-guide/models/{decision-tree-classifier,gaussian-nb,multinomial-nb,bernoulli-nb,logistic-regression,mlp-classifier,mlp-regressor}.md` — Executable examples and links; the directory table in `CONTRIBUTING.md` § Repository and source layout gains a `src/inspection/` row.

## Implementation tasks

### T1 — Naive Bayes priors, Bernoulli presence log probabilities and joint log-likelihood

- **Depends on:** None
- **Risk:** needs care — the score refactor must keep existing predictions unchanged
- **Likely files:** `src/models/bayesian/gaussian-nb.ts`, `src/models/bayesian/multinomial-nb.ts`, `src/models/bayesian/bernoulli-nb.ts`, `src/models/bayesian/gaussian-nb.test.ts`, `src/models/bayesian/multinomial-nb.test.ts`, `src/models/bayesian/bernoulli-nb.test.ts`
- **Must not touch:** `src/training/` — fitting and worker paths are unchanged
- **Implementation:** Give each model one private score routine (base term, then features in ascending column order) and route `predict`, `predictProba` and the new `predictJointLogProba` through it. Add the `@internal` `additiveScoreTerms(X): Float64Array` (layout in § Feature contributions, `C = K`) evaluating each term with the same expression, plus its layout-size check. Add `classLogPrior_` to MultinomialNB and BernoulliNB and `featureLogProb_` to BernoulliNB as copying `NumericTensor` getters, per § Naive Bayes.
- **Acceptance criteria:**
    - [x] On fixed fixtures, `predict` labels are identical and `predictProba` equals the pre-change output within `1e-12` relative.
    - [x] Summing each row-class block of `additiveScoreTerms` left to right equals `predictJointLogProba` exactly.
    - [x] `Σ exp(classLogPrior_)` equals 1 within `1e-12` for `fitPrior: true` and `false`; a supplied `classPrior` is reproduced as `log(prior + 1e-15)`.
    - [x] BernoulliNB `featureLogProb_` matches `log((N_cj + α)/(N_c + 2α))` on a hand-computed fixture; mutating a returned tensor does not change the model.
    - [x] `predictJointLogProba` matches the hand-computed formula for each model; row-wise softmax equals `predictProba` within `1e-12`; MultinomialNB rejects negative input; unfitted models throw the existing error.
    - [x] For each model, a matrix with one column too few and one too many makes `predict`, `predictProba`, `predictJointLogProba` and `additiveScoreTerms` throw `Error` with the identical existing message `X has N features, but <Model> is expecting M features.`
- **Verification:** `bun test src/models/bayesian/`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T11:49:21Z)

### T2 — Logistic regression decision function

- **Depends on:** None
- **Risk:** routine
- **Likely files:** `src/models/linear/logistic-regression.ts`, `src/models/linear/logistic-regression.test.ts`
- **Must not touch:** `src/models/linear/logistic-regression-wasm.ts`, `src/models/linear/logistic_regression.zig`, `scripts/` — no native ABI change
- **Implementation:** Add the private input-check method of § Logistic regression and call it at the start of `predictProbabilities`, `decisionFunction` and `additiveScoreTerms`, before either backend. Add `decisionFunction` using Float64 loops over stored weights and biases, and the `@internal` `additiveScoreTerms(X): Float64Array` (layout in § Feature contributions) evaluating the same terms.
- **Acceptance criteria:**
    - [x] Binary returns `[n, 1]`; multiclass and multi-label (fitted through the worker client) return `[n, K]` in `classes_` order.
    - [x] Sigmoid of the scores matches the corresponding `predictProba` columns within `1e-7`; multiclass argmax equals `predict`; a tuned or configured threshold does not change scores.
    - [x] A matrix with one column too few and one too many makes `predict`, `predictProba`, `decisionFunction` and `additiveScoreTerms` throw `Error` with message exactly `X has <q> features, but LogisticRegression is expecting <p> features.`; an unfitted model makes all four throw the existing unfitted `Error`.
    - [x] `predict` and `predictProba` on valid inputs equal their pre-change outputs exactly on fixed binary, multiclass and multi-label fixtures.
    - [x] Summing each row-column block of `additiveScoreTerms` left to right equals `decisionFunction` exactly.
- **Verification:** `bun test src/models/linear/logistic-regression.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T11:50:23Z)

### T3 — Feature contributions

- **Depends on:** T1, T2
- **Risk:** routine
- **Likely files:** `src/inspection/feature-contributions.ts`, `src/inspection/feature-contributions.test.ts`, `src/inspection/index.ts`, `index.ts`
- **Must not touch:** `src/models/` — consume the T1/T2 `additiveScoreTerms` methods without changing model files
- **Implementation:** Implement `featureContributions` and export it with `FeatureContributions` and `ContributionModel` from `src/inspection/index.ts` and the root barrel, per § Feature contributions.
- **Acceptance criteria:**
    - [x] For every supported model, including binary, multiclass and multi-label LR and BernoulliNB rows with absent features, summing base plus feature terms left to right equals `predictJointLogProba` or `decisionFunction` exactly, and within `1e-9` relative of independently hand-computed values.
    - [x] For Naive Bayes, column argmax of the sums equals `predict`.
    - [x] Layout indices, `columnLabels` and `score` match the specification; an unsupported model throws `TypeError`; an oversized request throws `RangeError` before allocating.
- **Verification:** `bun test src/inspection/feature-contributions.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T11:51:28Z)

### T4 — Decision tree node statistics in fit paths and portable state

- **Depends on:** None
- **Risk:** needs care — both fit paths must record identical statistics without changing split choices, and existing state readers must keep working
- **Likely files:** `src/models/trees/node-impurity.ts`, `src/models/trees/node-impurity.test.ts`, `src/models/trees/decision-tree-classifier.ts`, `src/models/trees/decision-tree-classifier.test.ts`, `src/training/training-engine.ts`, `src/models/dimensionality-reduction/pca-pipeline.test.ts`
- **Must not touch:** `src/training/worker-compute.ts`, `src/training/worker-protocol.ts`, `src/training/orchestrator-protocol.ts`, `src/models/trees/decision-tree-regressor.ts`, `src/models/dimensionality-reduction/pca-pipeline.ts` — split kernels, protocols, the regressor and pipeline hydration are unchanged
- **Implementation:** Add `nodeImpurity` per § Decision tree (portable state). Add `samples`, `classCounts` and `impurity` to `TreeNode` and populate them in `buildTree` and worker `buildNode` (every leaf and internal return), with `impurity` from `nodeImpurity` in both paths. Do not change `findBestSplit`, `computeImpurity`, `treeSplitCandidates`, `classImpurity` or `classImpurityFromStats`. In the new `pca-pipeline.test.ts`, fit a PCA pipeline with a `DecisionTreeClassifier` estimator through `createTrainingClient().train`, then hydrate it with `PCAPipeline.fromJSON` from its `toJSON()` state and from a copy whose nested tree nodes have `samples`, `classCounts` and `impurity` deleted.
- **Acceptance criteria:**
    - [x] On a hand-built fixture with small-integer feature values (so every midpoint threshold is exact) where, at every internal node, the best split's gain exceeds every other candidate's by at least `0.01` (hand-computed in a test comment), a worker-fitted tree and a `fitInternal` tree for each of `gini`, `entropy` and `log_loss` have equal node order, `featureIndex`, `threshold`, `samples`, `classCounts` and `impurity`, compared with `===` per node.
    - [x] On the existing tree fixtures, `nodeCount_`, `maxDepth_`, predictions and probabilities equal the pre-change values.
    - [x] The root's `classCounts` equals the training class counts; each internal node's children's samples and class counts sum to its own; leaf counts divided by samples equal the stored probabilities.
    - [x] `nodeImpurity` matches hand-computed Gini and base-2 entropy within `1e-15` absolute on pure, two-class balanced and three-class unbalanced counts, returns exactly `0` for a pure node, and treats `entropy` and `log_loss` identically.
    - [x] A tree state without the new fields still hydrates through `DecisionTreeClassifier.fromJSON` and predicts as before.
    - [x] Both hydrated PCA pipelines (with and without node statistics) return predictions identical to the original pipeline's on the training features.
- **Verification:** `bun test src/models/trees/`, `bun test src/models/dimensionality-reduction/pca-pipeline.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T11:54:32Z)

### T5 — Decision tree inspection API

- **Depends on:** T4
- **Risk:** needs care — traversal must route exactly as prediction does
- **Likely files:** `src/models/trees/decision-tree-classifier.ts`, `src/models/trees/decision-tree-classifier.test.ts`, `src/models/trees/index.ts`, `specification/public-api/model-specifications/models/decision-tree-classifier.json`
- **Must not touch:** `src/training/` — inspection is page-side only
- **Implementation:** Build the private pre-order flat index on fit and `fromJSON`. Add `tree_`, `nLeaves_`, `featureImportances_`, `apply` and `decisionPath`, export the `DecisionTreeStructure` and `DecisionTreePath` types, and add the tree metrics to model JSON, per § Decision tree.
- **Acceptance criteria:**
    - [x] Summing leaf `classCounts` gives training class counts; parent samples equal the sum of children's; `nLeaves_` equals the number of `-1` features and `nodeCount - nLeaves_` internal nodes.
    - [x] For every row, `decisionPath` starts at 0 and ends at `apply`; following thresholds reproduces the path; the leaf's class counts give `predictProba` and `predict`; a `NaN` feature routes right in both.
    - [x] `featureImportances_` sums to 1 and matches a hand-computed fixture; an unused feature has 0; a single-leaf tree returns zeros.
    - [x] Returned arrays are independent copies; a legacy state makes `tree_` and `featureImportances_` throw the documented `Error` while `apply` works; wrong column count throws the prediction error.
- **Verification:** `bun test src/models/trees/decision-tree-classifier.test.ts`, `bun run validate:model-specifications`, `bun test scripts/validate-model-specifications.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T11:56:44Z)

### T6 — MLP validation fraction and validation loss

- **Depends on:** None
- **Risk:** needs care — worker loop, shard gathering, seeded split and unchanged default behaviour
- **Likely files:** `src/models/neural-networks/_base.ts`, `src/models/neural-networks/mlp-classifier.ts`, `src/models/neural-networks/mlp-regressor.ts`, `src/models/neural-networks/validation-split.ts`, `src/models/neural-networks/validation-split.test.ts`, `src/models/neural-networks/mlp-classifier.test.ts`, `src/models/neural-networks/mlp-regressor.test.ts`, `src/training/training-engine.ts`, `src/training/hydrate.ts`, `specification/public-api/model-specifications/models/mlp-classifier.json`, `specification/public-api/model-specifications/models/mlp-regressor.json`
- **Must not touch:** `src/training/worker-protocol.ts`, `src/training/worker-compute.ts`, `src/training/partitions.ts` — reuse the existing task and splitter unchanged
- **Implementation:** Add the option, validation and split helper; gather contiguous training and validation buffers; compute per-epoch validation loss in both fit paths; extend portable state and hydration; add JSON hyperparameter and metrics, per § MLP validation loss.
- **Acceptance criteria:**
    - [x] Without `validationFraction`, `lossCurve_`, `nIter_`, weights and predictions equal the pre-change values for a seeded fit, and both new attributes are `null`.
    - [x] With it, `validationLossCurve_.length === lossCurve_.length`, `bestEpoch_` indexes its first minimum, and the training uses exactly the split's training rows (the fit equals a fit without `validationFraction` on those rows alone, in the same order).
    - [x] Repeatability, for each path separately (worker through `createTrainingClient().train`; direct through `fitInternal`): two fits with equal inputs, options and `randomState` in the same test run give bit-identical `lossCurve_` and `validationLossCurve_`. No worker/direct agreement is asserted.
    - [x] Objective identity, for each path, for a binary and a three-class `MLPClassifier` and a single-target `MLPRegressor`: on a well-conditioned fixture (every predicted probability in `[1e-6, 1 − 1e-6]`, so clipping is inactive) with `tol: 0` and the default optimizer, fit A with `maxIter: k` and B with `maxIter: k + 1` (same seed). Then `B.validationLossCurve_[k]` equals, within `1e-9` relative, the mean objective of A's predictions on the split helper's validation rows: `−mean log p(true class)` from `A.predictProba` for classifiers (binary `−mean[y·log p + (1−y)·log(1−p)]`), and `Σ(ŷ − y)²/(nVal·T)` from `A.predict` for the regressor.
    - [x] The classifier split is stratified and propagates the splitter's single-row-class error; values `0`, `1` and `NaN` are rejected (`invalid-request` on the worker path, plain `Error` from the constructor); a regressor `nVal` of 0 or `n` is rejected (`invalid-request`, plain `Error` on the direct path); a hydrated model, and an MLP state without `validationLossCurve`, reproduce the attributes (`null` for the legacy state).
- **Verification:** `bun test src/models/neural-networks/`, `bun run validate:model-specifications`, `bun test scripts/validate-model-specifications.test.ts`, `bun run typecheck`
- **Progress:** [x] Completed (2026-11-21T12:02:34Z)

### T7 — Permutation importance and package exports

- **Depends on:** T3
- **Risk:** routine
- **Likely files:** `src/inspection/permutation-importance.ts`, `src/inspection/permutation-importance.test.ts`, `src/inspection/index.ts`, `index.ts`, `scripts/verify-public-package.ts`
- **Must not touch:** `src/training/cross-validate.ts`, `src/training/partitions.ts` — import, do not modify
- **Implementation:** Implement `permutationImportance` per § Permutation importance and export it with its types. Add every new public symbol from T1–T7 to `requiredDeclarations`, and `additiveScoreTerms`, `nodeImpurity` and `splitMlpValidationRows` to `internalDeclarations`.
- **Acceptance criteria:**
    - [x] Equal inputs and `randomState` give identical results; changing the evaluation order of columns (for example a one-column subset) does not change a column's draws.
    - [x] A constant column and a column a fitted tree never splits on have all importances exactly 0; an informative column has positive mean importance for each scorer, including `'mean-squared-error'` on a regressor.
    - [x] Mean and population standard deviation match the raw drops; `'f1'` on a three-label axis, a regression scorer on a classifier, mismatched lengths and non-finite features reject with `RangeError`.
    - [x] An `MLPRegressor` fitted on two-column targets (`[n, 2]` predictions) rejects with `RangeError` for `'r2'` and `'mean-squared-error'` after exactly one `predict` call (counted with a wrapping spy); a single-target `MLPRegressor` (`[n, 1]` predictions) is accepted.
    - [x] Without `classLabels`, `'f1'` uses `model.classes_[1]` as the positive label (a model fitted on string labels `['a', 'b']` scores against `'b'`).
    - [x] A pre-aborted signal rejects with `AbortError` without calling `predict`; aborting mid-run stops further `predict` calls; inputs are unchanged afterwards.
- **Verification:** `bun test src/inspection/permutation-importance.test.ts`, `bun run typecheck`, `bun run build`
- **Progress:** [x] Completed (2026-11-21T12:17:19Z)

### T8 — Specifications and user guide

- **Depends on:** T1, T2, T3, T4, T5, T6, T7
- **Risk:** routine
- **Likely files:** `specification/public-api/model-inspection.md`, `specification/public-api/hyperparameters.md`, `specification/public-api/current-limitations.md`, `specification/ARCHITECTURE.md`, `specification/internals/worker-training.md`, `specification/internals/testing/unit-tests.md`, `specification/README.md`, `user-guide/model-inspection.md`, `user-guide/models/`, `CONTRIBUTING.md`, `README.md`
- **Must not touch:** `src/` — documentation only
- **Implementation:** Apply every item under _Specification changes_ and link the new user guide from the root README's documentation list.
- **Acceptance criteria:**
    - [x] Each specification item is ticked and matches the implemented signatures, layouts, formulas and errors.
    - [x] User-guide examples use only exported symbols and the worker training client.
- **Verification:** `bun run format`, `bun test`, `bun run build`
- **Progress:** [x] Completed (2026-11-21T12:21:03Z)

## Verification and definition of done

- [x] All task acceptance criteria met.
- [x] `bun test`, `bun run typecheck`, `bun run validate:model-specifications`, `bun test scripts/validate-model-specifications.test.ts` and `bun run build` pass with no new failures.
- [x] `bun run format` leaves no changes.
- [x] Contract compatibility: existing outputs, defaults and legacy portable states behave as before. WCAG is not applicable (no UI).
- [x] Every item under _Specification changes_ is ticked, and specifications match the implemented code.
- [x] No unintended changes outside the tasks' likely files.

## Risks and open questions

- **Blocking:** None
- **Non-blocking:** Request decisions: `maxDepth_` is confirmed as the realised depth; `earlyStopping`, `nIterNoChange`, `alpha` and `predictLogProba` are deferred and can be requested separately. Owner: maintainers.
- **Non-blocking:** The MLP internal validation split is taken from the fit's input after any tabular preprocessing, so imputation and scaling statistics are learned from rows that include the internal validation share. Documented in `model-inspection.md`; callers who need a strictly unseen holdout use the evaluation entry points. Owner: T8.
- **Non-blocking:** Validation loss reuses `mlp-gradient`, so each epoch also computes discarded gradients for the validation rows, and gathering contiguous buffers copies the fit's features once. A forward-only task can be added later if profiling warrants it. Owner: T6.
- **Non-blocking:** `BernoulliNB` documents `binarize: null` (`src/models/bayesian/types.ts` L91) but the constructor maps it to `0.0` (L77). Contributions follow the implemented behaviour; the conflict is left for a separate fix. Owner: maintainers.
- **Non-blocking:** GaussianNB uses user-supplied `priors` unnormalised; its contribution base term is the model's own `log(prior + 1e-15)` and is documented as such. Owner: T8.
- **Non-blocking:** The WASM logistic kernel's precision is unverified, so `decisionFunction`/`predictProba` consistency uses a `1e-7` absolute tolerance. Owner: T2.
- **Non-blocking:** Worker- and direct-fitted trees can choose different splits on near-tied gains because the existing split searches round differently; only tie-free equivalence is promised and documented. Unifying the split arithmetic would be a separate change that may alter existing trees. Owner: maintainers.
- **Non-blocking:** Worker MLP curves depend on `workerCount` (`min(4, hardwareConcurrency − 1, ceil(n/1024))`), so `lossCurve_` and `validationLossCurve_` are repeatable on one runtime but can differ across machines, as `lossCurve_` already can. Documented in `model-inspection.md`. Owner: T8.

## Escalations

None.

## Review fixes

None.

## Implementation and verification log

| When (UTC) | Task | Agent (model) | Outcome / commands / evidence |
| ---------- | ---- | ------------- | ----------------------------- |
| —          | —    | —             | Not started                   |
| 2026-11-21T11:49:21Z | T1 | Claude Code (claude-sonnet-5-5) | bun test src/models/bayesian/ 46 pass 0 fail; bun run typecheck clean; changed gaussian-nb, multinomial-nb, bernoulli-nb and their tests |
| 2026-11-21T11:50:23Z | T2 | Claude Code (claude-sonnet-5-5) | bun run build:zig-wasm then bun test src/models/linear/logistic-regression.test.ts 20 pass 0 fail; typecheck clean; changed logistic-regression.ts and its test |
| 2026-11-21T11:51:28Z | T3 | Claude Code (claude-sonnet-5-5) | bun test src/inspection/ 7 pass 0 fail; typecheck clean; added src/inspection feature-contributions, index, root export |
| 2026-11-21T11:54:32Z | T4 | Claude Code (claude-sonnet-5-5) | bun test src/models/trees src/models/dimensionality-reduction/pca-pipeline.test.ts 31 pass 0 fail; typecheck clean; node-impurity kernel, tree node stats in both fit paths |
| 2026-11-21T11:56:44Z | T5 | Claude Code (claude-sonnet-5-5) | bun test src/models/trees 36 pass 0 fail; validate:model-specifications ok; validate-model-specifications.test 7 pass; typecheck clean; tree_, nLeaves_, featureImportances_, apply, decisionPath |
| 2026-11-21T12:02:34Z | T6 | Claude Code (claude-sonnet-5-5) | bun test src/models/neural-networks/ 29 pass 0 fail; bun test src/training 336 pass 0 fail (after build:svm-wasm and build:zig-wasm); validate:model-specifications ok; validate-model-specifications.test 7 pass; typecheck clean. Also touched src/training/types.ts (result field) and hyperparameters.md MLP tables (validator requires option coverage) |
| 2026-11-21T12:17:19Z | T7 | Claude Code (claude-sonnet-5-5) | bun test full suite 636 pass 0 fail x3 (after build:svm-wasm, build:zig-wasm); bun test src/inspection 16 pass; typecheck clean; bun run build ok incl. verify-public-package. Also fixed tree np.bincount returning uninitialised memory in the full-suite process (JS class counts in decision-tree-classifier.ts) and a docs link in validation-split.ts |
| 2026-11-21T12:21:03Z | T8 | Claude Code (claude-sonnet-5-5) | bun run format applied (unrelated reformatted plans/archive files restored); bun test 636 pass 0 fail; bun run typecheck clean; bun run build ok incl. documented examples compile; added specification/public-api/model-inspection.md, user-guide/model-inspection.md (4 registered compile-checked examples), 7 model guide sections, hyperparameters/limitations/ARCHITECTURE/worker-training/unit-tests/README/CONTRIBUTING updates |
| 2026-11-21T12:21:49Z | Implement | Claude Code (claude-sonnet-5-5) | Marked implemented |
| 2026-11-21T12:29:28Z | Review | Claude Code (claude-opus-5-5) | Fresh-context closure audit. Direct fixes (no API, state or behaviour change): added the missing `@returns`/`@throws`/`@example` TSDoc tags to `MultinomialNB.classLogPrior_`, `BernoulliNB.classLogPrior_`, `BernoulliNB.featureLogProb_` and `bestEpoch_` (§ Constraints TSDoc rule); listed the per-node best gain and runner-up gap in the T4 cross-path fixture comment (independently re-enumerated: minimum gap 0.15 gini, 0.268 entropy); documented the optional `validationLossCurve` on the MLP training result types in `model-inspection.md`. Accepted deviation: `findBestSplit`/`computeImpurity` count classes in JavaScript instead of `np.bincount`, whose numpy-ts 1.7.0 implementation increments an uninitialised `empty` buffer; a differential run of main against this branch (direct `fitInternal`, iris, gini/entropy/log_loss, `maxDepth` null and 2) gave identical structure, `nodeCount_`, `maxDepth_`, predictions and probabilities, and identical NB/binary-LR predictions and probabilities and default MLP classifier/regressor (adam, sgd) loss curves, weights and predictions, confirming the "pre-change values" criteria that the tests check only indirectly. Commands after fixes: `bun run test` 636 pass 0 fail; `bun run typecheck` clean; `bun run validate:model-specifications` ok; `bun test scripts/validate-model-specifications.test.ts` 7 pass; `bun run build` ok; `bunx prettier --check . --ignore-path .gitignore` reports only the 12 gate-managed plan/archive files and `differential-testing.md`, all unformatted on `main` too (no source, guide or public-spec file); `plans:check` PASS; `plans:task --check-complete` COMPLETE. |
| 2026-11-21T12:30:24Z | Review | Claude Code (claude-opus-5-5) | Closed: Fresh-context audit of T1-T8 against diff and tests: all criteria met; main-vs-branch differential confirms unchanged default outputs; bun run test 636/0, typecheck, validate, build pass; TSDoc and doc gaps fixed in review commit cd6f8f0 |

## Plan review history

| Reviewed (UTC) | Agent (model) | Decision | Findings |
| -------------- | ------------- | -------- | -------- |
| 2026-11-21T09:58:30Z | Claude Code (claude-opus-5-5) | changes-requested | MAJOR: T4 requires worker- and direct-fitted trees to have equal node statistics, but split gains and parent impurity use different arithmetic (training-engine/worker-compute Math.log2 vs decision-tree-classifier np.log2, gain order) and no equivalence test exists; specify a shared impurity kernel or tolerance and a tie-free fixture. MAJOR: T6 requires worker/direct validation curves within 1e-9 relative, yet no worker/direct MLP equivalence is established (separate Adam, shard summation order, direct multiclass logLoss divisor unverified); restate or first establish equivalence. MAJOR: LR decisionFunction/additiveScoreTerms must throw the same column-count error as predictProba, but predictProba has no column check (WASM path only asserts the weights buffer, TS path relies on numpy-ts); define an explicit check and error for LR and confirm NB. MAJOR: permutationImportance does not define behaviour for multi-output MLPRegressor ([n,T] predictions; crossValidate rejects prediction count != rows); specify rejection and a negative test. MINOR: MLP constructor RangeError vs existing plain Error convention; index.json holds only id/name/taskType/file so needs no change; ARCHITECTURE note calls src/inspection synchronous although permutationImportance is async; CONTRIBUTING has Repository and source layout, not a directory map; fixed-CV f1 default axis is 0..max codes, not model.classes_. SUGGESTION: test PCA pipeline hydration of tree state (pca-pipeline.ts L175-178). |
| 2026-11-21T10:18:11Z | Claude Code (claude-opus-5-5) | approved | Revision 2 re-reviewed in fresh context; scout-verified tree split paths (shared midpoint, tie order, n/N-weighted minImpurityDecrease, class codes on sorted classes_), NB getters and column checks, LR missing column check and multi-label shapes, MLP loop order, partitions seeding/feasibility, CV scorers, stripInternal and schema. All four prior MAJORs resolved; no blockers. MINOR: T4 equivalence fixture must declare classLabels equal to observed labels (worker sorts all declared labels, direct only observed); T7 regression-scorer-on-classifier detection should reuse the classes_ rule (PCAPipeline always has a classes_ getter and is not accepted by the Classifier\|Regressor signature); use metric availability to note null validation-loss/best-epoch; T2 omits the layout-size check T1 gives additiveScoreTerms (T3 owns it); T6 objective-identity fit A should state it uses the same validationFraction. SUGGESTION: keep internal names out of public TSDoc because verify-public-package uses substring checks. |

## Change log

| When (UTC)           | Change        | Reason                       |
| -------------------- | ------------- | ---------------------------- |
| 2026-11-21T08:47:24Z | Initial draft | `specification/requests/2026-11-21-classifier-model-internals-and-explanations.md` |
| 2026-11-21T10:06:13Z | Revision 2. MAJOR T4: stored impurity from one shared `nodeImpurity` kernel in both paths (split searches untouched); exact structure, threshold, count and impurity equality required only on a small-integer fixture with a hand-verified gain margin of at least 0.01; near-tie divergence documented. MAJOR T6: worker/direct `1e-9` agreement removed; bit-identical repeatability within each path plus a per-path objective-identity test (`maxIter` k versus k + 1, `tol: 0`, compared with A's predictions on the validation rows within `1e-9` relative). MAJOR LR: explicit column check before either backend in `predictProbabilities`, `decisionFunction` and `additiveScoreTerms`, plain `Error` in the shared classifier message format, tested on all four methods; Naive Bayes checks confirmed and shared with the new methods (T1 test). MAJOR multi-output: `permutationImportance` rejects non-single-output predictions with `RangeError` after one baseline call and accepts `[n, 1]` (T7 tests). MINOR: MLP direct-path errors are plain `Error`; `index.json` dropped from T5, T6 and specification changes; ARCHITECTURE note distinguishes sync and async inspection; CONTRIBUTING target is § Repository and source layout; F1 default axis wording corrected and tested. SUGGESTION adopted: T4 PCA pipeline hydration test with and without node statistics. | 2026-11-21T09:58:30Z `/verify-plan` changes-requested findings |
| 2026-11-21T12:00:00Z | Implementation notes (no normative change): direct tree `np.bincount` replaced by a JavaScript class count in `buildTree`, `findBestSplit` and `computeImpurity` because it returned uninitialised counts in the full-suite process; `src/training/types.ts` and `scripts/public-guide-examples.ts` touched outside the likely files | Nondeterministic direct tree fits in `bun test`; optional MLP result field; compile-checked guide examples |
